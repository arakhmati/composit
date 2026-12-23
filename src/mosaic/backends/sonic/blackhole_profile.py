"""Read Sonic's optional L1 counters and verify Ethernet peers on unmodified Blackhole simulators."""

import json
import os
from pathlib import Path
from struct import Struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from mosaic.backends.sonic.blackhole_links import ethernet_peer
from mosaic.backends.sonic.blackhole_cores import CoreDevice

# See bh_profile_header in blackhole_ops.inc and Profile in blackhole_io.hpp.
# The entry jump skips this block. Only this block can change in a resident image.
# Header bytes at L1 0x30 and 0x38 count products with explicit fidelity
# and their MVMUL instructions. Older images have zero padding there.
_HEADER = Struct("<4sB11x2Q19Q")
# RX and TX ports are one-based. In the streaming protocol both fields
# include a command count in the upper 24 bits. The two lengths then count
# 16-byte units. Single-packet kernels keep the original byte counts.
_LINK = Struct("<4I")
_ACKS = Struct("<2I")
_PROFILE_SIZE = _HEADER.size + 2 * _LINK.size + _ACKS.size


def _chip_counters(fields, fidelity_phases=4, explicit_mma=0, explicit_mvmul=0):
    mma, reads, writes, *banks = fields
    return {
        "mma": mma,
        "mvmul": fidelity_phases * (mma - explicit_mma) + explicit_mvmul,
        "dram_reads": reads,
        "dram_writes": writes,
        "dram_read_bytes": sum(banks[:8]),
        "dram_write_bytes": sum(banks[8:]),
        "dram_read_bytes_per_bank": banks[:8],
        "dram_write_bytes_per_bank": banks[8:],
        "ethernet_tx_bytes": 0,
        "ethernet_rx_bytes": 0,
        "ethernet_off_board_tx_bytes": 0,
    }


def _sum(records):
    result = {}
    for key in records[0]:
        values = [r[key] for r in records]
        result[key] = list(map(sum, zip(*values))) if isinstance(values[0], list) else sum(values)
    return result


class SonicDevice(CoreDevice):
    """Profile completed Sonic launches. Each profiled wait covers all stages started together."""

    def __init__(self, library, chips, *, profile_path=None):
        super().__init__(library, chips)
        self.path = Path(profile_path) if profile_path is not None else None
        self.phases = []
        self.relays = []
        self._launched = {}

    def _check_launch(self, chip, program):
        if self.path is not None:
            if program[32:36] != b"SNC2":
                raise ValueError("Profiling requires Sonic firmware compiled with counters")
            if chip in self._launched:
                raise ValueError("Wait for the previous launch before overwriting counters")

    def start(self, chip, program, done_address):
        self._check_launch(chip, program)
        super().start(chip, program, done_address)
        if self.path is not None:
            self._launched[chip] = 1

    def start_cores(self, chip, program, done_address, grid_address, count, *, leader_only=False, reuse_program=False):
        self._check_launch(chip, program)
        if reuse_program and self.path is not None:
            self.broadcast_l1(chip, 32, program[32 : 32 + _PROFILE_SIZE], count)
        super().start_cores(
            chip, program, done_address, grid_address, count, leader_only=leader_only, reuse_program=reuse_program
        )
        if self.path is not None:
            self._launched[chip] = count

    def record_host_relay(self, source, destination, size, *, source_instance=0, destination_instance=0):
        """Count each logical relay once, on receipt. Host transfers have no Ethernet port."""
        if self.path is not None:
            self.relays.append(
                dict(
                    source_instance=source_instance,
                    source_chip=source,
                    destination_instance=destination_instance,
                    destination_chip=destination,
                    bytes=size,
                )
            )

    def _wait_cores(self, chips, max_cycles, drain):
        steps = super().wait(chips, max_cycles)
        if drain:
            # The controller can finish releasing the final barrier before
            # its children. Wait for all of them before capturing counters
            # or resetting grid mailboxes for the next single-stage launch.
            (chip,) = chips
            for core in range(1, drain):
                while self.read_l1(chip, self._done[chip], 4, core) != b"\x01\0\0\0":
                    if steps >= max_cycles:
                        raise TimeoutError(f"Core {core} did not finish within {max_cycles} simulator steps")
                    step = min(256, max_cycles - steps)
                    self._clock(step)
                    steps += step
        return steps

    def wait(self, chips, max_cycles, *, phase="forward", drain=0):
        if self.path is None:
            return self._wait_cores(chips, max_cycles, drain)
        chips = set(chips)
        if chips != self._launched.keys():
            raise ValueError("Profile all chips launched together in one wait")
        start = perf_counter_ns()
        steps = self._wait_cores(chips, max_cycles, drain)
        elapsed = perf_counter_ns() - start
        counters = [[] for _ in range(self.chips)]
        sends, receives = {}, {}
        for chip in sorted(chips):
            for core in range(self._launched[chip]):
                data = self.read_l1(chip, 32, _PROFILE_SIZE, core)
                magic, phases, explicit_mma, explicit_mvmul, *fields = _HEADER.unpack_from(data)
                if magic != b"SNC2" or phases > 4 or explicit_mma > fields[0]:
                    raise RuntimeError(f"Invalid Sonic counter header on chip {chip}, core {core}")

                # Firmware predating the phase byte has zero padding and always uses four phases.
                counters[chip].append(_chip_counters(fields, phases or 4, explicit_mma, explicit_mvmul))
                acks = _ACKS.unpack_from(data, _PROFILE_SIZE - _ACKS.size)
                for slot, ack_count in enumerate(acks):
                    rx, tx, payload, size = _LINK.unpack_from(data, _HEADER.size + slot * _LINK.size)
                    rx_commands, rx = divmod(rx, 256)
                    tx_commands, tx = divmod(tx, 256)
                    if rx:
                        if (chip, rx - 1) in receives:
                            raise RuntimeError(f"Duplicate Ethernet RX port on chip {chip}")
                        receives[chip, rx - 1] = (core, rx_commands or 1)
                    if tx:
                        if (chip, tx - 1) in sends:
                            raise RuntimeError(f"Duplicate Ethernet TX port on chip {chip}")
                        unit = 16 if tx_commands else 1
                        sends[chip, tx - 1] = (core, payload * unit, size * unit, tx_commands or 1, ack_count)

        links = []
        for (source, port), (core, payload, size, commands, acks) in sends.items():
            peer, remote_port, off_board = ethernet_peer(self, source, port)
            remote_core, received = receives.pop((peer, remote_port), (None, 0))
            if received != commands:
                raise RuntimeError(f"Unmatched Ethernet transfer from chip {source} port {port}")
            counters[source][core]["ethernet_tx_bytes"] += size
            counters[peer][remote_core]["ethernet_rx_bytes"] += size
            if off_board:
                counters[source][core]["ethernet_off_board_tx_bytes"] += size
            links.append(
                dict(
                    source_chip=source,
                    source_port=port,
                    destination_chip=peer,
                    destination_port=remote_port,
                    commands=commands,
                    acknowledgments=acks,
                    payload_bytes=payload,
                    bytes=size,
                    off_board=off_board,
                )
            )
        if receives:
            raise RuntimeError(f"Missing Ethernet sender for {receives}")
        idle = _chip_counters([0] * 19)
        records = [_sum(row) if row else idle for row in counters]
        totals = dict(
            _sum(records),
            steps=steps,
            wait_wall_ns=elapsed,
            ethernet_tx_commands=sum(link["commands"] for link in links),
            ethernet_ack_commands=sum(link["acknowledgments"] for link in links),
            ethernet_payload_bytes=sum(link["payload_bytes"] for link in links),
        )
        report = dict(name=phase, totals=totals, chips=records, links=links)
        # Scheduled workers can run scalar kernels or barriers with no
        # MMAs. Never infer scheduling from a nonzero matrix counter.
        report["scheduled_cores"] = sum(self._launched.values())
        report["available_cores"] = self.chips * len(self.cores)
        report["cores"] = [
            dict(chip=chip, core=i, x=x, y=y, scheduled=i < len(row), **(row[i] if i < len(row) else idle))
            for chip, row in enumerate(counters)
            for i, (x, y) in enumerate(self.cores)
        ]
        self.phases.append(report)
        self._launched.clear()
        return steps

    def __exit__(self, exc_type, exc, traceback):
        super().__exit__(exc_type, exc, traceback)
        if self.path is not None and exc_type is None and self.phases:
            totals = _sum([p["totals"] for p in self.phases])
            totals["host_relay_bytes"] = sum(r["bytes"] for r in self.relays)
            report = dict(schema="sonic.blackhole.v1", totals=totals, phases=self.phases, host_relays=self.relays)
            # Galaxy profiles can contain 4,160 core records per phase.
            # Stream JSON to avoid materializing a second full report.
            with self.path.open("w", encoding="utf-8") as output:
                json.dump(report, output, indent=2)
                output.write("\n")


def run_gemm(firmware, packed, plan, profile_path):
    """Keep libttsim faults isolated and the normal simulator runner unchanged."""
    library = os.environ.get("TT_METAL_SIMULATOR")
    if not library:
        raise ValueError("Set TT_METAL_SIMULATOR to the Blackhole simulator library")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "plan").write_text(json.dumps(dict(plan)))
        (path / "firmware").write_bytes(firmware)
        for i, name in enumerate(("A", "B")):
            (path / name).write_bytes(packed[i])
        subprocess.run([sys.executable, "-m", __name__, path, library, profile_path], check=True)
        return (path / "C").read_bytes()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    plan = json.loads((path / "plan").read_text())

    def address(name):
        return (plan[name + "_BANK"] << 32) + plan["DRAM_BASE"]

    with SonicDevice(sys.argv[2], 1, profile_path=sys.argv[3]) as device:
        for name in ("A", "B"):
            device.write(0, address(name), (path / name).read_bytes())
        device.start(0, (path / "firmware").read_bytes(), plan["DONE"])
        tiles = plan["M_TILES"] * plan["N_TILES"]
        device.wait([0], 4096 + 1024 * tiles * plan["K_TILES"], phase="gemm")
        (path / "C").write_bytes(device.read(0, address("C"), tiles * plan["C_STEP"]))
