"""Run flat BRISC programs on tile (2, 2) of simulated Blackhole chips.

https://github.com/tenstorrent/ttsim/blob/v1.19.0/docs/libttsim_api.md
https://github.com/tenstorrent/ttsim/blob/v1.19.0/src/pcie.cpp
https://github.com/tenstorrent/tt-lab/blob/main/src/host/platform.rs
"""

import ctypes as ct
import os
from pathlib import Path
from struct import Struct, pack
import subprocess
import sys

_L1_SIZE = 1536 * 1024
_DRAM_SIZE = 0xFF000000  # Last 16 MiB of each 4 GiB window are reserved.
_WRITE = Struct("<QI")
_TIMEOUT = 124
_RESET_OFFSET = 0x200000 + (0xFFB121B0 - 0xFFA00000)
_ALL_CORES, _BRISC = 0x47800, 0x800


def _check_dram(address, size):
    channel, offset = divmod(address, 1 << 32)
    if not 0 <= channel < 8 or size <= 0 or offset + size > _DRAM_SIZE:
        raise ValueError("Transfer must fit within one Blackhole DRAM channel")


def _check_program(size, done_address):
    if not size or size % 4 or done_address % 4:
        raise ValueError("Expected 32-bit BRISC instructions and an aligned completion word")
    if done_address < size or done_address + 4 > _L1_SIZE:
        raise ValueError("Firmware and completion word must fit in Blackhole L1 without overlap")


def _check_l1(address, size):
    if address < 0 or size <= 0 or address + size > _L1_SIZE:
        raise ValueError("Transfer must fit in Blackhole L1")


def _buffer(data):
    if isinstance(data, bytes):
        return data, len(data)
    # NumPy exposes contiguous memoryviews, including read-only memory maps,
    # to ctypes without copying. Keep the single-program subprocess lightweight.
    import numpy as np

    view = np.frombuffer(data, dtype=np.uint8)
    return view.ctypes.data_as(ct.c_void_p), view.nbytes


def run(
    program: bytes,
    writes: dict[int, bytes],
    *,
    output_address: int,
    output_size: int,
    done_address: int,
    max_cycles: int,
    library=None,
) -> bytes:
    """Run a BRISC image at L1 address zero using library or TT_METAL_SIMULATOR.

    DRAM input and output addresses use (channel << 32) + byte_offset.
    The firmware must finish writing DRAM, store uint32(1) at the L1 done_address,
    then idle while the host polls. max_cycles bounds simulator steps, not hardware cycles.
    """
    library = library or os.environ.get("TT_METAL_SIMULATOR")
    if not library:
        raise ValueError("Specify the Blackhole libttsim_bh.so path or set TT_METAL_SIMULATOR")
    if max_cycles <= 0:
        raise ValueError("Expected a positive cycle budget")
    _check_program(len(program), done_address)
    _check_dram(output_address, output_size)
    payload = [program]
    end = 0
    for address, data in sorted(writes.items()):
        _check_dram(address, len(data))
        if address < end:
            raise ValueError("Overlapping Blackhole DRAM writes")
        end = address + len(data)
        payload.extend((_WRITE.pack(address, len(data)), data))

    # libttsim is a process-wide singleton and calls _Exit on simulation errors.
    args = [str(n) for n in (len(program), output_address, output_size, done_address, max_cycles)]
    result = subprocess.run(
        [sys.executable, "-I", __file__, Path(library).expanduser().resolve(strict=True), *args],
        input=b"".join(payload),
        capture_output=True,
    )
    if result.returncode == _TIMEOUT:
        raise TimeoutError(f"Blackhole program did not complete within {max_cycles} simulator steps")
    if result.returncode or len(result.stdout) != output_size:
        raise RuntimeError(
            f"Blackhole simulation failed ({result.returncode})\n{result.stderr.decode(errors='replace')}"
        )
    return result.stdout


class Device:
    """One in-process ttsim session with persistent DRAM and L1 on each chip.

    Use inside an isolated, single-threaded worker. A simulator fault terminates
    the process. The public run() helper provides this isolation for one program.
    """

    _active = False

    def __init__(self, library, chips):
        if not 1 <= chips <= 64:
            raise ValueError("Expected 1 to 64 Blackhole chips")
        self.chips = chips
        self._bars = {}
        self._done = {}
        sim = ct.CDLL(str(Path(library).expanduser().resolve(strict=True)))
        u32 = ct.c_uint32

        def bind(name, *args, result=None):
            function = getattr(sim, "libttsim_" + name)
            function.argtypes, function.restype = args, result
            return function

        self._init, self._shutdown = bind("init"), bind("exit")
        self._config = bind("pci_config_rd32", u32, u32, result=u32)
        self._rd = bind("pci_mem_rd_bytes", ct.c_uint64, ct.c_void_p, u32)
        self._wr = bind("pci_mem_wr_bytes", ct.c_uint64, ct.c_void_p, u32)
        self._clock = bind("clock", u32)

    def __enter__(self):
        if Device._active:
            raise RuntimeError("ttsim supports only one active session per process")
        Device._active = True
        self._init()
        try:
            # Some simulator topologies place endpoints on different PCI buses.
            for slot in range(0, 1 << 16, 8):
                if self._config(slot, 0) == 0xB1401E52:
                    self._map_chip(slot)
                    if len(self._bars) == self.chips:
                        return self
            raise RuntimeError(f"Simulator exposes {len(self._bars)} Blackhole chips, need {self.chips}")
        except BaseException:
            self._close()
            raise

    def __exit__(self, *args):
        self._close()

    def _close(self):
        self._shutdown()
        Device._active = False
        self._bars.clear()
        self._done.clear()

    def _map_chip(self, slot):
        def bar(offset):
            return (self._config(slot, offset + 4) << 32) | (self._config(slot, offset) & ~15)

        l1, dram = bar(0x10), bar(0x20)
        self._bars[len(self._bars)] = (l1, dram)

        def map_window(window, words):
            entry = l1 + 0x1FC00000 + 12 * window
            for i, word in enumerate(words):
                self._wr(entry + i * 4, pack("<I", word), 4)

        # BAR0 maps tile (2, 2) L1 and reset registers in 2 MiB windows.
        coord = 2 | (2 << 6)
        map_window(0, (0, coord << 11, 0))
        map_window(1, (0xFFA00000 >> 21, coord << 11, 0))
        # BAR4 maps one 4 GiB window per DRAM channel through translated NoC0 coordinates.
        for channel in range(8):
            x, y = 17 + channel // 4, 12 + 3 * (channel % 4)
            map_window(202 + channel, (0, x | (y << 6), 0))

    def _read(self, address, size):
        buf = ct.create_string_buffer(size)
        self._rd(address, buf, size)
        return buf.raw

    def write(self, chip, address, data):
        """Upload one DRAM range, given (channel << 32) + byte_offset."""
        buffer, size = _buffer(data)
        _check_dram(address, size)
        self._wr(self._bars[chip][1] + address, buffer, size)

    def read(self, chip, address, size):
        _check_dram(address, size)
        return self._read(self._bars[chip][1] + address, size)

    def write_l1(self, chip, address, data):
        buffer, size = _buffer(data)
        _check_l1(address, size)
        self._wr(self._bars[chip][0] + address, buffer, size)

    def read_l1(self, chip, address, size):
        _check_l1(address, size)
        return self._read(self._bars[chip][0] + address, size)

    def start(self, chip, program, done_address):
        """Reset the tile and replace its BRISC image. Execution begins at the next clock step."""
        _check_program(memoryview(program).nbytes, done_address)
        reset = self._bars[chip][0] + _RESET_OFFSET
        self._wr(reset, pack("<I", _ALL_CORES), 4)
        self._read(reset, 4)  # Fence reset before replacing the previous program.
        self.write_l1(chip, 0, program)
        self.write_l1(chip, done_address, bytes(4))
        self.read_l1(chip, done_address, 4)  # Finish uploads before releasing BRISC.
        self._wr(reset, pack("<I", _ALL_CORES & ~_BRISC), 4)
        self._done[chip] = done_address

    def wait(self, chips, max_cycles):
        """Clock all simulated chips until the selected chip IDs signal completion."""
        pending = set(chips)
        if not pending or not pending.issubset(self._done):
            raise ValueError("Expected chip IDs with started BRISC firmware")
        if max_cycles <= 0:
            raise ValueError("Expected a positive cycle budget")
        for step in range(0, max_cycles, 256):
            count = min(256, max_cycles - step)
            self._clock(count)
            pending = {chip for chip in pending if self.read_l1(chip, self._done[chip], 4) != b"\x01\0\0\0"}
            if not pending:
                return step + count
        raise TimeoutError(f"Chips {sorted(pending)} did not complete within {max_cycles} simulator steps")


def _simulate(library, program_size, output_address, output_size, done_address, max_cycles):
    program = sys.stdin.buffer.read(program_size)
    with Device(library, 1) as device:
        while header := sys.stdin.buffer.read(_WRITE.size):
            address, size = _WRITE.unpack(header)
            while size:
                chunk = sys.stdin.buffer.read(min(size, 64 << 20))
                if not chunk:
                    raise ValueError("Truncated ttsim input")
                device.write(0, address, chunk)
                address += len(chunk)
                size -= len(chunk)
        device.start(0, program, done_address)
        try:
            device.wait([0], max_cycles)
        except TimeoutError:
            raise SystemExit(_TIMEOUT) from None
        return device.read(0, output_address, output_size)


if __name__ == "__main__":
    # Keep the simulator's native stdout diagnostics out of the binary result.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        output.write(_simulate(sys.argv[1], *map(int, sys.argv[2:])))
