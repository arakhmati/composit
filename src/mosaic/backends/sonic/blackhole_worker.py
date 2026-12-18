"""Run all stages of a compiled Blackhole graph in one isolated simulator."""

import json
import os
from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory

from .blackhole_links import ethernet_peer
from .blackhole_profile import SonicDevice

_STRIPE = 1 << 16
_TIMEOUT = 124


def _stripes(address, size):
    """Map a virtual byte range to (BAR4 address, bytes) without crossing a bank stripe."""
    if address < 0 or size <= 0:
        raise ValueError("Expected a nonempty Blackhole DRAM range")
    while size:
        stripe, offset = divmod(address, _STRIPE)
        group, bank = divmod(stripe, 8)
        length = min(size, _STRIPE - offset)
        # The first stripe in every bank is reserved for firmware.
        yield (bank << 32) + (group + 1) * _STRIPE + offset, length
        size -= length
        address += length


def _stage_chips(device, plan):
    """Map logical stages to physical chips and check both ends before any uploads."""
    routes = plan["routes"]
    if len(routes) + 1 != plan["stages"] or plan["stages"] > plan["chips"]:
        raise ValueError("Expected one Blackhole link between each pair of successive stages")
    if routes:
        device._clock(256)  # Let Ethernet firmware publish its boot results.
    order = [0]
    for parent, tx, child, rx in routes:
        if parent != order[-1] or child in order or not 0 <= child < plan["chips"]:
            raise ValueError("Expected a connected Blackhole pipeline starting at chip 0")
        if ethernet_peer(device, parent, tx)[:2] != (child, rx) or ethernet_peer(device, child, rx)[:2] != (parent, tx):
            raise RuntimeError(f"Expected Blackhole Ethernet link {parent}:{tx} to {child}:{rx}")
        order.append(child)
    return order


def _execute(path, library, profile_path=None):
    plan, inputs, outputs = json.loads((path / "layout.json").read_text())
    firmware = (path / "firmware").read_bytes()
    with SonicDevice(library, plan["chips"], profile_path=profile_path) as device:
        chips = _stage_chips(device, plan)
        with (path / "inputs").open("rb") as source:
            for address, mask, size in inputs:
                targets = [chip for stage, chip in enumerate(chips) if mask & (1 << stage)]
                for physical, length in _stripes(address, size):
                    data = source.read(length)
                    if len(data) != length:
                        raise EOFError("Truncated Blackhole graph input")
                    for chip in targets:
                        device.write(chip, physical, data)
        for stage, chip in enumerate(chips):
            count = plan["cores_per_stage"][stage]
            device.broadcast_l1(chip, plan["stage_address"], pack("<I", stage), count)
            device.start_cores(chip, firmware, plan["done"], plan["grid_address"], count)
        device.wait(chips, plan["max_cycles"], phase="graph")
        with (path / "outputs").open("wb") as destination:
            for address, stage, size in outputs:
                for physical, length in _stripes(address, size):
                    destination.write(device.read(chips[stage], physical, length))


def run(firmware, plan, inputs, outputs, *, out=None, library=None, profile_path=None):
    """Submit input slices and gather ordered (address, stage, size) reads into final outputs.

    Without destination buffers, return a bytes object per read.
    """
    chips = plan["chips"]
    variable = "TT_METAL_SIMULATOR" if chips == 1 else f"COMPOSIT_BLACKHOLE_X{chips}_SIMULATOR"
    library = library or os.environ.get(variable)
    if not library:
        raise ValueError(f"Set {variable} to the {chips}-chip Blackhole simulator")
    config = {
        key: plan[key]
        for key in (
            "chips",
            "stages",
            "routes",
            "done",
            "stage_address",
            "max_cycles",
            "grid_address",
            "cores_per_stage",
        )
    }
    outputs = list(outputs)
    if any(address < 0 or not 0 <= stage < plan["stages"] or size <= 0 for address, stage, size in outputs):
        raise ValueError("Invalid Blackhole graph output address, stage or size")
    total = sum(size for _, _, size in outputs)
    if out is not None and sum(buffer.nbytes for buffer in out) != total:
        raise ValueError("Blackhole output ranges do not match the destination buffers")

    # libttsim is process-global and can terminate the process on a fault.
    # Stream each distinct input range once, even when multiple ranks share it.
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "firmware").write_bytes(firmware)
        writes = []
        with (path / "inputs").open("wb") as source:
            for address, mask, array in inputs:
                if not 0 <= mask < 1 << plan["stages"]:
                    raise ValueError("Invalid Blackhole graph input stage mask")
                if mask:
                    writes.append((address, mask, array.nbytes))
                    source.write(memoryview(array).cast("B"))
        (path / "layout.json").write_text(json.dumps((config, writes, outputs), default=int))
        args = [sys.executable, "-m", __name__, path, library]
        if profile_path is not None:
            args.append(profile_path)
        result = subprocess.run(args, capture_output=True)
        if result.returncode == _TIMEOUT:
            raise TimeoutError(f"Blackhole graph did not complete within {plan['max_cycles']} simulator steps")
        if result.returncode:
            raise RuntimeError(
                f"Blackhole graph simulation failed ({result.returncode})\n{result.stderr.decode(errors='replace')}"
            )
        result_path = path / "outputs"
        if result_path.stat().st_size != total:
            raise RuntimeError("Unexpected Blackhole graph output size")
        with result_path.open("rb") as source:
            if out is None:
                return [source.read(size) for _, _, size in outputs]
            # The worker writes each tensor's slices consecutively in logical
            # rank order. Avoid a second full-size host copy when joining them.
            for buffer in out:
                if source.readinto(buffer) != buffer.nbytes:
                    raise RuntimeError("Truncated Blackhole graph output")
        return out


if __name__ == "__main__":
    try:
        _execute(Path(sys.argv[1]), *sys.argv[2:])
    except TimeoutError:
        raise SystemExit(_TIMEOUT) from None
