"""Run all stages of a compiled Blackhole graph in one isolated simulator."""

import json
import os
from contextlib import contextmanager, suppress
from pathlib import Path
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock

from .blackhole_links import ethernet_peer
from .blackhole_profile import SonicDevice

_STRIPE = 1 << 16
_TIMEOUT = 124
# Third 32-bit word of the completion line in Blackhole's graph firmware.
_COLD, _FORWARD, _INITIALIZE = 0, 1, 2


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


def _upload(device, chips, source, inputs):
    for address, mask, size in inputs:
        targets = [chip for stage, chip in enumerate(chips) if mask & (1 << stage)]
        for physical, length in _stripes(address, size):
            data = source.read(length)
            if len(data) != length:
                raise EOFError("Truncated Blackhole graph input")
            for chip in targets:
                device.write(chip, physical, data)


def _download(device, chips, destination, outputs):
    for address, stage, size in outputs:
        for physical, length in _stripes(address, size):
            destination.write(device.read(chips[stage], physical, length))


def _launch(device, chips, plan, firmware, mode=_COLD):
    done = plan["done"]
    for stage, chip in enumerate(chips):
        count = plan["cores_per_stage"][stage]
        device.broadcast_l1(chip, plan["stage_address"], pack("<I", stage), count)
        if mode:
            device.broadcast_l1(chip, done + 8, pack("<I", mode), count)
        device.start_cores(chip, firmware, done, plan["grid_address"], count)
    budget = plan["max_cycles"]
    steps = device.wait(chips, budget, phase=("graph", "forward", "initialize")[mode])
    if mode:
        # The controller may finish releasing the final barrier before
        # its children. Do not reset a worker still polling a grid word.
        (chip,) = chips
        for core in range(1, plan["cores_per_stage"][0]):
            while device.read_l1(chip, done, 4, core) != b"\x01\0\0\0":
                if steps >= budget:
                    raise TimeoutError(f"Core {core} did not finish within {budget} simulator steps")
                step = min(256, budget - steps)
                device._clock(step)
                steps += step


def _execute(path, library, profile_path=None, *, requests=None, replies=None):
    plan, inputs, outputs = json.loads((path / "layout.json").read_text())
    firmware = (path / "firmware").read_bytes()
    with SonicDevice(library, plan["chips"], profile_path=profile_path) as device:
        chips = _stage_chips(device, plan)

        def launch(mode, source, writes):
            _upload(device, chips, source, writes)
            _launch(device, chips, plan, firmware, mode)
            if mode and profile_path is not None:
                # One stage, one host upload per range, even when the
                # firmware later rereads the same data from DRAM.
                device.phases[-1]["totals"]["host_upload_bytes"] = sum(size for _, _, size in writes)

        with (path / "inputs").open("rb") as source:
            launch(_COLD if requests is None else _INITIALIZE, source, inputs)
        if requests is None:
            with (path / "outputs").open("wb") as destination:
                _download(device, chips, destination, outputs)
            return
        replies.write(b"1")
        replies.flush()
        # Each header describes only the current mutable input ranges.
        # Even a graph with no mutable inputs sends an empty list.
        while header := requests.readline():
            launch(_FORWARD, requests, json.loads(header))
            _download(device, chips, replies, outputs)
            replies.flush()


def _prepare(path, firmware, plan, inputs, outputs, library, profile_path):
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
    return args, outputs, total


def _check_status(code, stderr, plan):
    if code == _TIMEOUT:
        raise TimeoutError(f"Blackhole graph did not complete within {plan['max_cycles']} simulator steps")
    if code:
        raise RuntimeError(f"Blackhole graph simulation failed ({code})\n{stderr.decode(errors='replace')}")


def run(firmware, plan, inputs, outputs, *, out=None, library=None, profile_path=None):
    """Submit input slices and gather ordered (address, stage, size) reads into final outputs.

    Without destination buffers, return a bytes object per read.
    """
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        args, outputs, total = _prepare(path, firmware, plan, inputs, outputs, library, profile_path)
        if out is not None and sum(buffer.nbytes for buffer in out) != total:
            raise ValueError("Blackhole output ranges do not match the destination buffers")
        result = subprocess.run(args, capture_output=True)
        _check_status(result.returncode, result.stderr, plan)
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


@contextmanager
def session(firmware, plan, constants, outputs, *, library=None, profile_path=None):
    """Keep the simulator isolated and stream mutable values directly through pipes."""
    if plan["stages"] != 1:
        raise ValueError("Blackhole sessions require a single-stage graph")
    with TemporaryDirectory() as tmp, TemporaryFile() as log:
        args, _, total = _prepare(Path(tmp), firmware, plan, constants, outputs, library, profile_path)
        args.insert(3, "--session")
        lock = Lock()
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as worker:

            def check():
                if code := worker.wait():
                    log.seek(0)
                    _check_status(code, log.read(), plan)

            def submit(inputs, out):
                with lock:
                    if worker.stdin.closed:
                        raise RuntimeError("Blackhole session is closed")
                    if sum(buffer.nbytes for buffer in out) != total:
                        raise ValueError("Blackhole output ranges do not match the destination buffers")
                    # Validate and pack every input before sending any bytes,
                    # so an invalid value cannot leave a partial request.
                    arrays = list(inputs)
                    header = [(addr, mask, value.nbytes) for addr, mask, value in arrays]
                    try:
                        worker.stdin.write(json.dumps(header, default=int).encode() + b"\n")
                        for _, _, value in arrays:
                            worker.stdin.write(memoryview(value).cast("B"))
                        worker.stdin.flush()
                        for buffer in out:
                            if worker.stdout.readinto(buffer) != buffer.nbytes:
                                raise EOFError("Truncated Blackhole session output")
                    except (EOFError, BrokenPipeError) as error:
                        check()
                        raise RuntimeError("Blackhole session ended before returning outputs") from error

            if worker.stdout.read(1) != b"1":
                worker.stdin.close()
                check()
                raise RuntimeError("Blackhole session failed to initialize")
            try:
                yield submit
            finally:
                with lock, suppress(BrokenPipeError):
                    worker.stdin.close()
        check()


if __name__ == "__main__":
    try:
        if sys.argv[1] == "--session":
            # Native simulator diagnostics must never enter the response stream.
            with os.fdopen(os.dup(1), "wb") as replies:
                os.dup2(2, 1)
                _execute(Path(sys.argv[2]), *sys.argv[3:], requests=sys.stdin.buffer, replies=replies)
        else:
            _execute(Path(sys.argv[1]), *sys.argv[2:])
    except TimeoutError:
        raise SystemExit(_TIMEOUT) from None
