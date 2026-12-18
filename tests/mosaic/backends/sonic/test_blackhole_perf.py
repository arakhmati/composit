"""Validate Sonic counters against the transfers and instructions in Sonic firmware."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os

import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic.blackhole_profile import SonicDevice

pytestmark = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR"),
    reason="requires a Blackhole simulator",
)


@pytest.mark.parametrize(
    "limit,reads,a_bytes,b_bytes",
    [
        (8704, 3, 2048, 4096),  # One full A transfer and two B panels.
        (6656, 10, 4096, 4096),  # Two B panels and eight A tiles.
        (6144, 10, 2048, 8192),  # Two A panels and eight B tiles.
        (5632, 16, 4096, 8192),  # Stream both operands.
    ],
)
def test_gemm_profile(tmp_path, limit, reads, a_bytes, b_bytes):
    rng = np.random.default_rng(11)
    a = rng.integers(-4, 5, (16, 32)).astype(np.float32)
    b = rng.integers(-4, 5, (32, 32)).astype(np.float32)
    run = mosaic.compile(
        cnp.asarray(a) @ cnp.asarray(b),
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        memory_limit_bytes=limit,
    )
    path = tmp_path / "gemm.json"
    expected = run()
    assert not path.exists()
    np.testing.assert_array_equal(expected, a @ b, strict=True)
    np.testing.assert_array_equal(run(profile_path=path), expected, strict=True)

    report = json.loads(path.read_text())
    (phase,) = report["phases"]
    (chip,) = phase["chips"]
    assert phase["name"] == "gemm"
    assert report["totals"]["steps"] == phase["totals"]["steps"] > 0
    assert report["totals"]["wait_wall_ns"] == phase["totals"]["wait_wall_ns"] > 0
    # Four output tiles, each with two K blocks. Each block needs two
    # unpacks and four MVMUL fidelity phases. Each output needs two packs.
    for counters in (chip, phase["totals"], report["totals"]):
        assert counters["mvmul"] == 32
        assert counters["mma"] == 8
        assert counters["dram_reads"] == reads
        assert counters["dram_writes"] == 4
        assert counters["dram_read_bytes"] == a_bytes + b_bytes
        assert counters["dram_write_bytes"] == 2048
        assert counters["dram_read_bytes_per_bank"] == [a_bytes, b_bytes, 0, 0, 0, 0, 0, 0]
        assert counters["dram_write_bytes_per_bank"] == [0, 0, 2048, 0, 0, 0, 0, 0]
        assert counters["ethernet_tx_bytes"] == counters["ethernet_rx_bytes"] == 0


def _repeat(path, firmware, plan, a, b):
    def address(operand):
        return (plan[operand + "_BANK"] << 32) + plan["DRAM_BASE"]

    # A single native tile per operand has the same order in DRAM and NumPy.
    steps = []
    with SonicDevice(os.environ["TT_METAL_SIMULATOR"], 1, profile_path=path) as device:
        device.write(0, address("B"), b)
        for name, x in (("first", a), ("second", -a)):
            device.write(0, address("A"), x)
            device.start(0, firmware, plan["DONE"])
            steps.append(device.wait([0], 8192, phase=name))
            result = device.read(0, address("C"), plan["C_STEP"])
            np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4").reshape(8, 16), x @ b)
    return steps


def test_profile_separates_waits_and_excludes_host_copies(tmp_path):
    a = np.arange(128, dtype=np.float32).reshape(8, 16)
    b = np.eye(16, dtype=np.float32)
    run = mosaic.compile(cnp.asarray(a) @ cnp.asarray(b), output_path=tmp_path, backend="sonic", target="blackhole")
    path = tmp_path / "phases.json"
    # A simulator fault can terminate its process, so isolate the raw Device.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
        steps = pool.submit(_repeat, path, run.profile_firmware, dict(run.plan), a, b).result()
    report = json.loads(path.read_text())
    phases = report["phases"]
    assert [phase["name"] for phase in phases] == ["first", "second"]
    assert [phase["totals"]["steps"] for phase in phases] == steps
    assert report["totals"]["steps"] == sum(steps)
    assert report["totals"]["wait_wall_ns"] == sum(phase["totals"]["wait_wall_ns"] for phase in phases)
    for phase in phases:
        (chip,) = phase["chips"]
        assert phase["totals"]["mvmul"] == chip["mvmul"] == 4
        assert phase["totals"]["dram_read_bytes"] == chip["dram_read_bytes"] == 1536
        assert phase["totals"]["dram_write_bytes"] == chip["dram_write_bytes"] == 512
    assert report["totals"]["mvmul"] == 8
    assert report["totals"]["dram_read_bytes_per_bank"] == [1024, 2048, 0, 0, 0, 0, 0, 0]
    assert report["totals"]["dram_write_bytes_per_bank"] == [0, 0, 1024, 0, 0, 0, 0, 0]
