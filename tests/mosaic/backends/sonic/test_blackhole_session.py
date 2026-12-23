"""Repeated single-stage forwards retain frozen constants across BRISC resets."""

import json
import os
import shutil
from unittest.mock import Mock, call

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.numpy.core import create_input
from mosaic.backends.sonic import blackhole_worker
from mosaic.backends.sonic.blackhole_program import BlackholeProgram


def test_session_drains_every_worker():
    device = object.__new__(blackhole_worker.SonicDevice)
    device.path = None
    device._done = {0: 128}
    device._clock = Mock()
    device.start_cores = Mock()
    device.broadcast_l1 = Mock()
    device.read_l1 = Mock()
    plan = dict(max_cycles=512, cores_per_stage=[3], stage_address=256, grid_address=192, done=128)
    # The controller finished, but the final worker still has to
    # acknowledge the barrier before the host can overwrite its grid.
    ready = b"\x01\0\0\0"
    device.read_l1.side_effect = [ready, ready, bytes(4), ready]
    blackhole_worker._launch(device, [0], plan, b"firmware", mode=1)
    device.broadcast_l1.assert_called_with(0, 136, ready, 3)
    device.start_cores.assert_called_once_with(0, b"firmware", 128, 192, 3, reuse_program=True)
    assert device._clock.call_args_list == [call(256), call(256)]
    assert device.read_l1.call_args_list == [
        call(0, 128, 4),
        call(0, 128, 4, 1),
        call(0, 128, 4, 2),
        call(0, 128, 4, 2),
    ]

    device.read_l1.side_effect = [ready, bytes(4), bytes(4)]
    with pytest.raises(TimeoutError, match="Core 1"):
        blackhole_worker._launch(device, [0], plan, b"firmware", mode=2)


def test_session_rejects_pipeline():
    run = object.__new__(BlackholeProgram)
    run.plan = {"stages": 2}
    with pytest.raises(ValueError, match="single-stage"), run.session():
        pytest.fail("A pipeline cannot retain a single-stage arena")


@pytest.mark.parametrize("oversize", [None, "linker", "budget"])
def test_stream_firmware_fits_before_changing_schedule(oversize):
    run = object.__new__(BlackholeProgram)
    plan = {}
    layout = {"reserved": 256}
    fast, small = (bytes(65), layout), (bytes(64), layout)
    run._build = Mock(side_effect=[MemoryError() if oversize == "linker" else fast, small])
    run._fit_firmware(plan, 320 if oversize else 384, stream=True)
    assert run._build.call_args_list == [call(False, "-O3")] + ([call(False, "-Os")] if oversize else [])
    assert plan["firmware_optimization"] == ("-Os" if oversize else "-O3")
    assert run.required_bytes == layout["reserved"] + plan["l1_firmware_bytes"] == (320 if oversize else 384)
    run.plan = plan
    run._build = Mock(return_value=(b"profile", layout))
    assert run.profile_firmware == b"profile"
    run._build.assert_called_once_with(True, plan["firmware_optimization"])


def test_stream_firmware_rejects_both_images():
    run = object.__new__(BlackholeProgram)
    run._build = Mock(return_value=(bytes(65), {"reserved": 256}))
    with pytest.raises(MemoryError, match="384 L1 bytes"):
        run._fit_firmware({}, 383, stream=True)


requires_sim = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 cross-compiler",
)


@requires_sim
def test_session_reuses_frozen_weight(tmp_path):
    rng = np.random.default_rng(763)
    x = rng.integers(-2, 3, (129, 64)).astype(np.float32)
    weight = rng.integers(-2, 3, (64, 128)).astype(np.float32)
    constant = cnp.asarray(weight)
    y = cnp.nn.relu(create_input("x", lambda: x, x.shape, x.dtype) @ constant)
    run = mosaic.compile(
        y, backend="sonic", target="blackhole", output_path=tmp_path, constants=[constant], autotune=True
    )
    original = weight.copy()
    weight.fill(0)  # The lazy session compiler must use the original snapshot.
    profile = tmp_path / "session.json"
    with run.session(profile_path=profile) as forward:
        plan = forward.plan
        perf = plan["performance"]
        cold, warm = perf["issue_roofline"], perf["forward_issue_roofline"]
        assert cold["matrix_cycles"] == warm["matrix_cycles"]
        assert cold["dram_cycles"] > warm["dram_cycles"] and cold["noc_cycles"] > warm["noc_cycles"]
        assert warm["dram_cycles"] == (x.nbytes + perf["dram_write_bytes"] + 383) // 384
        assert warm["noc_cycles"] == (perf["noc_bytes"] - weight.nbytes + 3839) // 3840
        (pinned,) = perf["persistent_inputs"]
        assert pinned["input"] in plan["packed_inputs"]
        assert pinned["bytes"] == perf["persistent_input_bytes"] == original.nbytes
        assert pinned["sram_offset"] + original.nbytes <= plan["cores_per_stage"][0] * plan["sram_bytes_per_core"]
        np.testing.assert_array_equal(forward(), np.maximum(0, x @ original))

        # Neither invalid call may advance the session or leave a partial request.
        with pytest.raises(ValueError, match="writable"):
            forward(out=np.empty(y.shape, np.float64))
        x = x.view(np.int32)
        with pytest.raises(ValueError, match="shape or dtype"):
            forward()
        x = -x.view(np.float32)
        out = np.empty(y.shape, np.float32)
        assert forward(out=out) is out
        np.testing.assert_array_equal(out, np.maximum(0, x @ original))

    with pytest.raises(RuntimeError, match="closed"):
        forward()
    phases = json.loads(profile.read_text())["phases"]
    assert [p["name"] for p in phases] == ["initialize", "forward", "forward"]
    assert phases[0]["totals"]["host_upload_bytes"] == phases[0]["totals"]["dram_read_bytes"] == original.nbytes
    assert phases[0]["totals"]["firmware_upload_bytes"] > 0
    for phase in phases[1:]:
        assert phase["totals"]["firmware_upload_bytes"] == 0
        assert phase["totals"]["dram_read_bytes"] == perf["forward_dram_read_bytes"] == x.nbytes
        assert phase["totals"]["mma"] == perf["mma"]
        assert phase["totals"]["host_upload_bytes"] == x.nbytes
    # Reopening a session initializes another device. Cold one-shot calls
    # keep using the original, independent firmware.
    with run.session() as another:
        assert another.plan is plan
        np.testing.assert_array_equal(another(), out)
    np.testing.assert_array_equal(run(), out)


@requires_sim
def test_session_frozen_only_in_dram(tmp_path):
    # No L1 arena, two outputs, and an empty request on each forward.
    x = np.arange(-32, 32, dtype=np.float32)
    value = cnp.asarray(x)
    run = mosaic.compile(
        value + value,
        cnp.nn.relu(value),
        backend="sonic",
        target="blackhole",
        output_path=tmp_path,
        constants=[value],
        memory_limit_bytes=512 * 1024,
    )
    profile = tmp_path / "dram.json"
    with run.session(profile_path=profile) as forward:
        assert not forward.plan["performance"]["persistent_input_bytes"]
        for _ in range(2):
            doubled, positive = forward()
            np.testing.assert_array_equal(doubled, 2 * x)
            np.testing.assert_array_equal(positive, np.maximum(0, x))
    phases = json.loads(profile.read_text())["phases"]
    assert [p["totals"]["host_upload_bytes"] for p in phases] == [x.nbytes, 0, 0]
    assert all(p["totals"]["dram_read_bytes"] > 0 for p in phases[1:])
