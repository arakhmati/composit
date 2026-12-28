"""Check the Blackhole convolution output path with inference BatchNorm."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)


def _compile(path, *outputs, tune=True, **kwargs):
    return mosaic.compile(*outputs, output_path=path, backend="sonic", target="blackhole", autotune=tune, **kwargs)


def _tensor(rng, *shape):
    return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))


def _conv(rng, x, channels, kernel=1):
    filters = _tensor(rng, channels, kernel, kernel, x.shape[-1])
    return cnp.nn.convolution(x, filters, padding=(kernel // 2,) * 2, channels_last=True)


def _norm(rng, x):
    mean, gain, bias = (_tensor(rng, x.shape[-1]) for _ in range(3))
    variance = cnp.asarray(rng.random(x.shape[-1], dtype=np.float32))
    return batch_norm(x, mean, variance, gain, bias)


def _check_device(path, run, *outputs):
    # Include the 64-byte placeholder when no shared SRAM is available.
    plan = run.plan
    assert plan["l1_arena_bytes"] == max(64, plan["sram_bytes_per_core"])
    assert plan["l1_firmware_bytes"] == (len(run.firmware) + 63) & ~63
    assert plan["l1_stack_bytes"] == 16384 and plan["l1_completion_bytes"] == 64
    parts = ("arena", "state", "scratch", "stack", "completion", "firmware")
    assert sum(plan[f"l1_{part}_bytes"] for part in parts) == run.required_bytes
    if not os.getenv("TT_METAL_SIMULATOR"):
        return
    reference = _compile(path / "reference", *outputs, tune=False)
    profile = path / "profile.json"
    actual, expected = run(profile_path=profile), reference()
    if len(outputs) == 1:
        actual, expected = (actual,), (expected,)
    for y, ref in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(y.view(np.uint32), ref.view(np.uint32))
    totals = json.loads(profile.read_text())["totals"]
    p = run.plan["performance"]
    assert totals["mma"] == p["mma"]
    for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
        assert totals[key] == list(p[key])


def test_conv_norm_after_final_slice(tmp_path):
    # Nine K slices, a partial final 8-row tile and a second convolution
    # reading the rectified output. The second layer has no activation.
    rng = np.random.default_rng(127)
    image = _tensor(rng, 1, 9, 15, 128)
    x = cnp.nn.relu(_norm(rng, _conv(rng, image, 64, 3)))
    result = _norm(rng, _conv(rng, x, 128))
    run = _compile(tmp_path, result)
    p = run.plan["performance"]
    separate = next(c for c in p["candidates"] if c["name"] == "fused_stage")
    assert p["selected"] == "conv_norm" and p["estimated_cycles"] < separate["estimated_cycles"]
    assert p["mma"] == separate["mma"] == 17 * (4 * 72 + 8 * 4)
    assert p["dram_write_bytes"] == 9 * 15 * 128 * 4
    assert len(p["operations"]) == 4
    conv = [op for op in p["operations"] if op.get("conv_norm")]
    assert [op["fused_ops"] for op in conv] == [6, 5]
    for op in conv:
        assert op["sfpu"] and op["prepared_inverse"] and op["row_input"] and op["packed_rhs"]
        assert op["convolution_index"] < op["index"]
        assert run.plan["methods"][op["convolution_index"]] == "inline"
    _check_device(tmp_path, run, result)


def test_conv_norm_panel_reuse(tmp_path):
    # One worker owns three column tiles or three row tiles. Disable
    # shared SRAM and favor low traffic to expose every parameter read.
    rng = np.random.default_rng(128)
    outputs = tuple(
        cnp.nn.relu(_norm(rng, _conv(rng, _tensor(rng, 1, 1, rows, 160), n))) for rows, n in ((5, 48), (17, 16))
    )
    run = _compile(tmp_path, *outputs, memory_limit_bytes=524288, performance_model={"dram_bytes_per_cycle": 1})
    p = run.plan["performance"]
    assert not run.plan["cached_input_bytes"]
    assert p["selected"] == "conv_norm"
    separate = next(c for c in p["candidates"] if c["name"] == "fused_stage")
    assert run.plan["dram_bytes"] < separate["dram_bytes"]
    assert run.required_bytes == run.plan["l1_bytes"] <= 524288
    assert p["mma"] == 2 * 3 * 10
    # Read each image, filter, mean, variance, inverse, gain, bias and
    # epsilon once. Write only the two inverse vectors and final results.
    assert p["dram_read_bytes"] == 4 * (160 * (5 + 48 + 17 + 16) + 5 * (48 + 16) + 2)
    assert p["dram_write_bytes"] == 4 * (48 + 16 + 5 * 48 + 17 * 16)
    _check_device(tmp_path, run, *outputs)


def test_conv_norm_guards(tmp_path):
    rng = np.random.default_rng(129)
    image = _tensor(rng, 1, 3, 7, 32)
    exposed, shared, raw, partial, nonlinear, eligible = (_conv(rng, image, n) for n in (64, 64, 64, 63, 64, 64))
    mean, divisor, gain, bias = (_tensor(rng, 64) for _ in range(4))
    outputs = (
        exposed,
        _norm(rng, exposed),
        cnp.reshape(shared, (21, 64)),
        _norm(rng, shared),
        (raw - mean) / divisor * gain + bias,
        _norm(rng, partial),
        cnp.nn.silu(_norm(rng, nonlinear)),
        cnp.nn.relu(_norm(rng, eligible)),
    )
    # Keep an eligible control so fallback cannot hide a broken matcher.
    run = _compile(tmp_path, *outputs, performance_model={"sync_cycles": 1024})
    conv = [op for op in run.plan["performance"]["operations"] if op["method"] == "convolution"]
    assert len(conv) == 6
    assert [op["fused_ops"] for op in conv if op.get("conv_norm")] == [6]
