"""Bit-exact, transpose-free spatial averaging of NHWC activations."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)


def test_spatial_mean(tmp_path):
    rng = np.random.default_rng(853)

    def transpose(shape):
        return cnp.transpose(cnp.asarray(rng.standard_normal(shape, dtype=np.float32)), (0, 3, 1, 2))

    visible = transpose((2, 3, 5, 64))
    shared = transpose((2, 3, 5, 32))
    outputs = (
        cnp.mean(transpose((8, 7, 7, 2048)), axis=(2, 3)),
        cnp.mean(transpose((3, 3, 5, 48)), axis=(3, 2), keepdims=True),
        visible,
        cnp.mean(visible, axis=(2, 3)),
        cnp.mean(shared, axis=(2, 3)),
        cnp.mean(shared, axis=(1, 2)),
        cnp.mean(transpose((3, 3, 5, 24)), axis=(2, 3)),
        cnp.mean(transpose((3, 3, 5, 64)), axis=(1, 3)),
    )
    options = dict(backend="sonic", target="blackhole", autotune=True)
    run = mosaic.compile(*outputs, **options, output_path=tmp_path / "fused")
    separate = mosaic.compile(*outputs, **options, output_path=tmp_path / "separate", fuse_kernels=False)
    p = run.plan["performance"]
    fused = [op for op in p["operations"] if op.get("spatial_mean_tile")]
    assert sorted(op["spatial_mean_tile"] for op in fused) == [16, 128]
    assert len(p["operations"]) == len(separate.plan["performance"]["operations"]) - 2
    assert p["estimated_cycles"] < separate.plan["performance"]["estimated_cycles"]
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "mean.json"
        for actual, expected in zip(run(profile_path=path), separate(), strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(path.read_text())["totals"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])


def test_private_mean_to_projection(tmp_path):
    # Each pooling worker retains one 128-channel strip. The final
    # classifier worker writes a partial panel. Requesting the pooled
    # value separately must disable the private scratch handoff.
    rng = np.random.default_rng(961)
    features = cnp.nn.relu(cnp.asarray(rng.standard_normal((8, 3, 5, 1536), dtype=np.float32)))
    average = cnp.mean(cnp.transpose(features, (0, 3, 1, 2)), axis=(2, 3))
    weights = cnp.asarray(rng.standard_normal((1536, 499), dtype=np.float32))
    logits = average @ weights
    options = dict(backend="sonic", target="blackhole", constants=[weights], autotune=True)
    run = mosaic.compile(logits, **options, output_path=tmp_path / "paired")
    perf = run.plan["performance"]
    pooled = [op for op in perf["operations"] if op.get("pooled_projection")]
    assert [op["workers"] for op in pooled] == [96, 32]
    assert list(pooled[1]["block"]) == [8, 16, 256]
    assert pooled[1]["mma"] == 32 * 96
    visible = mosaic.compile(logits, average, **options, output_path=tmp_path / "visible")
    assert not any(op.get("pooled_projection") for op in visible.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected, _ = visible()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        assert totals["mma"] == perf["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(perf[key])
