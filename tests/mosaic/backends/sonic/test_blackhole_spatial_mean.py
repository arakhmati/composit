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
