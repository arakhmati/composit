"""Stream 1x1 projections through tiled and row-major L1 layouts."""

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


def test_shallow_expansion_reuses_activation_rows(tmp_path):
    rng = np.random.default_rng(565)
    x = rng.integers(-1, 2, size=(8, 56, 56, 64)).astype(np.float32)
    w = rng.integers(-1, 2, size=(256, 1, 1, 64)).astype(np.float32)
    y = cnp.nn.convolution(cnp.asarray(x), cnp.asarray(w), channels_last=True)
    zeros = np.zeros(256, dtype=np.float32)
    ones = np.ones_like(zeros)
    z = cnp.nn.relu(batch_norm(y, *map(cnp.asarray, (zeros, ones - 1e-5, ones, zeros))))
    run = mosaic.compile(z + cnp.asarray(ones), output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    # Each worker keeps the same 32 input rows for both 128-channel panels.
    assert op["whole_strips"] and op["block"] == [32, 128, 128]
    assert op["activation_pitch"] == 64 and op["filter_replica_bytes"] == w.nbytes
    strips = (8 * 56 * 56 // 8 + op["workers"] - 1) // op["workers"]
    assert op["max_mma_per_core"] == strips * (256 // 16) * (64 // 16)
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        np.testing.assert_array_equal(run(), np.maximum(x @ w[:, 0, 0, :].T, 0) + 1)


@pytest.mark.parametrize(
    "side,depth,stride,channels", [(14, 256, 1, 256), (14, 256, 1, 512), (14, 256, 2, 2048), (28, 128, 1, 128)]
)
def test_depth_tiled_stream_handoff(tmp_path, side, depth, stride, channels):
    rng = np.random.default_rng(564)

    def data(*shape):
        return rng.integers(-1, 2, size=shape).astype(np.float32)

    x = data(8, side, side, depth)
    a = data(4 * depth, 1, 1, depth)
    b = data(channels, 1, 1, 4 * depth)

    def project(x, w, step=1):
        y = cnp.nn.convolution(x, cnp.asarray(w), strides=(step, step), channels_last=True)
        zeros = np.zeros(w.shape[0], dtype=np.float32)
        ones = np.ones_like(zeros)
        return cnp.nn.relu(batch_norm(y, *map(cnp.asarray, (zeros, ones - 1e-5, ones, zeros))))

    p = project(cnp.asarray(x), a)
    q = project(p, b, stride)
    extra = data(channels)
    run = mosaic.compile(q + cnp.asarray(extra), output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    plan = run.plan["performance"]
    first, second = (op for op in plan["operations"] if op["method"] == "convolution")
    if channels == 512:
        # The larger output shifts the intermediate by half a page in
        # this two-layer graph. Retain NHWC and the original spatial cut.
        assert "output_tile" not in first and "input_tile" not in second
        assert second["block"] == [16, 64, 128]
        assert second["activation_pitch"] == 1024
    else:
        assert tuple(first["output_tile"]) == tuple(second["input_tile"]) == (8, 128)
    assert "input_tile" not in first and "output_tile" not in second
    if depth == 128:
        # A complete filter fits, but four depth-panel replicas across
        # disjoint teams reduce aggregate shared SRAM traffic.
        assert first["channel_teams"] == 4
        assert first["filter_replica_bytes"] == a.nbytes // 4
        # Four pages per bank. Let the first matrix slice run before
        # all 512 input channels arrive.
        assert second["block"] == [32, 128, 128]
        assert second["activation_pitch"] == 128
    if depth == 256 and stride == 1 and channels == 256:
        # Start unpacking the first 8-page depth panel while the
        # next panel fills in the second activation bank.
        assert second["block"] == [64, 64, 128]
        assert second["activation_pitch"] == 128
        assert second["channel_teams"] == channels // 64
    if stride == 2:
        assert second["sampled_input_bytes"] == 8 * 7 * 7 * 1024 * 4
        local = max(second["compute_cycles"], second["dram_cycles"], second["noc_cycles"])
        assert second["estimated_cycles"] == local + second["sync_cycles"] + second["firmware_cycles"]
        assert plan["estimated_cycles"] == (
            plan["roofline"]["with_noc_cycles"] + plan["sync_cycles"] + plan["firmware_cycles"]
        )
    else:
        assert "sampled_input_bytes" not in second
    # The first packed weight is issued before normalization preparation.
    assert any(
        item["bytes"] == a.nbytes and item["issue_before"] < first["index"] and item["consume_at"] == first["index"]
        for item in plan["prefetches"]
    )
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        y = np.maximum(0, x @ a[:, 0, 0, :].T)
        np.testing.assert_array_equal(run(), np.maximum(0, y[:, ::stride, ::stride, :] @ b[:, 0, 0, :].T) + extra)
