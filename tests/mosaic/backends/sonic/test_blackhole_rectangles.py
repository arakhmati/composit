"""A single strip/column rectangle per worker avoids partial panel restarts."""

import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_rectangular_worker_bands(tmp_path):
    # 49 strips split into 13 unequal height bands. The ten workers in
    # each band cover two 64-channel and eight 48-channel filter panels.
    rng = np.random.default_rng(552)

    def values(*shape):
        return rng.integers(-1, 2, size=shape).astype(np.float32)

    data = values(8, 7, 7, 512)
    weight = values(512, 3, 3, 512)
    mean, gain, bias = (values(512) for _ in range(3))
    variance = np.full(512, 1 - 1e-5, dtype=np.float32)
    x = cnp.nn.convolution(cnp.asarray(data), cnp.asarray(weight), padding=(1, 1), channels_last=True)
    y = cnp.nn.relu(batch_norm(x, *map(cnp.asarray, (mean, variance, gain, bias))))
    extra = values(512)
    # The 288 KiB filter replica does not fit this SRAM budget.
    run = mosaic.compile(
        y + cnp.asarray(extra),
        output_path=tmp_path,
        backend="sonic",
        target="galaxy",
        autotune=True,
        memory_limit_bytes=768 * 1024,
    )
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert op["worker_bands"] == 13 and op["workers"] == 130
    assert op["defer_stores"] and op["max_mma_per_core"] == 4 * 4 * (9 * 512 // 16)
    assert op["mma"] == 49 * 32 * (9 * 512 // 16)
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        padded = np.pad(data, ((0, 0), (1, 1), (1, 1), (0, 0)))
        blocks = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        flat = blocks.transpose(0, 1, 2, 4, 5, 3).reshape(8, 7, 7, -1)
        product = flat @ weight.reshape(512, -1).T
        np.testing.assert_array_equal(run(), np.maximum((product - mean) * gain + bias, 0) + extra)


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
@pytest.mark.parametrize(
    "channels, width, teams, stride, crop",
    [
        (64, 56, 1, 1, 0),
        (128, 28, 2, 1, 0),
        (256, 14, 8, 1, 0),
        (512, 7, 32, 1, 0),
        (512, 7, 16, 2, 0),
        (512, 7, 16, 2, 1),
        (256, 14, 8, 2, 1),
        (128, 28, 2, 2, 0),
    ],
)
def test_filter_teams_replace_local_window(tmp_path, channels, width, teams, stride, crop):
    # The streamed 3x3 window shifts across row and image boundaries.
    # Nonuniform pixels and filters catch stale halo data at either edge.
    rng = np.random.default_rng(491)
    # Cropping to 13×13 keeps a 7×7 result but needs right and bottom
    # padding, so it cannot use the paired 14-pixel gather.
    side = width * stride - crop
    data = rng.integers(-1, 2, size=(8, side, side, channels)).astype(np.float32)
    weights = rng.integers(-1, 2, size=(channels, 3, 3, channels)).astype(np.float32)
    product = cnp.nn.convolution(
        cnp.asarray(data), cnp.asarray(weights), padding=(1, 1), strides=(stride, stride), channels_last=True
    )

    def fill(value):
        return cnp.asarray(np.full(channels, value, dtype=np.float32))

    result = cnp.nn.relu(batch_norm(product, fill(0), fill(1 - 1e-5), fill(1), fill(0)))
    run = mosaic.compile(result + fill(1), output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert op.get("channel_teams", 1) == teams
    assert op["shift_window"] and op["activation_pitch"] == channels * stride
    if channels == 512 and stride == 2:
        assert op["staged_filter"] and "filter_replica_bytes" not in op
        assert op["filter_slices_in_flight"] == 1
        assert op["activation_slots"] == 1
        assert op["block"] == [56, 32, 128]
    else:
        assert op["filter_replica_bytes"] == (channels // teams) * 9 * channels * 4
        if stride == 2:
            assert op["block"][0] <= 16
    assert ((op["block"][0] - 1) * stride + 3) * channels <= 65536 // op.get("activation_slots", 2)
    if stride == 1 and channels >= 128:
        assert op["vertical_window"] and op["activation_slots"] == 1
        assert (op["block"][0] + 2 * width + 2) * channels <= 65536
    else:
        assert not op.get("vertical_window")
    halo = {(7, 1, 0): 8, (14, 1, 0): 15, (7, 2, 0): 16}
    assert op.get("halo_row_pixels") == halo.get((width, stride, crop))
    assert op["patch_cache_bytes"] == 0
    assert op["mma"] == width * width * channels * channels * 9 // 256
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        padded = np.pad(data, ((0, 0), (1, 1), (1, 1), (0, 0)))
        blocks = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        flat = blocks[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3).reshape(8, width, width, -1)
        expected = np.maximum(flat @ weights.reshape(channels, -1).T, 0) + 1
        np.testing.assert_array_equal(run(), expected)


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_deep_projection_reads_whole_pages(tmp_path):
    # Two complete 4 KiB SRAM pages per input row. A private 32-column
    # shard lets each worker stream those pages directly to the unpacker.
    rng = np.random.default_rng(895)

    def values(*shape):
        return rng.integers(-1, 2, size=shape).astype(np.float32)

    data = values(8, 7, 7, 2048)
    weight = values(512, 1, 1, 2048)
    mean, gain, bias, extra = (values(512) for _ in range(4))
    variance = np.full(512, 1 - 1e-5, dtype=np.float32)
    x = cnp.nn.convolution(cnp.asarray(data), cnp.asarray(weight), channels_last=True)
    y = cnp.nn.relu(batch_norm(x, *map(cnp.asarray, (mean, variance, gain, bias))))
    run = mosaic.compile(y + cnp.asarray(extra), output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert op["channel_teams"] == 16
    assert op["block"] == [8, 32, 128]
    assert op["filter_replica_bytes"] == 256 * 1024
    assert op["activation_pitch"] == 2048
    assert op["block"][0] * op["activation_pitch"] * 4 == 64 * 1024
    assert op["mma"] == 49 * 32 * 128
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        product = data @ weight.reshape(512, 2048).T
        np.testing.assert_array_equal(run(), np.maximum((product - mean) * gain + bias, 0) + extra)
