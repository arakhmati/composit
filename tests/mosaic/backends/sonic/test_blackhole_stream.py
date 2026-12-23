"""Resident convolution can overlap operand loads, computation and stores on five RISC-V cores."""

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


def test_streamed_conv_norm_tail(tmp_path):
    rng = np.random.default_rng(545)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    def layer(x, channels, kernel):
        weights = tensor(channels, kernel, kernel, x.shape[-1])
        y = cnp.nn.convolution(x, weights, padding=(kernel // 2,) * 2, channels_last=True)
        mean, gain, bias = (tensor(channels) for _ in range(3))
        variance = cnp.asarray(rng.random(channels, dtype=np.float32))
        return batch_norm(y, mean, variance, gain, bias)

    # Three K slices (128 + 128 + 64) exercise a short final slice. Reuse the harts
    # for padded 3x3 gathers and let a regular convolution read the panel
    # with only one valid pixel in the last strip.
    x = cnp.nn.relu(layer(tensor(1, 33, 33, 320), 64, 1))
    x = layer(x, 128, 3)
    y = cnp.nn.convolution(x, tensor(16, 1, 1, 128), channels_last=True)

    def compile_graph(name, tune=True, **kwargs):
        return mosaic.compile(
            y, output_path=tmp_path / name, backend="sonic", target="blackhole", autotune=tune, **kwargs
        )

    run = compile_graph("stream")
    p = run.plan["performance"]
    first, second, tail = [op for op in p["operations"] if op["method"] == "convolution"]
    for conv in (first, second):
        assert conv["conv_norm"] and conv["packed_rhs"] and conv["row_input"]
        assert conv["riscv_cores_per_worker"] == 5 and conv["buffer_slots"] == 2
        # The three queues issue concurrently. These cuts share LHS
        # rows over multiple panels, bounded below by four phases.
        assert 4 <= conv["replay_words_per_mma"] < 10
        assert conv["workers"] == conv["grid_workers"] > 1
        assert conv["dram_write_bytes"] == 0
    for op, depth in ((first, 320), (second, 576)):
        pitch = op["activation_pitch"]
        assert pitch == min(depth, 1024, (128 // op["block"][0]) * 128)
        assert pitch % 128 == 0 or pitch == depth
    assert "buffer_slots" not in tail
    assert p["mma"] == 137 * (4 * 20 + 8 * 36 + 8)
    assert p["dram_write_bytes"] == 33 * 33 * 16 * 4

    # At the DRAM-only budget the streaming ports cannot address the
    # intermediate activation, even though the tile geometry is unchanged.
    tight = compile_graph("tight", memory_limit_bytes=512 * 1024)
    assert not tight.plan["cached_input_bytes"]
    assert tight.plan["performance"]["dram_write_bytes"] > p["dram_write_bytes"]
    assert all("riscv_cores_per_worker" not in op for op in tight.plan["performance"]["operations"])

    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        expected = compile_graph("reference", tune=False)()
        for actual in (run(), run(profile_path=profile)):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        assert totals["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])


@pytest.mark.parametrize("size,depth,channels", [(113, 64, 144), (49, 16, 4096), (79, 512, 128)])
def test_streamed_replica_norm(tmp_path, size, depth, channels):
    # Multiple column blocks plus a short tail. Read each of four full
    # parameter vectors once even when the last block has a different pitch.
    rng = np.random.default_rng(546)
    data = cnp.asarray(rng.standard_normal((1, size, size, depth), dtype=np.float32))
    weight = cnp.asarray(rng.standard_normal((channels, 1, 1, depth), dtype=np.float32))
    x = cnp.nn.convolution(data, weight, channels_last=True)
    mean, gain, bias = (cnp.asarray(rng.standard_normal(channels, dtype=np.float32)) for _ in range(3))
    variance = cnp.asarray(rng.random(channels, dtype=np.float32))
    norm = batch_norm(x, mean, variance, gain, bias)
    tail = cnp.asarray(rng.standard_normal((16, 1, 1, channels), dtype=np.float32))
    y = cnp.nn.convolution(norm, tail, channels_last=True)

    def compile_graph(name, tune):
        return mosaic.compile(y, output_path=tmp_path / name, backend="sonic", target="blackhole", autotune=tune)

    run = compile_graph("stream", True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    if channels == 4096:
        # A 256 KiB filter fits, but the eight-bit parameter stride
        # would wrap to zero. Keep the panel-wise parameter loads.
        assert "filter_replica_bytes" not in op and "resident_norm_bytes" not in op
        return
    assert op["riscv_cores_per_worker"] == 5
    assert op["filter_replica_bytes"] == channels * depth * 4
    assert op["resident_norm_bytes"] == channels * 4 * 4
    assert op["activation_pitch"] == depth
    if channels == 128:
        # A complete output strip stays on one worker, even on the
        # final partial strip. The busiest worker owns one extra strip.
        strips = (size * size + 7) // 8
        peak = (strips + op["workers"] - 1) // op["workers"]
        assert op["whole_strips"] and op["block"] == [32, channels, 128]
        assert op["max_mma_per_core"] == peak * (channels // 16) * (depth // 16)
    else:
        assert channels % op["block"][1]
    if os.getenv("TT_METAL_SIMULATOR"):
        expected = compile_graph("reference", False)()
        np.testing.assert_array_equal(run().view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("batch", [8, 9])
@pytest.mark.parametrize("channels", [496, 512])
def test_streamed_store_budget(tmp_path, batch, channels):
    # The stride-2 projection of a 56x56 feature map. At batch 8
    # every worker can finish reading before the first output store.
    # Batch 9 needs more than the 208-tile bank even with balanced cuts.
    # 31 column tiles force staged filters. 32 allow worker teams.
    rng = np.random.default_rng(547)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    x = cnp.nn.convolution(tensor(batch, 56, 56, 256), tensor(channels, 1, 1, 256), strides=(2, 2), channels_last=True)
    y = batch_norm(
        x, tensor(channels), cnp.asarray(rng.random(channels, dtype=np.float32)), tensor(channels), tensor(channels)
    )
    z = cnp.nn.convolution(y, tensor(16, 1, 1, channels), channels_last=True)
    run = mosaic.compile(z, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert op["riscv_cores_per_worker"] == 5 and op["workers"] == 130
    assert op["mma"] == batch * 98 * channels
    fits = op["max_mma_per_core"] <= 208 * 16
    assert fits == (batch == 8)
    assert bool(op.get("defer_stores")) == fits
    if channels == 512:
        teams = op["channel_teams"]
        smallest = op["workers"] // teams
        assert op["max_mma_per_core"] == (batch * 98 + smallest - 1) // smallest * (channels // teams)
    elif batch == 8:
        cut = op["cut_strips"]
        assert cut > 1 and 8 * 98 % cut == 0
        assert op["max_mma_per_core"] == ((8 * 98 * 31 // cut + 129) // 130) * cut * 16 <= 208 * 16


@pytest.mark.parametrize("batch,side", [(8, 33), (9, 33), (8, 65)])
def test_streamed_row_samples(tmp_path, batch, side):
    # A page can straddle a row and even a batch boundary. Nine images
    # leave an incomplete strip. Larger images exceed the free RHS slots.
    rng = np.random.default_rng(549)
    data = rng.integers(-2, 3, (batch, side, side, 256)).astype(np.float32)
    weight = rng.integers(-2, 3, (512, 1, 1, 256)).astype(np.float32)
    x = cnp.nn.convolution(cnp.asarray(data), cnp.asarray(weight), strides=(2, 2), channels_last=True)
    zeros = np.zeros(512, dtype=np.float32)
    ones = np.ones_like(zeros)
    y = batch_norm(x, *map(cnp.asarray, (zeros, ones - 1e-5, ones, zeros))) + cnp.asarray(ones)
    run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert "input_tile" not in op
    samples = data[:, ::2, ::2]
    if batch == 8 and side == 33:
        assert op["sampled_input_bytes"] == samples.nbytes
        assert op["activation_pitch"] == 256 and op["channel_teams"] >= 4
        if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
            np.testing.assert_array_equal(run(), samples @ weight[:, 0, 0].T + 1)
    else:
        assert "sampled_input_bytes" not in op


@pytest.mark.parametrize("pixels", [1031, 1567])
def test_streamed_channel_teams(tmp_path, pixels):
    # The team boundaries cross physical ten-worker columns. Distinct
    # integer parameters make a wrong filter or normalization offset
    # visible without introducing an FP32 tolerance.
    rng = np.random.default_rng(548)

    def values(*shape):
        return rng.integers(-2, 3, size=shape).astype(np.float32)

    depth, columns = 1024, 256
    data, filters = values(1, 1, pixels, depth), values(columns, 1, 1, depth)
    x = cnp.nn.convolution(cnp.asarray(data), cnp.asarray(filters), channels_last=True)
    mean, gain, bias, extra = (values(columns) for _ in range(4))
    variance = np.full(columns, 1 - 1e-5, dtype=np.float32)
    y = batch_norm(x, *map(cnp.asarray, (mean, variance, gain, bias))) + cnp.asarray(extra)
    run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    if pixels == 1031:
        # 129 padded strips over 130 workers. The busiest worker reaches
        # the threshold, but average traffic does not justify a multicast.
        assert op["mma"] < op["workers"] * 1024
        assert op["max_mma_per_core"] >= 1024
        assert "channel_teams" not in op
        return
    teams = op["channel_teams"]
    width = columns // teams
    assert teams > 1 and op["workers"] == 130
    assert op["block"][1] == width
    assert op["resident_norm_bytes"] == 16 * width
    assert op["filter_replica_bytes"] == filters.nbytes // teams <= 256 * 1024
    # The smallest team has the largest interval, including padding
    # for the final partial strip. All of its outputs fit until the barrier.
    smallest = op["workers"] // teams
    tiles = ((pixels + 7) // 8 + smallest - 1) // smallest * (width // 16)
    assert tiles <= 208 and op["defer_stores"]
    assert op["max_mma_per_core"] == tiles * (depth // 16)
    assert op["mma"] == 196 * 16 * 64

    # Count the actual panel groups independently, including unequal
    # team sizes and partial strips. Each group issues one Z reset.
    height = op["block"][0] // 8
    groups = (width + 63) // 64
    unpack = 0
    for team in range(teams):
        size = ((team + 1) * 130 + teams - 1) // teams - (team * 130 + teams - 1) // teams
        for worker in range(size):
            strips = 196 // size + (worker < 196 % size)
            blocks = (strips + height - 1) // height
            unpack += strips * 8 * groups + blocks * (width // 16 + groups)
    assert op["replay_words_per_mma"] == max(4, (unpack + 196 * 16 - 1) // (196 * 16))
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected = (data @ filters[:, 0, 0].T - mean) * gain + bias + extra
        np.testing.assert_array_equal(actual, expected)
        cores = json.loads(profile.read_text())["phases"][0]["cores"]
        counts = [c["mvmul"] // 4 for c in cores if c["scheduled"]]
        assert len(counts) == 130 and min(counts) > 0
        assert sum(counts) == op["mma"]
        assert max(counts) == op["max_mma_per_core"]
