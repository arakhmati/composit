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

    # Three K slices (128 + 128 + 64) force slot reuse. Restart the harts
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
        assert conv["replay_words_per_mma"] == 11
        assert conv["workers"] == conv["grid_workers"] > 1
        assert conv["dram_write_bytes"] == 0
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
