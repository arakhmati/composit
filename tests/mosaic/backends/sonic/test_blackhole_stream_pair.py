"""Two streamed convolutions can share a private activation in result scratch."""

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


@pytest.mark.parametrize("batch,size,target", [(1, 65, "blackhole"), (8, 56, "galaxy")])
def test_streamed_convolution_pair(tmp_path, batch, size, target):
    rng = np.random.default_rng(89)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    def layer(x, channels, kernel):
        weights = tensor(channels, kernel, kernel, x.shape[-1])
        y = cnp.nn.convolution(x, weights, padding=(kernel // 2,) * 2, channels_last=True)
        mean, gain, bias = (tensor(channels) for _ in range(3))
        variance = cnp.asarray(rng.random(channels, dtype=np.float32))
        return batch_norm(y, mean, variance, gain, bias)

    # A ResNet bottleneck expansion. The 65x65 variant ends with one
    # valid pixel, and the 8x56x56 variant nearly fills the result bank.
    hidden = cnp.nn.relu(layer(tensor(batch, size, size, 64), 64, 3))
    expanded = layer(hidden, 256, 1)
    result = cnp.nn.convolution(expanded, tensor(16, 1, 1, 256), channels_last=True)
    options = dict(backend="sonic", target=target, autotune=True)
    run = mosaic.compile(result, output_path=tmp_path / "private", **options)
    p = run.plan["performance"]
    producer, consumer, tail = (op for op in p["operations"] if op["method"] == "convolution")
    workers = producer["workers"]
    assert workers == consumer["workers"] == (120 if batch == 1 else 130)
    for op in (producer, consumer):
        assert op["grid_workers"] == workers and op["chips"] == 1 and op["stage"] == 0
        assert op["wire_bytes"] == op["payload_bytes"] == op["commands"] == 0
    strips = (batch * size * size + 7) // 8
    peak = (strips + workers - 1) // workers
    assert producer["retained_output_bytes"] == consumer["retained_input_bytes"] == peak * 8 * 64 * 4
    assert consumer["retained_from"] == producer["index"]
    assert producer["max_mma_per_core"] == peak * 36 * 4
    assert consumer["max_mma_per_core"] == peak * 4 * 16
    assert p["mma"] == strips * (36 * 4 + 4 * 16 + 16)
    assert "retained_input_bytes" not in tail
    if batch != 1:
        assert producer["shift_window"] and producer["activation_pitch"] == 64
        assert producer["filter_replica_bytes"] == 9 * 64 * 64 * 4
        assert "channel_teams" not in producer
        return

    # An observable feature map still needs the ordinary store and
    # gather. Use it as an independent reference for the local handoff.
    public = mosaic.compile(result, hidden, output_path=tmp_path / "public", **options)
    assert all("retained_output_bytes" not in op for op in public.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected, _ = public()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        assert totals["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])
