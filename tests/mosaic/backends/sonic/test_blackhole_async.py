"""Exercise independent NoC transaction slots on staged convolutions."""

import json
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
@pytest.mark.parametrize("pixels", [9389, 11999])
def test_streamed_dma_slot_reuse(tmp_path, pixels):
    # Three depth slices, a partial strip and 17 output tiles. The
    # filter cannot fit a replica or divide equally into channel teams.
    # Both cases rotate the two output IDs more than once. Only the
    # smaller one can defer all stores until the compute phase ends.
    rng = np.random.default_rng(549)

    def values(*shape):
        return rng.integers(-2, 3, size=shape).astype(np.float32)

    channels = 272
    data = values(1, 1, pixels, channels)
    weights = values(channels, 1, 1, channels)
    mean, gain, bias, extra = (values(channels) for _ in range(4))
    variance = np.full(channels, 1 - 1e-5, dtype=np.float32)
    product = cnp.nn.convolution(cnp.asarray(data), cnp.asarray(weights), channels_last=True)
    output = batch_norm(product, *map(cnp.asarray, (mean, variance, gain, bias))) + cnp.asarray(extra)
    run = mosaic.compile(output, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    (op,) = (o for o in run.plan["performance"]["operations"] if o.get("conv_norm"))
    assert "filter_replica_bytes" not in op
    assert bool(op.get("defer_stores")) == (pixels == 9389)
    ids = op["noc_transaction_ids"]
    assert set(ids) == {"activation", "filter", "output"}
    assert all(len(pair) == op["buffer_slots"] == 2 for pair in ids.values())
    tags = {tag for pair in ids.values() for tag in pair}
    assert len(tags) == 6 and min(tags) >= 0 and max(tags) < 16
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected = (data @ weights[:, 0, 0].T - mean) * gain + bias + extra
        np.testing.assert_array_equal(actual, expected)
        assert json.loads(profile.read_text())["totals"]["mma"] == ((pixels + 7) // 8) * 17 * 17
