"""Check fused channel operations against individual Blackhole kernels."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import group_norm

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)


def test_channel_tiles(tmp_path):
    rng = np.random.default_rng(21)

    def tensor(rows, width):
        return cnp.asarray(rng.standard_normal((1, rows, width), dtype=np.float32))

    x = rng.standard_normal((1, 120, 1024), dtype=np.float32)
    denominators = rng.uniform(-2, 2, 1024).astype(np.float32)
    # The first strip requires the scalar fallback for range reduction.
    # The last strip exercises signed zero divisors in the vector kernel.
    maximum = np.finfo(np.float32).max
    denominators[:6] = [0.0, -0.0, np.inf, -np.inf, maximum, -maximum]
    denominators[-2:] = [0.0, -0.0]
    x[:, :, 4:6] = 1e38
    normalized = (cnp.asarray(x) - tensor(1, 1024)) / cnp.asarray(denominators)
    outputs = (
        cnp.nn.relu(normalized * tensor(1, 1024) + tensor(1, 1024)),
        tensor(1920, 64) * tensor(1, 64) + tensor(1, 64),
        cnp.nn.gelu(tensor(120, 384) + tensor(1, 384)),
        cnp.nn.silu(tensor(120, 80) * tensor(1, 80) + tensor(1, 80)),
    )
    # Isolate arithmetic costs from the placement of the model's inputs
    # across banks. All four outputs are observable DRAM writes.
    run = mosaic.compile(
        *outputs,
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        performance_model={"dram_bytes_per_cycle": 4096, "noc_bytes_per_cycle": 4096},
    )
    p = run.plan["performance"]
    assert p["estimated_cycles"] < p["baseline_cycles"]
    assert all(op["channel_chain"] for op in p["operations"])
    assert sorted((op["fused_ops"], op.get("sfpu", False)) for op in p["operations"]) == [
        (2, True),
        (2, True),
        (3, False),
        (5, True),
    ]
    # Both two-operation kernels use wide strips. The scale-and-bias
    # kernel must therefore process several complete rows at once.
    for op in p["operations"]:
        if op["fused_ops"] == 2:
            assert op["bias_columns"] > 64 and op["bias_columns"] % 64 == 0
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "channels.json"
        actual = run(profile_path=path)
        counters = json.loads(path.read_text())["totals"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert counters[key] == list(p[key])
        baseline = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole")
        for result, expected in zip(actual, baseline(), strict=True):
            np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


def test_interleaved_sfpu_activations(tmp_path):
    rng = np.random.default_rng(121)
    width = 384
    # Preserve both signs of zero, subnormals, infinities and NaNs in
    # the first half of each strip. Exercise nontrivial gain and bias
    # in the second half, including the exponential underflow boundary.
    bits = np.array(
        [
            0,
            1,
            0x007FFFFF,
            0x00800000,
            0x00800001,
            0x3F800000,
            0x40000000,
            0x7F7FFFFF,
            0x7F800000,
            0x7F800001,
            0x7FC00000,
            0x7FC12345,
        ],
        dtype=np.uint32,
    )
    values = rng.standard_normal((240, width), dtype=np.float32)
    values[0] = np.resize(np.concatenate((bits, bits | 0x80000000)).view(np.float32), width)
    values[1:60] = np.linspace(-16, 16, 59 * width, dtype=np.float32).reshape(-1, width)
    limits = np.array([0.5, 14, 13.216, 87.33654, 87.33659, 89, 1000], dtype=np.float32)
    values[60:64] = np.resize(np.concatenate((limits, -limits)), (4, width))
    values[64:80] = rng.integers(0, 1 << 32, (16, width), dtype=np.uint32).view(np.float32)
    values[80:90] = rng.uniform(-101, 101, (10, width))
    gain = np.ones(width, dtype=np.float32)
    bias = np.full(width, -0.0, dtype=np.float32)
    gain[width // 2 :] = rng.standard_normal(width // 2, dtype=np.float32)
    bias[width // 2 :] = rng.standard_normal(width // 2, dtype=np.float32)
    x, g, b = map(cnp.asarray, (values, gain, bias))
    outputs = cnp.nn.gelu(x + b), cnp.nn.silu(x * g + b)
    run = mosaic.compile(
        *outputs,
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        performance_model={"dram_bytes_per_cycle": 4096, "noc_bytes_per_cycle": 4096},
    )
    # Two strips on the busiest worker, each with six 64-element groups.
    operations = run.plan["performance"]["operations"]
    assert len(operations) == 2
    assert {op["sfpu_activation"]: op["scalar_ops"] for op in operations} == {
        "gelu": 2 * (84 + 6 * (136 + 3)),
        "silu": 2 * (100 + 6 * (105 + 3)),
    }
    source = next(tmp_path.glob("blackhole_*.S")).read_text()
    assert "SFPMAD 1 - tail" in source and "SFPMAD exp * reciprocal" in source
    if os.getenv("TT_METAL_SIMULATOR"):
        scalar = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole")
        for actual, expected in zip(run(), scalar(), strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_galaxy_group_norm_channels(tmp_path):
    # 136 pixels per rank. Vary the means between ranks so a shard-local
    # reduction or a channel kernel that ignores the row offset is visible.
    rng = np.random.default_rng(141)
    image = rng.standard_normal((1, 64, 68, 128), dtype=np.float32)
    image += (np.arange(64, dtype=np.float32) // 2)[None, :, None, None] / 16
    gain, bias = (cnp.asarray(rng.standard_normal(128, dtype=np.float32)) for _ in range(2))
    normalized = group_norm(cnp.asarray(image), gain, bias, channel_axis=-1, num_groups=32, epsilon=1e-6)
    output = cnp.nn.silu(normalized)
    run = mosaic.compile(output, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    p = run.plan["performance"]
    norm, channels = p["operations"]
    assert norm["method"] == "group_norm" and norm["chips"] == channels["chips"] == 32
    assert channels["channel_chain"] and channels["fused_ops"] == 3 and channels["sfpu"]
    assert channels["sfpu_activation"] == "silu"
    assert channels["payload_bytes"] == 0
    assert p["estimated_cycles"] < p["baseline_cycles"]
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        path = tmp_path / "galaxy-channels.json"
        actual = run(profile_path=path)
        np.testing.assert_allclose(actual, cnp.evaluate(output), rtol=3e-3, atol=5e-3)
        report = json.loads(path.read_text())
        assert report["host_relays"] == []
        (phase,) = report["phases"]
        assert [chip["dram_write_bytes"] for chip in phase["chips"]] == [image.nbytes // 32] * 32
        totals = phase["totals"]
        # Only GroupNorm's mean and variance traverse the 31 links in both directions.
        assert totals["ethernet_payload_bytes"] == p["payload_bytes"] == 2 * 2 * 31 * 32 * 4
        assert totals["ethernet_tx_bytes"] == p["wire_bytes"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])


def test_channel_chain_guards(tmp_path):
    rng = np.random.default_rng(91)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    x, gain, bias = tensor(120, 256), tensor(256), tensor(256)
    product, shifted = x * gain, x + bias
    outputs = (
        product,
        product + bias,
        shifted,
        cnp.nn.silu(shifted),
        cnp.nn.relu(x + tensor(120, 256)),  # Full residual.
        cnp.nn.relu(x + tensor(120, 1)),  # Broadcast on the wrong axis.
        cnp.nn.relu(bias + x),
        cnp.nn.gelu(tensor(120, 255) + tensor(255)),  # Partial cache line.
    )
    run = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    assert not any(op.get("channel_chain") for op in run.plan["performance"]["operations"])
