"""Check Blackhole graph operators and striped DRAM against NumPy and SciPy."""

import json
import os
import shutil

import numpy as np
import pytest
from scipy.special import erf, softmax

import composit as cnp
import mosaic
from mosaic.backends.sonic.blackhole_worker import _stripes

simulator = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires stock Blackhole TTSim and the RISC-V C++26 cross-compiler",
)


def test_dram_stripes_wrap_after_eight_banks():
    stripe = 65536
    assert list(_stripes(8 * stripe - 28, stripe + 40)) == [
        ((7 << 32) + 2 * stripe - 28, 28),
        (2 * stripe, stripe),
        ((1 << 32) + 2 * stripe, 12),
    ]


@simulator
def test_broadcast_unary_and_frozen_inputs(tmp_path):
    a = np.linspace(-4, 4, 10, dtype=np.float32).reshape(2, 1, 5)
    b = np.array([[-2], [0.5], [3]], dtype=np.float32)
    x, y = cnp.asarray(a), cnp.asarray(b)
    z = (x + y) * (x - y) / y
    outputs = [z, cnp.sqrt(cnp.abs(z)), cnp.nn.relu(z), cnp.nn.silu(z), cnp.nn.gelu(z)]
    run = mosaic.compile(*outputs, backend="sonic", target="blackhole", output_path=tmp_path, constants=[y])
    saved = b.copy()
    b.fill(0)
    buffers = [np.empty(t.shape, dtype=np.float32) for t in outputs]
    for _ in range(2):
        v = (a + saved) * (a - saved) / saved
        expected = [
            v,
            np.sqrt(np.abs(v)),
            np.maximum(v, 0),
            v / (1 + np.exp(-v)),
            v * (0.5 + 0.5 * erf(v / np.sqrt(2))),
        ]
        for actual, out, ref in zip(run(out=buffers), buffers, expected, strict=True):
            assert actual is out
            np.testing.assert_allclose(actual, ref, rtol=3e-6, atol=1e-6)
        a += 0.25


@simulator
def test_strided_reductions_transpose_and_view_outputs(tmp_path):
    data = np.random.default_rng(3).standard_normal((2, 3, 4, 5), dtype=np.float32)
    x = cnp.transpose(cnp.asarray(data), (0, 2, 1, 3))
    results = [
        cnp.reshape(x, (2, 12, 5)),
        cnp.sum(x, axis=(0, 2), keepdims=True),
        cnp.mean(x, axis=-1),
        cnp.max(x, axis=None),
        cnp.nn.softmax(x, axis=1),
    ]
    run = mosaic.compile(*results, backend="sonic", target="blackhole", output_path=tmp_path)
    assert "online_softmax" not in run.plan["methods"]  # Axis 1 requires the general reductions.
    v = data.transpose(0, 2, 1, 3)
    refs = [v.reshape(2, 12, 5), v.sum(axis=(0, 2), keepdims=True), v.mean(axis=-1), v.max(), softmax(v, axis=1)]
    for actual, expected in zip(run(), refs, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-6, strict=True)


@simulator
def test_online_softmax_across_stripes(tmp_path):
    # Each row has an unaligned tail. This tensor crosses all eight banks
    # and returns to bank zero. The first row has an entirely masked prefix.
    scores = np.random.default_rng(19).standard_normal((129, 1025), dtype=np.float32) - 1000
    scores[0, :1024] = -np.inf
    scores[1, -1] += 20
    scores[2, :] = -np.inf
    scores[3, 1] = np.inf
    scores[4, 512] = np.nan
    result = cnp.nn.softmax(cnp.asarray(scores), axis=-1)
    run = mosaic.compile(result, output_path=tmp_path, backend="sonic", target="blackhole")
    assert run.plan["methods"].count("online_softmax") == 1
    profile = tmp_path / "online.json"
    with np.errstate(invalid="ignore"):
        expected = softmax(scores, axis=-1)
    actual = run(profile_path=profile)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, strict=True)
    counters = json.loads(profile.read_text())["totals"]
    assert counters["mma"] == counters["host_relay_bytes"] == 0
    assert counters["dram_write_bytes"] == scores.nbytes
    assert min(counters["dram_write_bytes_per_bank"]) >= 65536
    assert min(counters["dram_read_bytes_per_bank"]) >= 65536
