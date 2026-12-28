"""Check the whole graph, including fusion decisions, DRAM traffic and tails."""

import json
import os
import shutil

import numpy as np
import pytest
import torch

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V cross-compiler and Blackhole simulator",
)


def _compile(path, *outputs, **kwargs):
    return mosaic.compile(*outputs, backend="sonic", target="blackhole", output_path=path, **kwargs)


@pytest.mark.parametrize("causal", [True, False])
def test_flash_reuses_tiles_and_never_writes_scores(tmp_path, causal):
    rng = np.random.default_rng(34)
    q, k, v = (
        rng.standard_normal(shape, dtype=np.float32) for shape in ((2, 3, 19, 21), (2, 1, 37, 21), (2, 1, 37, 29))
    )
    bias = rng.standard_normal((2, 1, 1, 37), dtype=np.float32)
    if not causal:
        # Online softmax must handle a masked prefix and a later new maximum.
        bias[0, ..., :16] = -np.inf
        bias[1, ..., 30:] += 1000
    result = cnp.nn.scaled_dot_product_attention(
        *map(cnp.asarray, (q, k, v)), attn_mask=cnp.asarray(bias), is_causal=causal, scale=0.25
    )
    run = _compile(tmp_path, result)
    assert run.plan["methods"].count("flash_attention") == 1
    assert "projection" not in run.plan["methods"]
    assert "online_softmax" not in run.plan["methods"]
    profile = tmp_path / "flash.json"
    y = run(profile_path=profile)
    scores = torch.from_numpy(q) @ torch.from_numpy(k).transpose(-2, -1) * 0.25 + torch.from_numpy(bias)
    if causal:
        scores.masked_fill_(torch.ones(19, 37, dtype=torch.bool).triu(diagonal=1), -torch.inf)
    expected = (scores.softmax(-1) @ torch.from_numpy(v)).numpy()
    assert np.linalg.norm(y - expected) / np.linalg.norm(expected) < 0.003
    counters = json.loads(profile.read_text())["totals"]
    assert counters["dram_write_bytes"] == expected.nbytes
    assert counters["dram_read_bytes"] == q.nbytes + k.nbytes + v.nbytes + bias.nbytes + 4
    # 6 heads, QK and PV with 2 depth tiles each. The causal variant visits
    # just 1+1+2 visible blocks instead of all 3x3 query/key block pairs.
    assert counters["mma"] == 6 * (4 if causal else 9) * 4
    assert counters["host_relay_bytes"] == 0
    if causal:
        plain = _compile(tmp_path, result, fuse_kernels=False)
        assert plain.plan["methods"].count("projection") == 2
        assert "flash_attention" not in plain.plan["methods"]
        np.testing.assert_allclose(plain(), expected, atol=0.009, rtol=0.009)


def test_flash_result_used_as_scores(tmp_path):
    rng = np.random.default_rng(44)
    q, k, v, w = rng.standard_normal((4, 8, 8), dtype=np.float32)
    inner = cnp.nn.softmax(cnp.asarray(q) @ cnp.asarray(k), axis=-1) @ cnp.asarray(v)
    run = _compile(tmp_path, cnp.nn.softmax(inner, axis=-1) @ cnp.asarray(w))
    assert run.plan["methods"].count("flash_attention") == 1
    assert run.plan["methods"].count("projection") == 1
    values = torch.from_numpy(q @ k).softmax(-1) @ torch.from_numpy(v)
    expected = values.softmax(-1).numpy() @ w
    np.testing.assert_allclose(run(), expected, atol=0.003, rtol=0.003)


def test_shared_scores_stay_visible_and_memory_is_bounded(tmp_path):
    rng = np.random.default_rng(8)
    a, b, v = [rng.integers(-2, 3, shape).astype(np.float32) for shape in [(11, 19), (19, 25), (25, 5)]]
    scores = cnp.asarray(a) @ cnp.asarray(b)
    probabilities = cnp.nn.softmax(scores, axis=-1)
    output = probabilities @ cnp.asarray(v)
    run = _compile(tmp_path, output, scores, probabilities)
    assert "flash_attention" not in run.plan["methods"]
    assert "online_softmax" in run.plan["methods"]
    y, qk, p = run()
    np.testing.assert_array_equal(qk, a @ b)
    expected = torch.from_numpy(a @ b).softmax(-1).numpy()
    np.testing.assert_allclose(p, expected, atol=2e-6)
    np.testing.assert_allclose(y, expected @ v, atol=0.003)
    with pytest.raises(MemoryError):
        _compile(tmp_path, output, memory_limit_bytes=1024)
