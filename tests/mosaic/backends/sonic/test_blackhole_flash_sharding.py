"""Exercise Galaxy query bands, including the global causal and mask coordinates."""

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


def _compile(path, result):
    # Make balancing MMA work decisive even for the small test heads.
    return mosaic.compile(
        result,
        output_path=path,
        backend="sonic",
        target="galaxy",
        autotune=True,
        performance_model={"mma_cycles": 65536},
    )


def test_sharded_causal_flash(tmp_path):
    # 132 strips, including a one-row tail. K and V are each produced on
    # one rank and broadcast, while Q is uploaded directly in query bands.
    rng = np.random.default_rng(93)
    q, k, v = (rng.standard_normal(shape, dtype=np.float32) for shape in ((1049, 7), (17, 7), (17, 9)))
    mask = rng.standard_normal((1049, 17), dtype=np.float32)
    result = cnp.nn.scaled_dot_product_attention(
        cnp.asarray(q),
        cnp.nn.relu(cnp.asarray(k)),
        cnp.nn.relu(cnp.asarray(v)),
        attn_mask=cnp.asarray(mask),
        is_causal=True,
        scale=0.25,
    )
    run = _compile(tmp_path, result)
    p = run.plan["performance"]
    assert p["selected"] == "shard_flash"
    (flash,) = (op for op in p["operations"] if op["method"] == "flash_attention")
    assert flash["chips"] == 32 and flash["workers"] == 5
    assert flash["mma"] == (2 * 132 - 2) * 2
    assert flash["max_mma_per_core"] == 4
    assert p["payload_bytes"] == 31 * (480 + 624)
    if not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        return
    path = tmp_path / "flash.json"
    actual = run(profile_path=path)
    scores = (q @ np.maximum(k, 0).T) * 0.25 + mask
    scores[np.triu_indices(1049, 1, 17)] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (probs / probs.sum(axis=-1, keepdims=True)) @ np.maximum(v, 0)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.003
    (phase,) = json.loads(path.read_text())["phases"]
    assert phase["totals"]["mma"] == flash["mma"]
    assert phase["totals"]["ethernet_payload_bytes"] == flash["payload_bytes"]
    assert max(c["mma"] for c in phase["cores"]) == flash["max_mma_per_core"]
    assert sum(c["mma"] > 0 for c in phase["cores"]) == 132


def test_singleton_head_between_sharded_projections(tmp_path):
    # Match the VAE's reshape and transpose order. Q and the result stay
    # in compact bands across both projections. K is uploaded directly
    # after folding its transpose, leaving only V to broadcast.
    rng = np.random.default_rng(94)
    x, k, v = (rng.standard_normal((1, rows, 8), dtype=np.float32) for rows in (1280, 17, 17))
    eye = cnp.asarray(np.eye(8, dtype=np.float32))
    q = cnp.transpose(cnp.reshape(cnp.asarray(x) @ eye, (1, 1280, 1, 8)), (0, 2, 1, 3))
    kt = cnp.transpose(cnp.reshape(cnp.asarray(k), (1, 17, 1, 8)), (0, 2, 3, 1))
    values = cnp.transpose(cnp.reshape(cnp.asarray(v), (1, 17, 1, 8)), (0, 2, 1, 3))
    y = cnp.nn.softmax((q @ kt) / 4.0, axis=-1) @ values
    out = cnp.reshape(cnp.transpose(y, (0, 2, 1, 3)), (1, 1280, 8)) @ eye
    run = _compile(tmp_path, out)
    p = run.plan["performance"]
    assert p["selected"] == "shard_flash"
    assert p["payload_bytes"] == 31 * v.nbytes
    distributed = [op["method"] for op in p["operations"] if op["chips"] == 32]
    assert distributed == ["projection", "kernel", "flash_attention", "kernel", "projection"]
    if not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        return
    path = tmp_path / "projections.json"
    actual = run(profile_path=path)
    scores = (x @ k.swapaxes(-1, -2)) / 4.0
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (probs / probs.sum(axis=-1, keepdims=True)) @ v
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.004
    totals = json.loads(path.read_text())["totals"]
    assert totals["mma"] == p["mma"]
    assert totals["ethernet_payload_bytes"] == p["payload_bytes"]


def test_query_shared_with_values_is_replicated_once(tmp_path):
    x = cnp.asarray(np.ones((1041, 8), dtype=np.float32))
    k = cnp.asarray(np.zeros((1041, 8), dtype=np.float32))
    run = _compile(tmp_path, cnp.nn.scaled_dot_product_attention(x, k, x))
    p = run.plan["performance"]
    assert p["selected"] == "shard_flash"
    assert p["payload_bytes"] == 0
    # Every rank needs every value, even though it owns only part of Q.
    assert p["dram_read_bytes"] == 32 * (2 * 1041 * 8 + 1) * 4


def test_sharded_key_and_value_all_gather(tmp_path):
    # 33 strips and four column tiles suffice for the wider projections.
    # Each K/V band must cross every link once, including the short tails.
    rng = np.random.default_rng(95)
    q = rng.integers(-1, 2, size=(1, 1, 1041, 49)).astype(np.float32)
    k, v = rng.integers(-1, 2, size=(2, 1, 264, 49)).astype(np.float32)
    eye = cnp.asarray(np.eye(49, dtype=np.float32))
    kt = cnp.transpose(cnp.reshape(cnp.asarray(k) @ eye, (1, 264, 1, 49)), (0, 2, 3, 1))
    values = cnp.transpose(cnp.reshape(cnp.asarray(v) @ eye, (1, 264, 1, 49)), (0, 2, 1, 3))
    out = cnp.nn.softmax((cnp.asarray(q) @ kt) / 8.0, axis=-1) @ values
    run = _compile(tmp_path, out)
    p = run.plan["performance"]
    assert p["selected"] == "shard_flash"
    assert p["payload_bytes"] == 31 * (k.nbytes + v.nbytes)
    assert all(op["chips"] == 32 for op in p["operations"])
    assert [op["method"] for op in p["operations"]].count("kernel") == 1
    if not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        return
    path = tmp_path / "all_gather.json"
    actual = run(profile_path=path)
    scores = (q @ k.swapaxes(-1, -2)) / 8.0
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (probs / probs.sum(axis=-1, keepdims=True)) @ v
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.004
    totals = json.loads(path.read_text())["totals"]
    assert totals["mma"] == p["mma"]
    assert totals["ethernet_payload_bytes"] == p["payload_bytes"]
    assert totals["ethernet_tx_bytes"] == p["wire_bytes"]
    assert totals["ethernet_ack_commands"] == p["acknowledgments"]
