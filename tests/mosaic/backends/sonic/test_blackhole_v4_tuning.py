import json
import os
import shutil

import numpy as np
import pytest

import mosaic
from model_zoo import deepseek_v4

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
SIMULATOR = os.environ.get("COMPOSIT_BLACKHOLE_X4_SIMULATOR")


def _compile(path, target="quietbox", **options):
    return mosaic.compile(deepseek_v4.DecoderLayer(), backend="sonic", output_path=path, target=target, **options)


def test_v4_projection_tuning(tmp_path):
    base = _compile(tmp_path)
    block = _compile(tmp_path, autotune=True)
    original = base.plan["performance"]
    tuned = block.plan["performance"]
    assert base.required_bytes == block.required_bytes
    assert not original["autotune"] and tuned["autotune"]
    assert tuned["scope"] == "v4_projections"
    assert "estimated_cycles" not in tuned  # No assumed cache length or expert routing.
    assert b"q_a.workers" not in block.firmware
    projections = tuned["projections"]
    for name, p in projections.items():
        old = original["projections"][name]
        k, strips, workers = p["k"], p["n"] // 16, p["workers"]
        assert 1 <= workers <= p["baseline_workers"] == old["workers"] == min(strips, block.plan["cores"])
        assert p["mma"] == strips * (k // 16)
        assert p["max_mma_per_core"] == ((strips + workers - 1) // workers) * (k // 16)
        assert p["dram_read_bytes"] == 4 * k * p["n"] == p["busiest_bank_bytes"] * block.plan["banks"]
        for mode, lanes in (("single", 1), ("batch", block.plan["batch_size"])):
            c = p[mode]
            assert c["estimated_cycles"] <= c["baseline_cycles"] == old[mode]["estimated_cycles"]
            assert (
                c["estimated_cycles"] == max(p["compute_cycles"], p["dram_cycles"], c["noc_cycles"]) + c["sync_cycles"]
            )
            input_bytes = 0 if p["resident"] else 4 * lanes * k
            exchange = (workers - 1) * (64 + 12 + input_bytes) + (strips - strips // workers) * 64 * lanes
            assert c["noc_bytes"] == p["dram_read_bytes"] + exchange
            assert p["busiest_bank_bytes"] <= c["busiest_noc_bytes"] <= c["noc_bytes"]
    for producer, user in (("q_a", "kv"), ("gate", "up")):
        assert projections[user]["resident"] and not projections[producer]["resident"]
        assert projections[user]["workers"] <= projections[producer]["workers"]
        batch = projections[producer]["batch"]
        assert batch["estimated_cycles"] < batch["baseline_cycles"]
    # Independently minimizing 'up' would require 48 workers. Accounting
    # for its producer's activation traffic makes a narrower pair cheaper.
    assert projections["gate"]["workers"] == projections["up"]["workers"] == 39


def test_galaxy_v4_compute_bound_plan(tmp_path):
    rate = 2**32 - 1
    block = _compile(tmp_path, target="galaxy", autotune=True, performance_model={"mma_cycles": rate})
    tuned = block.plan["performance"]
    assert tuned["rates"]["mma_cycles"] == rate
    p = tuned["projections"]["q_b"]
    assert p["baseline_workers"] == 130
    assert p["compute_cycles"] == rate * p["max_mma_per_core"] > 2**32
    assert p["single"]["estimated_cycles"] == p["compute_cycles"] + p["single"]["sync_cycles"]
    assert len(block.profile_firmware) < block.plan["done"]


@pytest.mark.skipif(not SIMULATOR, reason="requires Blackhole x4 TTSim")
def test_tuned_v4_per_core_projection_counts(tmp_path):
    block = _compile(tmp_path, autotune=True)
    x, weights, ids = deepseek_v4.sample(seed=11)
    path = tmp_path / "decoder.json"
    actual = block(x, weights, ids, library=SIMULATOR, profile_path=path)
    expected = deepseek_v4.reference(x, weights, ids)
    assert np.linalg.norm(actual - expected) < 0.01 * np.linalg.norm(expected)

    # This cache-free token needs only projection MMAs. Reconstruct the
    # expected ownership of complete output strips from the compiled plan.
    projections = block.plan["performance"]["projections"]
    attention, experts, _ = json.loads(path.read_text())["phases"]
    for chip in range(block.plan["chips"]):
        shard = ["q_b", "o_b"] + ["o_a"] * block.plan["groups_per_chip"]
        if chip == 0:
            shard += ["q_a", "kv", "router", "mhc", "mhc"]
        count = (chip == 0) + sum(i // block.plan["per_chip"] == chip for i in ids)
        for phase, roles in ((attention, shard), (experts, ["gate", "up", "down"] * count)):
            mma = np.zeros(block.plan["cores"], dtype=np.int64)
            for role in roles:
                p = projections[role]
                workers = p["workers"]
                boundaries = np.arange(workers + 1) * (p["n"] // 16) // workers
                mma[:workers] += np.diff(boundaries) * (p["k"] // 16)
            cores = [core for core in phase["cores"] if core["chip"] == chip]
            assert len(cores) == len(mma)
            for core in cores:
                assert core["mma"] == mma[core["core"]]
                assert core["dram_read_bytes"] == core["mma"] * 16 * 16 * 4
