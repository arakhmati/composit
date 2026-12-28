"""Check the compact single-core GEMM search and its padded transfer counts."""

import json
import os

import numpy as np
import pytest

import composit as cnp
import mosaic


def _compile(path, a, b, **options):
    return mosaic.compile(
        cnp.asarray(a) @ cnp.asarray(b), output_path=path, backend="sonic", target="blackhole", **options
    )


def test_gemm_tuning_uses_burst_cost_and_l1_limit(tmp_path):
    # One output tile reads each input exactly once, regardless of traversal.
    # The old byte-count policy streams to save SRAM. Prefetch avoids 30 waits.
    a = np.ones((8, 256), dtype=np.float32)
    b = np.ones((256, 16), dtype=np.float32)
    base = _compile(tmp_path, a, b).plan["performance"]
    run = _compile(tmp_path, a, b, autotune=True)
    tuned = run.plan["performance"]
    assert base["scope"] == tuned["scope"] == "gemm"
    assert not base["autotune"] and tuned["autotune"]
    assert base["dram_reads"] == 32 and tuned["dram_reads"] == 2
    assert tuned["dram_read_bytes"] == base["dram_read_bytes"] == a.nbytes + b.nbytes
    assert tuned["estimated_cycles"] < tuned["baseline_cycles"] == base["estimated_cycles"]
    roof = tuned["roofline"]
    assert roof["tile_flops"] == 2 * 8 * 256 * 16
    assert roof["system_cycles"] == 66
    assert roof["system_noc_fed_cycles"] == 98
    assert roof["placed_cycles"] == 16 * 16
    assert roof["with_noc_cycles"] + tuned["sync_cycles"] + tuned["firmware_cycles"] == tuned["estimated_cycles"]
    assert 0 < tuned["firmware_cycles"] < base["firmware_cycles"]
    assert tuned["operations"][0]["firmware_cycles"] == tuned["firmware_cycles"]
    selected = next(c for c in tuned["candidates"] if c["name"] == tuned["selected"])
    assert selected["firmware_cycles"] == tuned["firmware_cycles"]
    assert tuned["estimated_cycles"] == min(c["estimated_cycles"] for c in tuned["candidates"])
    assert run.plan["PANEL_BYTES"] and run.plan["INNER_BYTES"]
    assert "estimated_cycles" not in run.assembly

    free = _compile(tmp_path, a, b, autotune=True, performance_model={"sync_cycles": 0})
    assert free.plan["performance"]["selected"] == base["selected"] == "stream"
    assert free.plan["performance"]["sync_cycles"] == 0
    small = _compile(tmp_path, a, b, autotune=True, memory_limit_bytes=5632)
    assert small.required_bytes == 5632
    assert [c["name"] for c in small.plan["performance"]["candidates"]] == ["stream"]
    with pytest.raises(MemoryError):
        _compile(tmp_path, a, b, autotune=True, memory_limit_bytes=5631)


def test_gemm_traversal_breaks_equal_traffic_tie(tmp_path):
    # All panels are multiples of 16 KiB. Keeping B in L1 reduces the
    # number of outer iterations from 16 to 2 with identical burst counts.
    a = np.ones((16, 512), dtype=np.float32)
    b = np.ones((512, 256), dtype=np.float32)
    legacy = _compile(tmp_path, a, b, autotune=True, performance_model={"firmware_percent": 0}).plan["performance"]
    tuned = _compile(tmp_path, a, b, autotune=True).plan["performance"]
    assert legacy["selected"] == "panel_b_cache_a"
    assert tuned["selected"] == "panel_a_cache_b"
    assert legacy["dram_reads"] == tuned["dram_reads"] == 34
    assert legacy["roofline"] == tuned["roofline"]
    assert tuned["estimated_cycles"] < tuned["baseline_cycles"]
    for old, new in zip(legacy["candidates"], tuned["candidates"], strict=True):
        assert old["name"] == new["name"]
        assert old["firmware_cycles"] == 0
        assert new["estimated_cycles"] == old["estimated_cycles"] + new["firmware_cycles"]


def test_gemm_serialized_rates_and_saturation(tmp_path):
    a = np.ones((8, 16), dtype=np.float32)
    b = np.ones((16, 16), dtype=np.float32)

    def estimate(**rates):
        return _compile(tmp_path, a, b, performance_model=rates).plan["performance"]

    # Blocking commands pay for all three banks even when the busiest
    # resource changes from the NoC to a DRAM bank.
    noc = estimate(noc_bytes_per_cycle=1)
    dram = estimate(dram_bytes_per_cycle=1)
    assert dram["dram_cycles"] < noc["noc_cycles"]
    assert dram["estimated_cycles"] == noc["estimated_cycles"]
    assert estimate(mma_cycles=256, dram_bytes_per_cycle=1)["estimated_cycles"] == dram["estimated_cycles"] + 256 - 16
    saturated = estimate(scalar_cycles=2**32 - 1, firmware_percent=2**32 - 1)
    assert saturated["estimated_cycles"] == saturated["firmware_cycles"] == 2**64 - 1


@pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires Blackhole TTSim")
@pytest.mark.parametrize("shape,reads", [((8, 256, 16), 2), ((7, 529, 13), 5)])
def test_tuned_gemm_matches_firmware_counters(tmp_path, shape, reads):
    # The second shape has tails on all axes. The padded K panels require
    # two and three NoC requests respectively, including partial bursts.
    m, k, n = shape
    rng = np.random.default_rng(11)
    a = rng.integers(-4, 5, size=(m, k)).astype(np.float32)
    b = rng.integers(-4, 5, size=(k, n)).astype(np.float32)
    run = _compile(tmp_path, a, b, autotune=True)
    path = tmp_path / "profile.json"
    np.testing.assert_array_equal(run(profile_path=path), a @ b)
    measured = json.loads(path.read_text())["totals"]
    modeled = run.plan["performance"]
    assert modeled["dram_reads"] == reads
    assert modeled["sync_events"] == reads + 1
    for field in (
        "mma",
        "dram_reads",
        "dram_writes",
        "dram_read_bytes",
        "dram_write_bytes",
        "dram_read_bytes_per_bank",
        "dram_write_bytes_per_bank",
    ):
        assert modeled[field] == measured[field]
