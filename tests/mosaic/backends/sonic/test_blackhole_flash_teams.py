"""Exercise online FlashAttention with separate score and value workers."""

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


def _attention(rows=4096):
    rng = np.random.default_rng(8)
    q, k, v = (rng.standard_normal(shape, dtype=np.float32) for shape in ((rows, 17), (33, 17), (33, 176)))
    return cnp.nn.scaled_dot_product_attention(*map(cnp.asarray, (q, k, v)), scale=0.25)


def _compile(path, result, **rates):
    return mosaic.compile(
        result,
        output_path=path,
        backend="sonic",
        target="galaxy",
        autotune=True,
        performance_model={"mma_cycles": 256, **rates},
    )


def test_flash_teams_split_values(tmp_path):
    # Sixteen query strips per rank. The third key block contains one row
    # and reuses the first packet. Eleven V panels split unevenly.
    result = _attention()
    run = _compile(tmp_path, result)
    (op,) = run.plan["performance"]["operations"]
    assert op["method"] == "flash_attention" and op["chips"] == 32
    peers = op["value_workers"]
    assert peers == 6 and op["workers"] == 16 * (1 + peers)
    assert op["mma"] == 512 * 3 * (2 + 11)
    assert op["max_mma_per_core"] == 3 * 2
    assert op["payload_bytes"] == 0

    if not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        return
    profile = tmp_path / "profile.json"
    actual = run(profile_path=profile)
    (phase,) = json.loads(profile.read_text())["phases"]
    for field in ["mma", "dram_read_bytes", "dram_write_bytes"]:
        assert phase["totals"][field] == op[field]
    assert max(c["mma"] for c in phase["cores"]) == op["max_mma_per_core"]
    assert sum(c["mma"] > 0 for c in phase["cores"]) == 512 * (peers + 1)

    # Splitting V must preserve each query's denominator and accumulation order.
    baseline = mosaic.compile(result, output_path=tmp_path, backend="sonic", target="galaxy")
    np.testing.assert_array_equal(actual, baseline())


def test_flash_teams_require_complete_query_bands(tmp_path):
    run = _compile(tmp_path, _attention(rows=1281), mma_cycles=65536)
    (op,) = run.plan["performance"]["operations"]
    assert op["chips"] == 32 and op["value_workers"] == 0


@pytest.mark.parametrize("firmware,barrier", [(0, 1536), (100, 2560)])
def test_flash_teams_charge_block_barriers(tmp_path, firmware, barrier):
    # The 130-worker tree now has two levels instead of four. Double
    # the per-level cost to keep the same high total barrier cost and
    # favor independent eight-query strips within each of the 32 ranks.
    run = _compile(tmp_path, _attention(), sync_cycles=barrier, firmware_percent=firmware)
    (op,) = run.plan["performance"]["operations"]
    assert op["chips"] == 32 and op["alternatives"] > 1
    assert op["workers"] == 16 and op["value_workers"] == 0


def test_flash_teams_recompute_endpoint_load(tmp_path):
    # Full VAE attention. Each of the 16 producers reads K and sends a
    # packet per key block to seven consumers. The 16-worker traversal's
    # mean NoC load must not be carried into a 128-worker candidate.
    q, k, v = (cnp.asarray(np.zeros((4096, 512), dtype=np.float32)) for _ in range(3))
    result = cnp.nn.scaled_dot_product_attention(q, k, v, scale=0.25)
    run = _compile(tmp_path, result, mma_cycles=16)
    (op,) = run.plan["performance"]["operations"]
    assert op["chips"] == 32 and op["workers"] == 128 and op["value_workers"] == 7
    assert op["busiest_noc_bytes"] == (4096 + 8) * 512 * 4 + 256 * 7 * 576
