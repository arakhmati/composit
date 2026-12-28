"""Check compile-time channel-vector reuse against stock Blackhole counters."""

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


def test_tiled_channel_vectors(tmp_path):
    # Each team owns a whole row of tiles. An uneven final team gets
    # fewer rows, and unused lanes participate only in barriers.
    rng = np.random.default_rng(17)
    x = rng.integers(-8, 9, size=(1, 77, 768)).astype(np.float32)
    a, b, c, d = (rng.integers(1, 9, size=768).astype(np.float32) for _ in range(4))
    y = ((cnp.asarray(x) + cnp.asarray(a)) - cnp.asarray(b)) * cnp.asarray(c) / cnp.asarray(d)

    def compile_and_check(tune, firmware=100):
        run = mosaic.compile(
            y,
            output_path=tmp_path,
            backend="sonic",
            target="blackhole",
            autotune=tune,
            performance_model={"firmware_percent": firmware},
        )
        p = run.plan["performance"]
        assert len(p["operations"]) == 4
        # The bandwidth model favours narrow tiles. Charging the IO loop
        # makes wide SFPU strips and a contiguous scalar divide cheaper.
        calibrated = tune and firmware > 0
        assert [op["bias_tiles"] for op in p["operations"]] == [tune, tune, tune, tune and not calibrated]
        reads = x.nbytes
        for index, op in enumerate(p["operations"]):
            teams = 77
            if op["bias_tiles"]:
                tile = op["bias_columns"]
                assert tile in ((128, 192, 256, 384) if op.get("sfpu") else (16, 32, 64))
                columns = 768 // tile
                teams = 116 // columns
                if op["dram_write_bytes"]:
                    assert tile == 64 and op["alternatives"] == 2  # Final divide stays scalar.
                else:
                    assert index < 3 and op["alternatives"] == 8  # Four scalar and four SFPU options.
                assert op["workers"] == teams * columns and op["grid_workers"] == 116
                cost = 72 + 10 * (tile // 64) if op.get("sfpu") else tile
                assert op["scalar_ops"] == ((77 + teams - 1) // teams) * cost
            reads += a.nbytes * teams
        assert p["dram_read_bytes"] == reads
        assert p["dram_write_bytes"] == x.nbytes
        if os.getenv("TT_METAL_SIMULATOR"):
            path = tmp_path / f"bias-{tune}-{firmware}.json"
            result = run(profile_path=path)
            np.testing.assert_allclose(result, ((x + a) - b) * c / d, rtol=2e-6)
            counters = json.loads(path.read_text())["totals"]
            for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
                assert counters[key] == list(p[key])
        return p

    base = compile_and_check(False)
    tuned = compile_and_check(True)
    assert tuned["estimated_cycles"] < tuned["baseline_cycles"] == base["estimated_cycles"]
    assert all(op["sfpu"] and op["bias_columns"] >= 128 for op in tuned["operations"][:3])
    legacy = compile_and_check(True, firmware=0)
    assert legacy["estimated_cycles"] < legacy["baseline_cycles"]
    assert legacy["dram_read_bytes"] < x.nbytes + 4 * a.nbytes * 9  # Previous 64-column traversal.
    assert legacy["dram_read_bytes"] < tuned["dram_read_bytes"] < base["dram_read_bytes"]


def test_small_vectors_share_the_launch_grid(tmp_path):
    rng = np.random.default_rng(18)
    x = rng.standard_normal((77, 768), dtype=np.float32)
    v = rng.uniform(0, 2, 768).astype(np.float32)
    y = cnp.nn.relu(cnp.asarray(x)) + cnp.sqrt(cnp.asarray(v) + 1.0)
    run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    p = run.plan["performance"]
    vectors = [op for op in p["operations"] if op["alternatives"] == 2]
    assert [op["workers"] for op in vectors] == [32, 48]
    assert [op["scalar_ops"] for op in vectors] == [32, 16]
    assert p["dram_read_bytes"] == x.nbytes + v.nbytes + 32 * 64  # One scalar cache line per worker.
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "vectors.json"
        result = run(profile_path=path)
        np.testing.assert_allclose(result, np.maximum(x, 0) + np.sqrt(v + 1.0), rtol=2e-6)
        assert json.loads(path.read_text())["totals"]["dram_read_bytes"] == p["dram_read_bytes"]
        baseline = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="blackhole")
        baseline(profile_path=path)
        expected_reads = x.nbytes + v.nbytes + 64  # A single worker fetches the scalar.
        assert json.loads(path.read_text())["totals"]["dram_read_bytes"] == expected_reads
        assert baseline.plan["performance"]["dram_read_bytes"] == expected_reads


def test_bias_tiles_require_trailing_channel_broadcast(tmp_path):
    x = cnp.asarray(np.ones((2, 128, 256), dtype=np.float32))
    # The first operand has 256 elements but broadcasts along another axis.
    rows = cnp.asarray(np.ones((2, 128, 1), dtype=np.float32))
    channels = cnp.asarray(np.arange(256, dtype=np.float32))
    tail = cnp.asarray(np.ones((128, 257), dtype=np.float32)) + cnp.asarray(np.arange(257, dtype=np.float32))
    run = mosaic.compile(
        x - rows, channels - x, tail, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True
    )
    assert all(not op["bias_tiles"] for op in run.plan["performance"]["operations"])
