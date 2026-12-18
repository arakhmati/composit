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
    # 116 scheduled lanes fit nine complete teams of 12. The last team
    # handles one fewer row, and eight lanes participate only in barriers.
    rng = np.random.default_rng(17)
    x = rng.integers(-8, 9, size=(1, 77, 768)).astype(np.float32)
    a, b, c, d = (rng.integers(1, 9, size=768).astype(np.float32) for _ in range(4))
    y = ((cnp.asarray(x) + cnp.asarray(a)) - cnp.asarray(b)) * cnp.asarray(c) / cnp.asarray(d)

    def compile_and_check(tune):
        run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="blackhole", autotune=tune)
        p = run.plan["performance"]
        assert len(p["operations"]) == 4
        assert all(op["bias_tiles"] == tune for op in p["operations"])
        if tune:
            for op in p["operations"]:
                assert op["alternatives"] == 2
                assert op["workers"] == 108 and op["grid_workers"] == 116
                assert op["scalar_ops"] == 9 * 64
        assert p["dram_read_bytes"] == x.nbytes + 4 * a.nbytes * (9 if tune else 77)
        assert p["dram_write_bytes"] == x.nbytes
        if os.getenv("TT_METAL_SIMULATOR"):
            path = tmp_path / f"bias-{tune}.json"
            result = run(profile_path=path)
            np.testing.assert_allclose(result, ((x + a) - b) * c / d, rtol=2e-6)
            counters = json.loads(path.read_text())["totals"]
            for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
                assert counters[key] == list(p[key])
        return p

    base = compile_and_check(False)
    tuned = compile_and_check(True)
    assert tuned["estimated_cycles"] < tuned["baseline_cycles"] == base["estimated_cycles"]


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
