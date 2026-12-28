"""Exercise horizontal patch reuse in tuned NHWC convolutions."""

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


def _compile(path, image, filters, limit):
    output = cnp.nn.convolution(cnp.asarray(image), cnp.asarray(filters), padding=(1, 1), channels_last=True)
    return mosaic.compile(
        output, output_path=path, backend="sonic", target="blackhole", autotune=True, memory_limit_bytes=limit
    )


@pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires stock Blackhole TTSim")
@pytest.mark.parametrize(
    "width,channels,batch", [(8, 128, 1), (16, 256, 1), (16, 512, 1), (9, 128, 1), (14, 256, 2), (7, 128, 1)]
)
def test_horizontal_patch_reads(tmp_path, width, channels, batch):
    rng = np.random.default_rng(30)
    image = rng.integers(-2, 3, size=(batch, 3, width, channels)).astype(np.float32)
    filters = rng.integers(-2, 3, size=(16, 3, 3, channels)).astype(np.float32)
    run = _compile(tmp_path, image, filters, 524288)
    (op,) = run.plan["performance"]["operations"]
    assert op["packed_rhs"] and not run.plan["cached_input_bytes"]
    profile = tmp_path / "profile.json"
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1), (0, 0)))
    expected = sum(padded[:, i : i + 3, j : j + width] @ filters[:, i, j].T for i in range(3) for j in range(3))
    np.testing.assert_array_equal(run(profile_path=profile), expected)

    # Count the union of the three horizontal taps on each strip. A
    # strip can straddle a row, an image boundary or the final tail.
    pixels = 0
    for start in range(0, batch * 3 * width, 8):
        for dy in (-1, 0, 1):
            sources = []
            for pos in range(start, min(start + 8, batch * 3 * width)):
                row, x = divmod(pos, width)
                if 0 <= row % 3 + dy < 3:
                    sources.extend((row + dy, ix) for ix in (x - 1, x, x + 1) if 0 <= ix < width)
            pixels += len(set(sources)) if width >= 8 else len(sources)
    reads = pixels * channels * 4 + op["workers"] * filters.nbytes
    if width >= 8:
        assert op["row_input"] and op["packer_zero_tiles"] > 0
        strips = (batch * 3 * width + 7) // 8
        busiest = (strips + op["workers"] - 1) // op["workers"]
        assert op["patch_cache_bytes"] == min(busiest, op["block"][0] // 8) * 10 * channels * 4
        assert "bh_zero_tiles:" in next(tmp_path.glob("blackhole_*.S")).read_text()
    else:
        assert not op["patch_cache_bytes"] and "packer_zero_tiles" not in op
    assert op["patch_cache_bytes"] <= 96 * 1024
    totals = json.loads(profile.read_text())["totals"]
    assert totals["dram_read_bytes"] == op["dram_read_bytes"] == reads
    assert totals["mma"] == op["mma"] == ((batch * 3 * width + 7) // 8) * (9 * channels // 16)


@pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires stock Blackhole TTSim")
def test_patch_worker_cuts(tmp_path):
    # Full ResNet bottleneck. Disable shared SRAM caching to expose every
    # repeated panel read to the simulator's DRAM counters. Worker cuts
    # duplicate different bands, so an average halo count would be wrong.
    rng = np.random.default_rng(351)
    image = rng.integers(-2, 3, (1, 14, 14, 256)).astype(np.float32)
    filters = rng.integers(-2, 3, (256, 3, 3, 256)).astype(np.float32)
    run = _compile(tmp_path, image, filters, 524288)
    (op,) = run.plan["performance"]["operations"]
    assert not run.plan["cached_input_bytes"]
    assert op["row_input"] and op["patch_cache_bytes"] and op["packer_zero_tiles"]
    path = tmp_path / "cuts.json"
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1), (0, 0)))
    expected = sum(padded[:, i : i + 14, j : j + 14] @ filters[:, i, j].T for i in range(3) for j in range(3))
    np.testing.assert_array_equal(run(profile_path=path), expected)
    totals = json.loads(path.read_text())["totals"]
    assert totals["mma"] == op["mma"] == 25 * 16 * 144
    for key in ("dram_read_bytes", "dram_write_bytes"):
        assert totals[key] == op[key]


def test_patch_scratch_exceeds_l1_limit(tmp_path):
    image = np.ones((1, 3, 8, 128), dtype=np.float32)
    filters = np.ones((16, 3, 3, 128), dtype=np.float32)
    run = _compile(tmp_path, image, filters, 100 * 1024)
    perf = run.plan["performance"]
    assert run.required_bytes <= 100 * 1024
    assert any(c.get("rejected") == "l1_bytes" for c in perf["candidates"])
    assert perf["operations"][0]["patch_cache_bytes"] == 0
