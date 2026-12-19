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
@pytest.mark.parametrize("width,channels", [(8, 128), (16, 256), (16, 512), (9, 128)])
def test_horizontal_patch_reads(tmp_path, width, channels):
    rng = np.random.default_rng(30)
    image = rng.integers(-2, 3, size=(1, 3, width, channels)).astype(np.float32)
    filters = rng.integers(-2, 3, size=(16, 3, 3, channels)).astype(np.float32)
    run = _compile(tmp_path, image, filters, 524288)
    (op,) = run.plan["performance"]["operations"]
    assert op["packed_rhs"] and not run.plan["cached_input_bytes"]
    profile = tmp_path / "profile.json"
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1), (0, 0)))
    expected = sum(padded[:, i : i + 3, j : j + width] @ filters[:, i, j].T for i in range(3) for j in range(3))
    np.testing.assert_array_equal(run(profile_path=profile), expected)

    # Seven valid kernel rows across the three output rows. Each complete
    # strip needs its eight centers, plus two halos per interior boundary.
    aligned = width % 8 == 0
    pixels = width + 2 * (width // 8 - 1) if aligned else 3 * width - 2
    reads = 7 * pixels * channels * 4 + op["workers"] * filters.nbytes
    # Strided unpack consumes the same ten-pixel window in place for
    # all three taps. A tile-packed gather only caches its eight centers.
    cached = (op["block"][0] // 8) * (10 if op["row_input"] else 8)
    assert op["patch_cache_bytes"] == (cached * channels * 4 if aligned else 0)
    if aligned:
        assert op["row_input"]
    assert op["patch_cache_bytes"] <= 96 * 1024
    totals = json.loads(profile.read_text())["totals"]
    assert totals["dram_read_bytes"] == op["dram_read_bytes"] == reads
    assert totals["mma"] == op["mma"]


def test_patch_scratch_exceeds_l1_limit(tmp_path):
    image = np.ones((1, 3, 8, 128), dtype=np.float32)
    filters = np.ones((16, 3, 3, 128), dtype=np.float32)
    run = _compile(tmp_path, image, filters, 128 * 1024)
    perf = run.plan["performance"]
    assert run.required_bytes <= 128 * 1024
    assert any(c.get("rejected") == "l1_bytes" for c in perf["candidates"])
    assert perf["operations"][0]["patch_cache_bytes"] == 0
