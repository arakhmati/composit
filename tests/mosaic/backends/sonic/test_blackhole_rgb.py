"""Check shared horizontal reads in a 7x7 RGB convolution with stride two."""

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


def test_rgb_patch_rows(tmp_path):
    rng = np.random.default_rng(432)
    outputs, expected = [], []
    reads = 0
    for height, width in ((17, 31), (18, 32), (17, 33)):
        # Output widths 16, 16 and 17. Only the first two permit reading
        # the union of eight RGB patches. The last crosses row and batch
        # boundaries and must use the general gather with a partial tail.
        image = rng.integers(-2, 3, (2, height, width, 3)).astype(np.float32)
        filters = rng.integers(-2, 3, (64, 7, 7, 3)).astype(np.float32)
        reads += image.nbytes + filters.nbytes
        outputs.append(
            cnp.nn.convolution(
                cnp.asarray(image), cnp.asarray(filters), channels_last=True, strides=(2, 2), padding=(3, 3)
            )
        )
        padded = np.pad(image, ((0, 0), (3, 3), (3, 3), (0, 0)))
        expected.append(
            sum(
                padded[:, i : i + height : 2, j : j + width : 2] @ filters[:, i, j].T
                for i in range(7)
                for j in range(7)
            )
        )
    run = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    p = run.plan["performance"]
    assert all(op["row_input"] and op["packed_rhs"] for op in p["operations"])
    # Each RGB input and packed filter is loaded into shared L1 once.
    assert run.plan["cached_input_bytes"]
    assert p["dram_read_bytes"] == reads
    assert p["dram_write_bytes"] == sum(y.nbytes for y in expected)
    # K=147 splits the final kernel row into two words and nineteen,
    # preserving exactly the 128 + 19 reduction order across two slices.
    assert p["mma"] == (36 + 36 + 39) * 4 * 10
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        for y, ref in zip(run(profile_path=profile), expected, strict=True):
            np.testing.assert_array_equal(y, ref)
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == p[key]
