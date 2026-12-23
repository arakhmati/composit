"""Compare overlapping max-pool strips with the scalar tap order."""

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


def test_pool_strip_edges_and_fp32_bits(tmp_path):
    rng = np.random.default_rng(389)
    outputs, expected = [], []
    reads = 0
    # Even and odd right/bottom edges, plus a partial strip on the
    # scalar path. The transpose puts each pool input in shared SRAM.
    for h, w in ((17, 15), (18, 16), (17, 17)):
        data = rng.standard_normal((2, h, w, 64), dtype=np.float32)
        # First zero wins a tie. The last NaN wins even with mixed
        # signs and payloads. Include both infinities and subnormals.
        bits = data.view(np.uint32)
        zeros = np.array([0, 0x80000000, 0x80000001], dtype=np.uint32)
        edges = np.array([1, 0x80000001, 0xFF800000, 0x7F800000, 0x7F800003, 0xFFC01234], dtype=np.uint32)
        bits[..., :16] = rng.choice(zeros, bits[..., :16].shape)
        bits[..., 16:32] = rng.choice(edges, bits[..., 16:32].shape)
        reads += data.nbytes
        pixels = cnp.transpose(cnp.asarray(data.transpose(0, 3, 1, 2).copy()), (0, 2, 3, 1))
        outputs.append(cnp.nn.max_pool(pixels, channels_last=True, kernel_size=(3, 3), strides=(2, 2), padding=(1, 1)))
        padded = np.pad(data, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=-np.inf)
        result = np.full((2, (h + 1) // 2, (w + 1) // 2, 64), -np.inf, dtype=np.float32)
        for y in range(3):
            for x in range(3):
                tap = padded[:, y : h + y : 2, x : w + x : 2]
                result = np.where((tap > result) | np.isnan(tap), tap, result)
        expected.append(result)
    run = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    assembly = run.assembly_path.read_text()
    assert ".equ SONIC_POOL, 1" in assembly
    plan = run.plan["performance"]
    assert [op["pool_strip_pixels"] for op in plan["operations"] if "pool_strip_pixels" in op] == [4, 4]
    assert plan["dram_read_bytes"] == reads
    assert plan["dram_write_bytes"] == sum(output.nbytes for output in expected)
    assert plan["mma"] == 0
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "totals.json"
        for actual, ref in zip(run(profile_path=path), expected, strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), ref.view(np.uint32))
        totals = json.loads(path.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == plan[key]
