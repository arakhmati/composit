"""Check FP32 SFPU strips against the original BRISC path."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires stock Blackhole TTSim and a RISC-V C++26 compiler",
)


def _compile(tmp_path, *outputs, tune):
    return mosaic.compile(
        *outputs,
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        autotune=tune,
        performance_model={"scalar_cycles": 64},
    )


def test_dense_fp32_strip_groups(tmp_path):
    # 984 SFPU groups on 120 cores. Some workers handle a full strip
    # followed by a final group of 64. A square aliases its two operands.
    rng = np.random.default_rng(202)
    a, b = (rng.standard_normal((123, 512), dtype=np.float32) for _ in range(2))
    a[0, :4] = [0.0, -0.0, 0.0, -0.0]
    b[0, :4] = [0.0, 0.0, -0.0, -0.0]
    x, y = cnp.asarray(a), cnp.asarray(b)
    outputs = x + y, x - y, x * y, x * x
    run = _compile(tmp_path / "vector", *outputs, tune=True)
    baseline = _compile(tmp_path / "scalar", *outputs, tune=False)
    plan = run.plan["performance"]
    assert all(op["sfpu"] for op in plan["operations"])
    assert plan["estimated_cycles"] < plan["baseline_cycles"]
    assert ".equ SONIC_VECTOR, 1" in run.assembly_path.read_text()
    assert ".equ SONIC_VECTOR, 1" not in baseline.assembly_path.read_text()
    path = tmp_path / "counts.json"
    for got, expected in zip(run(profile_path=path), baseline(), strict=True):
        np.testing.assert_array_equal(got.view(np.uint32), expected.view(np.uint32))
    counts = json.loads(path.read_text())["totals"]
    assert counts["dram_read_bytes"] == plan["dram_read_bytes"] == 7 * a.nbytes
    assert counts["dram_write_bytes"] == plan["dram_write_bytes"] == 4 * a.nbytes
    assert counts["mma"] == 0


def test_sfpu_between_matrix_kernels(tmp_path):
    # Verify that unpacking directly to Dst and using SFPU address
    # modifiers do not leak into the next row-major matrix product.
    rng = np.random.default_rng(203)
    a, w, residual, v = (
        rng.integers(-2, 3, size=shape).astype(np.float32) for shape in ((64, 32), (32, 512), (64, 512), (512, 16))
    )
    dense = cnp.asarray(a) @ cnp.asarray(w) + cnp.asarray(residual)
    run = _compile(tmp_path, dense @ cnp.asarray(v), tune=True)
    first, add, last = run.plan["performance"]["operations"]
    assert first["row_input"] and add["sfpu"] and last["row_input"]
    np.testing.assert_array_equal(run(), (a @ w + residual) @ v)


def test_nonaligned_strip_uses_scalar_kernel(tmp_path):
    rng = np.random.default_rng(204)
    a, b = (rng.standard_normal((121, 513), dtype=np.float32) for _ in range(2))
    run = _compile(tmp_path, cnp.asarray(a) - cnp.asarray(b), tune=True)
    assert not run.plan["performance"]["operations"][0].get("sfpu")
    np.testing.assert_array_equal(run(), a - b)


def test_vector_input_traffic(tmp_path):
    # Strided IDs never share a cache line on one worker. Planar image
    # reads should also load each line only once across worker boundaries.
    indices = np.arange(32, dtype=np.int64).reshape(2, 16)
    table = np.arange(32 * 512, dtype=np.float32).reshape(32, 512)
    image = np.arange(3 * 32 * 48, dtype=np.float32).reshape(1, 3, 32, 48)
    tokens = cnp.nn.embedding(cnp.asarray(indices), cnp.asarray(table))
    pixels = cnp.transpose(cnp.asarray(image), (0, 2, 3, 1))
    run = _compile(tmp_path, tokens, pixels, tune=True)
    path = tmp_path / "input-counts.json"
    rows, nhwc = run(profile_path=path)
    np.testing.assert_array_equal(rows, table[indices])
    np.testing.assert_array_equal(nhwc, image.transpose(0, 2, 3, 1))
    counts = json.loads(path.read_text())["totals"]
    plan = run.plan["performance"]
    assert counts["dram_read_bytes"] == plan["dram_read_bytes"] == image.nbytes + table.nbytes + indices.size * 4
    assert counts["dram_write_bytes"] == plan["dram_write_bytes"] == image.nbytes + rows.nbytes


def test_image_transpose_tail_and_batch(tmp_path):
    # Neither width divides the SRAM tile. The reverse permutation
    # interleaves 49 spatial planes and crosses the 32-plane cutoff.
    nchw = np.arange(2 * 3 * 17 * 19, dtype=np.float32).reshape(2, 3, 17, 19)
    nhwc = np.arange(2 * 7 * 7 * 257, dtype=np.float32).reshape(2, 7, 7, 257)
    axes = (0, 2, 3, 1), (0, 3, 1, 2)
    images = nchw, nhwc
    outputs = [cnp.transpose(cnp.asarray(x), order) for x, order in zip(images, axes, strict=True)]
    run = _compile(tmp_path, *outputs, tune=True)
    path = tmp_path / "counts.json"
    for result, image, order in zip(run(profile_path=path), images, axes, strict=True):
        np.testing.assert_array_equal(result, image.transpose(order))
    counts = json.loads(path.read_text())["totals"]
    plan = run.plan["performance"]
    for field in ("dram_read_bytes", "dram_write_bytes"):
        assert counts[field] == plan[field] == nchw.nbytes + nhwc.nbytes
