"""Verify the upload layouts chosen for Blackhole graph products."""

import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires stock Blackhole TTSim and the RISC-V C++26 cross-compiler",
)


def _compile(path, *outputs, firmware_percent=100, **kwargs):
    # Favor removing scalar packing work regardless of input bank placement.
    return mosaic.compile(
        *outputs,
        output_path=path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        performance_model={"scalar_cycles": 4, "firmware_percent": firmware_percent},
        **kwargs,
    )


def test_packed_dynamic_matrix_and_frozen_filters(tmp_path):
    rng = np.random.default_rng(142)
    a, b, image, filters = (
        rng.integers(-3, 4, size=shape).astype(np.float32)
        for shape in ((9, 272), (2, 5, 272), (1, 4, 5, 16), (32, 3, 3, 16))
    )
    # Both products cross K-slice boundaries. A shared matrix must be
    # repacked from its current strided view on each invocation.
    matrix = rng.integers(-3, 4, size=(272, 96)).astype(np.float32)[:, ::2]
    weight, kernel = cnp.asarray(matrix), cnp.asarray(filters)
    conv = cnp.nn.convolution(cnp.asarray(image), kernel, channels_last=True)
    run = _compile(tmp_path, cnp.asarray(a) @ weight, cnp.asarray(b) @ weight, conv, constants=[kernel])
    assert len(run.plan["packed_inputs"]) == 2
    assert [op["packed_rhs"] for op in run.plan["performance"]["operations"]] == [True, True, True]

    patches = np.lib.stride_tricks.sliding_window_view(image, (3, 3), axis=(1, 2))
    expected = np.einsum("bhwcij,oijc->bhwo", patches, filters)
    filters.fill(0)
    for _ in range(2):
        first, second, actual = run()
        np.testing.assert_array_equal(first, a @ matrix, strict=True)
        np.testing.assert_array_equal(second, b @ matrix, strict=True)
        np.testing.assert_array_equal(actual, expected, strict=True)
        matrix *= -1


def test_incompatible_consumers_keep_plain_inputs(tmp_path):
    rng = np.random.default_rng(143)
    a = rng.integers(-3, 4, size=(8, 16)).astype(np.float32)
    matrices = [rng.integers(-3, 4, size=(16, 32)).astype(np.float32) for _ in range(4)]
    x = cnp.asarray(a)
    packed, raw, viewed, returned = map(cnp.asarray, matrices)
    outputs = [
        x @ packed,
        x @ raw,
        cnp.nn.relu(raw),
        x @ viewed,
        cnp.nn.relu(cnp.reshape(viewed, (32, 16))),
        x @ returned,
        returned,
    ]
    run = _compile(tmp_path, *outputs)
    products = [op for op in run.plan["performance"]["operations"] if op["method"] == "projection"]
    assert len(run.plan["packed_inputs"]) == 1
    assert len(products) == 4 and sum(op["packed_rhs"] for op in products) == 1
    for actual, expected in zip(run(), cnp.evaluate(*outputs), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)


def test_row_unpack_and_direct_first_slice(tmp_path):
    # Each worker owns eight output tiles. With K=32 there is one call
    # per output tile, two depth tiles and no FP32 slice merge.
    rng = np.random.default_rng(144)
    x = rng.integers(-2, 3, size=(120, 32)).astype(np.float32)
    weight = rng.integers(-2, 3, size=(32, 1024)).astype(np.float32)
    inputs, matrix = cnp.asarray(x), cnp.asarray(weight)
    # Isolate the issue count for contiguous packs. With firmware
    # costing, a wider panel can trade scatter issue for fewer loads.
    run = _compile(tmp_path, inputs @ matrix, cnp.nn.relu(inputs) @ matrix, firmware_percent=0)
    products = [op for op in run.plan["performance"]["operations"] if op["method"] == "projection"]
    assert len(products) == 2
    for op in products:
        assert op["row_input"] and op["workers"] == 120
        assert op["scalar_ops"] == 8 * 23
        assert op["replay_words_per_mma"] == 15
        assert op["compute_cycles"] == (16 * 15 + 8 * 23) * 4
        assert op["mma"] == 120 * 8 * 2
    first, second = run()
    np.testing.assert_array_equal(first, x @ weight)
    np.testing.assert_array_equal(second, np.maximum(x, 0) @ weight)


def test_row_unpack_uses_the_same_k_slice_boundaries(tmp_path):
    # Three K slices, a partial row strip and two neighboring matrix
    # heads. Fractional values detect unintended reassociation of sums.
    rng = np.random.default_rng(145)
    x = cnp.asarray(rng.standard_normal((2, 13, 528), dtype=np.float32))
    y = cnp.asarray(rng.standard_normal((528, 48), dtype=np.float32))
    output = x @ y
    tuned = _compile(tmp_path / "tuned", output)
    baseline = mosaic.compile(output, output_path=tmp_path / "baseline", backend="sonic", target="blackhole")
    (op,) = tuned.plan["performance"]["operations"]
    assert op["row_input"] and not baseline.plan["performance"]["operations"][0]["row_input"]
    np.testing.assert_array_equal(tuned(), baseline())


def test_packer_accumulates_in_l1_without_scalar_tile_adds(tmp_path):
    # Each call packs 128 FP32 results. Only control instructions
    # remain in the scalar estimate, even on the two later calls.
    rng = np.random.default_rng(146)
    x = rng.integers(-3, 4, size=(8, 528)).astype(np.float32)
    y = rng.integers(-3, 4, size=(528, 16)).astype(np.float32)
    # A downstream consumer selects the graph path over standalone GEMM.
    run = _compile(tmp_path, cnp.nn.relu(cnp.asarray(x) @ cnp.asarray(y)))
    op = run.plan["performance"]["operations"][0]
    assert op["row_input"] and op["workers"] == 1
    assert op["mma"] == 33
    assert op["scalar_ops"] == 3 * 23
    assert op["compute_cycles"] == (33 * 15 + 3 * 23) * 4
    np.testing.assert_array_equal(run(), np.maximum(x @ y, 0))
