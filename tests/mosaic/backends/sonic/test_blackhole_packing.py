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


def _compile(path, *outputs, **kwargs):
    # Favor removing scalar packing work regardless of input bank placement.
    return mosaic.compile(
        *outputs,
        output_path=path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        performance_model={"scalar_cycles": 4},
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


def test_wide_packed_panels(tmp_path):
    # Each worker owns eight adjacent output tiles. Both projections
    # use the same matrix so the planner can keep it in SRAM.
    rng = np.random.default_rng(144)
    x = rng.integers(-2, 3, size=(120, 32)).astype(np.float32)
    weight = rng.integers(-2, 3, size=(32, 1024)).astype(np.float32)
    inputs, matrix = cnp.asarray(x), cnp.asarray(weight)
    run = _compile(tmp_path, inputs @ matrix, cnp.nn.relu(inputs) @ matrix)
    products = [op for op in run.plan["performance"]["operations"] if op["method"] == "projection"]
    assert len(products) == 2
    assert all(op["block"] == [8, 128, 256] and op["workers"] == 120 for op in products)
    first, second = run()
    np.testing.assert_array_equal(first, x @ weight)
    np.testing.assert_array_equal(second, np.maximum(x, 0) @ weight)
