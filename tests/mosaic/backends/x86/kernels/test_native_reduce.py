import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.tilelab.tile_view import ScalarTileLevel, TileLevel


@pytest.mark.parametrize(
    "shape,axes,keepdims",
    [
        ((2, 3, 135), -1, True),  # Row reduction with a partial vector at the end.
        ((2, 5, 1, 1), (2, 3), False),  # Singleton spatial dimensions.
        ((2, 5, 7, 7), (2, 3), False),  # ResNet spatial mean.
        ((2, 5, 3, 32, 3), (1, 2, 4), True),  # NHWC group normalization.
        ((2, 3, 5, 7), (0, 2), False),  # Noncontiguous axes.
    ],
)
def test_native_reduction_axes(tmp_path, shape, axes, keepdims):
    array = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    x = cnp.asarray(array)
    operations = ("sum", "mean", "max")
    outputs = [getattr(cnp, op)(x, axis=axes, keepdims=keepdims) for op in operations]
    results = mosaic.evaluate(*outputs, output_path=tmp_path)
    for op, result in zip(operations, results, strict=True):
        expected = getattr(np, op)(array, axis=axes, keepdims=keepdims)
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5, strict=True)


def test_native_max_propagates_nan_in_vectors_and_tail(tmp_path):
    array = -np.arange(3 * 35, dtype=np.float32).reshape(3, 35)
    array[0, 0] = np.nan
    array[1, -2] = np.nan
    array[2, :] = -np.inf
    result = mosaic.evaluate(cnp.max(cnp.asarray(array), axis=-1), output_path=tmp_path)
    np.testing.assert_array_equal(result, array.max(axis=-1), strict=True)


def test_native_sum_and_mean_keep_small_terms(tmp_path):
    array = np.ones((2, 129), dtype=np.float32)
    array[:, 0], array[:, -1] = 1e8, -1e8
    x = cnp.asarray(array)
    total, mean = mosaic.evaluate(cnp.sum(x, axis=-1), cnp.mean(x, axis=-1), output_path=tmp_path)
    np.testing.assert_array_equal(total, array.sum(axis=-1, dtype=np.float64).astype(np.float32), strict=True)
    np.testing.assert_array_equal(mean, array.mean(axis=-1, dtype=np.float64).astype(np.float32), strict=True)


def test_multilevel_reductions_keep_tile_order(tmp_path):
    array = np.random.default_rng(1).standard_normal((4, 8, 8), dtype=np.float32)
    x = cnp.asarray(array)
    hierarchy = (
        TileLevel(level_name="full", tile_shape=array.shape),
        TileLevel(level_name="L1", tile_shape=(1, 4, 4)),
        ScalarTileLevel(level_name="scalar", rank=3),
    )
    outputs = [fn(x, axis=-1, keepdims=True) for fn in (cnp.sum, cnp.mean, cnp.max)]
    results = mosaic.evaluate(*outputs, input_var_to_scheme={x: hierarchy}, output_path=tmp_path)
    for fn, result in zip((np.sum, np.mean, np.max), results, strict=True):
        np.testing.assert_allclose(result, fn(array, axis=-1, keepdims=True), atol=1e-5, strict=True)
