import gc
import weakref

import numpy as np

import composit as cnp


def test_matmul(m=5, k=10, n=3):
    def function(input_var):
        weights = cnp.random.random((k, n))
        bias = cnp.random.random((n,))
        output_var = cnp.matmul(input_var, weights, dtype="int8")
        output_var += bias
        return output_var

    input_var = cnp.asarray(np.random.random((m, k)), name="input_var")
    output_var = function(input_var)
    first_hash = hash(output_var)
    assert first_hash == hash(function(input_var))

    input_var = cnp.ndarray((m, k), name="input_var")
    output_var = function(input_var)
    assert first_hash == hash(output_var)

    input_var = cnp.asarray(np.zeros((m, k)), name="input_var")
    output_var = function(input_var)
    assert first_hash == hash(output_var)


def test_distinct_reductions_and_slices_on_the_same_input():
    array = np.arange(6).reshape(2, 3)
    x = cnp.asarray(array)

    columns, rows, left, right = cnp.evaluate(cnp.sum(x, axis=0), cnp.sum(x, axis=1), x[:, :1], x[:, 1:])

    np.testing.assert_array_equal(columns, array.sum(axis=0))
    np.testing.assert_array_equal(rows, array.sum(axis=1))
    np.testing.assert_array_equal(left, array[:, :1])
    np.testing.assert_array_equal(right, array[:, 1:])


def test_shape_and_dtype_cache_distinguishes_operators():
    array = np.arange(3, dtype=np.int32)
    x = cnp.asarray(array)

    assert (x + x).shape == (array + array).shape
    assert (x @ x).shape == (array @ array).shape
    assert cnp.abs(x).dtype == np.abs(array).dtype
    assert cnp.exp(x).dtype == np.exp(array).dtype


def test_operation_cache_releases_graph_inputs():
    weights = np.arange(6).reshape(2, 3)
    reference = weakref.ref(weights)
    output = cnp.transpose(cnp.asarray(weights), axes=(1, 0))
    np.testing.assert_array_equal(cnp.evaluate(output), weights.T)
    del output, weights
    gc.collect()
    assert reference() is None
