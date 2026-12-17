import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic.fusion import fuse
from mosaic.backends.sonic.softmax import Softmax


@pytest.mark.parametrize("shape,axis", [((2, 3, 128, 128), -1), ((2, 9, 17), 2), ((7,), (-1,))])
def test_softmax(tmp_path, shape, axis):
    scores = np.random.default_rng(7).standard_normal(shape, dtype=np.float32) - 1000
    x = cnp.asarray(scores)
    result = cnp.nn.softmax(x, axis=axis)
    plan = fuse(result.graph, {result.node})
    assert set(plan) == {x.node, result.node}
    assert isinstance(plan.nodes[result.node]["operation"], Softmax)
    actual = mosaic.evaluate(result, backend="sonic", output_path=tmp_path, num_threads=3)
    exp = np.exp(scores - scores.max(axis=axis, keepdims=True))
    expected = exp / exp.sum(axis=axis, keepdims=True, dtype=np.float64).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, strict=True)


def test_softmax_nonfinite_and_masked_rows(tmp_path):
    scores = np.zeros((5, 19), dtype=np.float32)
    scores[0, 1] = scores[1, -1] = np.nan
    scores[2] = -np.inf
    scores[3, 4] = np.inf
    scores[4, 1:] = -np.inf
    result = cnp.nn.softmax(cnp.asarray(scores), axis=-1)
    actual = mosaic.evaluate(result, backend="sonic", output_path=tmp_path)
    assert np.isnan(actual[:4]).all()
    np.testing.assert_array_equal(actual[4], [1] + [0] * 18)


def test_softmax_preserves_requested_exponential_and_other_axes():
    x = cnp.asarray(np.ones((2, 4, 4), dtype=np.float32))
    exp = cnp.exp(x - cnp.max(x, axis=-1, keepdims=True))
    result = exp / cnp.sum(exp, axis=-1, keepdims=True)
    plan = fuse(result.graph, {result.node, exp.node})
    assert exp.node in plan
    assert not isinstance(plan.nodes[result.node]["operation"], Softmax)
    other = cnp.nn.softmax(x, axis=1)
    plan = fuse(other.graph, {other.node})
    assert not isinstance(plan.nodes[other.node]["operation"], Softmax)


@pytest.mark.parametrize("omitted", ["max", "sum"])
def test_omitted_keepdims_preserves_column_broadcast(tmp_path, omitted):
    # On a square matrix either broadcast fits, but a dropped axis applies the
    # reduced values to columns instead of rows.
    scores = np.array([[1, 0, 2], [4, 1, -2], [3, 3, 3]], dtype=np.float32)
    x = cnp.asarray(scores)
    max_options = {} if omitted == "max" else {"keepdims": True}
    sum_options = {} if omitted == "sum" else {"keepdims": True}
    exp = cnp.exp(x - cnp.max(x, axis=-1, **max_options))
    result = exp / cnp.sum(exp, axis=-1, **sum_options)
    plan = fuse(result.graph, {result.node})
    assert not isinstance(plan.nodes[result.node]["operation"], Softmax)
    actual = mosaic.evaluate(result, backend="sonic", output_path=tmp_path)
    expected = np.exp(scores - scores.max(axis=-1, **max_options))
    expected /= expected.sum(axis=-1, **sum_options)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, strict=True)
