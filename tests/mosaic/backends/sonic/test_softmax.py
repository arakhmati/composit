import numpy as np
import pytest

import composit as cnp
import mosaic


@pytest.mark.parametrize("shape,axis", [((2, 3, 128, 128), -1), ((2, 9, 17), 2), ((7,), (-1,))])
def test_softmax(tmp_path, shape, axis):
    scores = np.random.default_rng(7).standard_normal(shape, dtype=np.float32) - 1000
    x = cnp.asarray(scores)
    result = cnp.nn.softmax(x, axis=axis)
    run = mosaic.compile(result, backend="sonic", output_path=tmp_path, num_threads=3)
    assert run.plan[result.node] == "softmax"
    assert run.arena_bytes == 0
    assert {node for node, step in run.plan.items() if step != "inline"} == {x.node, result.node}
    actual = run()
    exp = np.exp(scores - scores.max(axis=axis, keepdims=True))
    expected = exp / exp.sum(axis=axis, keepdims=True, dtype=np.float64).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, strict=True)


@pytest.mark.parametrize("width", [16, 19])
def test_softmax_consumes_scaled_masked_scores(tmp_path, width):
    scores = np.random.default_rng(8).standard_normal((2, 3, 5, width), dtype=np.float32)
    scale = np.array(2.0, dtype=np.float32)
    mask = np.zeros((2, 1, 1, width), dtype=np.float32)
    mask[0, ..., -4:] = -np.inf
    scaled = cnp.asarray(scores) / cnp.asarray(scale)
    masked = scaled + cnp.asarray(mask)
    result = cnp.nn.softmax(masked, axis=-1)
    graph = mosaic.compile_graph(result, output_path=tmp_path, memory_limit_bytes=0)
    assert graph.plan[scaled.node] == graph.plan[masked.node] == "inline"
    assert graph.plan[result.node] == "softmax"
    assert graph.arena_bytes == 0
    run = graph.bind()
    for _ in range(2):
        logits = scores / scale + mask
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        expected = exp / exp.sum(axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
        np.testing.assert_allclose(run(), expected, rtol=1e-6, strict=True)
        scale[...] = 4.0
        mask[...] = mask[::-1]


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


def test_softmax_preserves_requested_exponential_and_other_axes(tmp_path):
    x = cnp.asarray(np.ones((2, 4, 4), dtype=np.float32))
    exp = cnp.exp(x - cnp.max(x, axis=-1, keepdims=True))
    result = exp / cnp.sum(exp, axis=-1, keepdims=True)
    other = cnp.nn.softmax(x, axis=1)
    graph = mosaic.compile_graph(result, exp, other, output_path=tmp_path)
    assert graph.plan[exp.node] == "pointwise"
    assert "softmax" not in graph.plan.values()
    first, exponentials, second = graph.bind()()
    np.testing.assert_array_equal(first, np.full(x.shape, 0.25, dtype=np.float32))
    np.testing.assert_array_equal(exponentials, np.ones(x.shape, dtype=np.float32))
    np.testing.assert_array_equal(second, first)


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
    run = mosaic.compile(result, backend="sonic", output_path=tmp_path)
    assert run.plan[result.node] != "softmax"
    actual = run()
    expected = np.exp(scores - scores.max(axis=-1, **max_options))
    expected /= expected.sum(axis=-1, **sum_options)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, strict=True)
