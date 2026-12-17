import numpy as np
import pytest

import composit as cnp
import mosaic


def test_reduction_axes(tmp_path):
    values = np.random.default_rng(42).standard_normal((2, 5, 5), dtype=np.float32)
    x = cnp.asarray(values)
    # Equal-sized axes need distinct kernels despite identical output shapes.
    cases = [(1, False), (-1, False), ((0, -1), True), (None, False), ((), False)]
    outputs, expected = [], []
    for kind in ("sum", "mean", "max"):
        for axis, keepdims in cases:
            outputs.append(getattr(cnp, kind)(x, axis=axis, keepdims=keepdims))
            expected.append(getattr(np, kind)(values, axis=axis, keepdims=keepdims))
    scalar = cnp.asarray(np.array(-3.25, dtype=np.float32))
    outputs.extend([cnp.sum(scalar, axis=0), cnp.max(scalar, axis=-1)])
    expected.extend([np.float32(-3.25)] * 2)
    results = mosaic.evaluate(*outputs, backend="sonic", output_path=tmp_path)
    for result, reference in zip(results, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-5, atol=1e-6, strict=True)


def test_max_negative_and_nonfinite(tmp_path):
    values = np.array([[-2, -3, -1], [-np.inf] * 3, [0, np.nan, 2]], dtype=np.float32)
    result = mosaic.evaluate(cnp.max(cnp.asarray(values), axis=1), backend="sonic", output_path=tmp_path)
    np.testing.assert_array_equal(result, values.max(axis=1), strict=True)


def test_embedding_checks_current_ids(tmp_path):
    ids = np.array([[0, 1, 0], [3, 1, 2]], dtype=np.int64)
    table = np.arange(28, dtype=np.float32).reshape(4, 7)
    embedding = cnp.nn.embedding(cnp.asarray(ids), cnp.asarray(table))
    run = mosaic.compile(embedding, backend="sonic", output_path=tmp_path, fuse_kernels=False)
    np.testing.assert_array_equal(run(), table[ids], strict=True)
    ids[0, 0] = 3
    np.testing.assert_array_equal(run(), table[ids], strict=True)
    for index in (-1, 4):
        ids[0, 0] = index
        with pytest.raises(IndexError):
            run()
