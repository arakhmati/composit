import numpy as np
import pytest

import composit as cnp
from composit.nn.layers import group_norm, layer_norm
import mosaic
from mosaic.backends.sonic.fusion import Normalization, fuse


@pytest.mark.parametrize(
    "shape,groups,axis,silu",
    [
        ((2, 17, 13), None, -1, False),
        ((1, 128, 768), None, -1, False),
        ((2, 18, 7, 11), 3, 1, False),
        ((2, 7, 5, 27), 3, -1, True),  # Vector and scalar tails.
        ((1, 31, 37, 128), 32, -1, True),
        ((2, 7, 11, 32), 32, -1, False),
    ],
)
def test_affine_normalization(tmp_path, shape, groups, axis, silu):
    rng = np.random.default_rng(42)
    x = rng.standard_normal(shape, dtype=np.float32)
    params = (shape[axis],) if axis == -1 else (shape[1], 1, 1)
    scale, bias = [cnp.asarray(rng.standard_normal(params, dtype=np.float32)) for _ in range(2)]
    data = cnp.asarray(x)
    epsilon = np.array(1e-6, dtype=np.float32)
    if groups is None:
        result = layer_norm(data, scale, bias, epsilon=cnp.asarray(epsilon))
    else:
        result = group_norm(data, scale, bias, num_groups=groups, channel_axis=axis, epsilon=cnp.asarray(epsilon))
    if silu:
        result = cnp.nn.silu(result)
    plan = fuse(result.graph, {result.node})
    assert len(plan) == 5
    assert plan.nodes[result.node]["operation"] == Normalization(groups, axis == 1, silu)
    options = dict(output_path=tmp_path, backend="sonic", constants=[scale, bias])
    run = mosaic.compile(result, num_threads=3, **options)
    serial = mosaic.compile(result, **options)
    for _ in range(2):
        expected = cnp.nn.evaluate(result)
        actual = run()
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6, strict=True)
        np.testing.assert_array_equal(actual, serial(), strict=True)
        x *= 0.05
        epsilon[...] = 0.1


def test_shared_normalization_intermediates(tmp_path):
    x = cnp.asarray(np.arange(24, dtype=np.float32).reshape((3, 8)))
    scale = cnp.asarray(np.ones(8, dtype=np.float32))
    bias = cnp.asarray(np.zeros(8, dtype=np.float32))
    mean = cnp.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    normalized = layer_norm(x, scale, bias)
    result = centered + normalized
    plan = fuse(result.graph, {result.node, mean.node})
    assert not any(isinstance(data["operation"], Normalization) for _, data in plan.nodes(data=True))
    values = mosaic.evaluate(result, mean, output_path=tmp_path, backend="sonic")
    for value, var in zip(values, (result, mean), strict=True):
        np.testing.assert_allclose(value, cnp.nn.evaluate(var), atol=1e-6)


def test_reject_different_reduction_axes():
    x = cnp.asarray(np.ones((4, 4), dtype=np.float32))
    scale = cnp.asarray(np.ones(4, dtype=np.float32))
    bias = cnp.asarray(np.zeros(4, dtype=np.float32))
    result = layer_norm(x, scale, bias, axis=0)
    plan = fuse(result.graph, {result.node})
    assert not isinstance(plan.nodes[result.node]["operation"], Normalization)


def test_reject_dropped_axes_and_repeated_affine_operands():
    # Without keepdims the mean broadcasts along columns instead of rows.
    x = cnp.asarray(np.ones((4, 4), dtype=np.float32))
    scale = cnp.asarray(np.ones(4, dtype=np.float32))
    bias = cnp.asarray(np.zeros(4, dtype=np.float32))
    centered = x - cnp.mean(x, axis=-1)
    first = centered / cnp.sqrt(cnp.mean(centered * centered, axis=-1) + 1e-5) * scale + bias
    # Reusing the scaled value as the bias would require a removed node as a leaf.
    centered = scale - cnp.mean(scale, axis=-1, keepdims=True)
    scaled = centered / cnp.sqrt(cnp.mean(centered * centered, axis=-1, keepdims=True) + 1e-5) * scale
    for result in (first, scaled + scaled):
        plan = fuse(result.graph, {result.node})
        assert not any(isinstance(data["operation"], Normalization) for _, data in plan.nodes(data=True))
