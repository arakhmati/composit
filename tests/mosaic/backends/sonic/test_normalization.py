import numpy as np
import pytest

import composit as cnp
from composit.nn.layers import group_norm, layer_norm
import mosaic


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
    options = dict(output_path=tmp_path, backend="sonic", constants=[scale, bias])
    run = mosaic.compile(result, num_threads=3, **options)
    serial = mosaic.compile(result, **options)
    assert run.plan[result.node] == "normalization"
    assert sum(step != "inline" for step in run.plan.values()) == 5
    assert serial.arena_bytes == 0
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
    run = mosaic.compile(result, mean, output_path=tmp_path, backend="sonic")
    assert run.plan[mean.node] == "reduction"
    assert "normalization" not in run.plan.values()
    values = run()
    for value, var in zip(values, (result, mean), strict=True):
        np.testing.assert_allclose(value, cnp.nn.evaluate(var), atol=1e-6)


def test_reject_different_reduction_axes(tmp_path):
    x = cnp.asarray(np.ones((4, 4), dtype=np.float32))
    scale = cnp.asarray(np.ones(4, dtype=np.float32))
    bias = cnp.asarray(np.zeros(4, dtype=np.float32))
    result = layer_norm(x, scale, bias, axis=0)
    graph = mosaic.compile_graph(result, output_path=tmp_path)
    assert "normalization" not in graph.plan.values()


def test_reject_dropped_axes_and_repeated_affine_operands(tmp_path):
    # Without keepdims the mean broadcasts along columns instead of rows.
    x = cnp.asarray(np.ones((4, 4), dtype=np.float32))
    scale = cnp.asarray(np.ones(4, dtype=np.float32))
    bias = cnp.asarray(np.zeros(4, dtype=np.float32))
    centered = x - cnp.mean(x, axis=-1)
    first = centered / cnp.sqrt(cnp.mean(centered * centered, axis=-1) + 1e-5) * scale + bias
    # Reusing the scaled value as the bias would require a removed node as a leaf.
    centered = scale - cnp.mean(scale, axis=-1, keepdims=True)
    scaled = centered / cnp.sqrt(cnp.mean(centered * centered, axis=-1, keepdims=True) + 1e-5) * scale
    graph = mosaic.compile_graph(first, scaled + scaled, output_path=tmp_path)
    assert "normalization" not in graph.plan.values()


@pytest.mark.parametrize("keep_original", [False, True])
def test_normalization_reuses_only_dead_data(tmp_path, keep_original):
    rng = np.random.default_rng(238)
    values = rng.standard_normal((128, 768), dtype=np.float32)
    source = cnp.asarray(values)
    data = source + source
    scale = cnp.asarray(rng.standard_normal(768, dtype=np.float32))
    bias = cnp.asarray(rng.standard_normal(768, dtype=np.float32))
    norm = layer_norm(data, scale, bias)
    # A residual read after normalization must still see the original data.
    result = norm + data if keep_original else cnp.sum(norm, axis=-1)
    budget = values.nbytes * (2 if keep_original else 1)
    program = mosaic.compile_graph(result, output_path=tmp_path, memory_limit_bytes=budget, num_threads=3)
    assert program.plan[norm.node] == "normalization"
    assert program.required_bytes == budget
    run = program.bind()
    for _ in range(2):
        np.testing.assert_allclose(run(), cnp.nn.evaluate(result), rtol=1e-5, atol=2e-5, strict=True)
        values *= -1
