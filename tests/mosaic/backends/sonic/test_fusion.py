import numpy as np
import pytest
from scipy.special import erf

import composit as cnp
import mosaic


def test_single_source_and_single_pointwise_pass(tmp_path):
    rng = np.random.default_rng(17)
    x = rng.standard_normal((3, 7, 16), dtype=np.float32)
    y = rng.standard_normal((1, 7, 1), dtype=np.float32)
    a, b = cnp.asarray(x), cnp.asarray(y)
    shifted = a + b
    result = cnp.nn.relu(shifted * shifted - b)
    run = mosaic.compile(result, backend="sonic", output_path=tmp_path)
    assert run.plan[result.node] == "pointwise"
    assert {node for node, step in run.plan.items() if step != "inline"} == {a.node, b.node, result.node}
    assert run.arena_bytes == 0
    for _ in range(2):
        np.testing.assert_allclose(run(), np.maximum((x + y) ** 2 - y, 0), rtol=1e-5, atol=1e-6)
        x *= -1
    (source,) = tmp_path.glob("*.cpp")
    assert source.read_text().count("void run_model(") == 1


@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_projection_bias_activation(tmp_path, activation):
    rng = np.random.default_rng(18)
    x = rng.standard_normal((2, 5, 13), dtype=np.float32)
    weight = rng.standard_normal((13, 19), dtype=np.float32)
    bias = rng.standard_normal(19, dtype=np.float32)
    product = cnp.asarray(x) @ cnp.asarray(weight)
    projected = product + cnp.asarray(bias)
    result = getattr(cnp.nn, activation)(projected)
    run = mosaic.compile(result, backend="sonic", output_path=tmp_path)
    assert run.plan[product.node] == run.plan[projected.node] == "inline"
    assert run.plan[result.node] == "projection"
    assert run.arena_bytes == 0
    actual = run()
    z = x @ weight + bias
    expected = np.maximum(z, 0) if activation == "relu" else z * (1 + erf(z / np.sqrt(2))) / 2
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)


def test_shared_and_requested_values_stay_live(tmp_path):
    x = np.arange(32, dtype=np.float32).reshape(2, 16)
    a = cnp.asarray(x)
    shared = cnp.sqrt(a)
    plus = shared + a
    other = cnp.nn.relu(shared - a)
    result = cnp.abs(plus) * a + other
    run = mosaic.compile(plus, result, backend="sonic", output_path=tmp_path)
    assert run.plan[plus.node] == run.plan[shared.node] == "pointwise"
    assert run.arena_bytes == x.nbytes
    first, second = run()
    np.testing.assert_allclose(first, np.sqrt(x) + x)
    np.testing.assert_allclose(second, (np.sqrt(x) + x) * x + np.maximum(np.sqrt(x) - x, 0))


def test_convolution_bias(tmp_path):
    rng = np.random.default_rng(19)
    x = cnp.asarray(rng.standard_normal((2, 9, 11, 96), dtype=np.float32))
    w = cnp.asarray(rng.standard_normal((32, 3, 3, 96), dtype=np.float32))
    bias = cnp.asarray(rng.standard_normal((1, 1, 1, 32), dtype=np.float32))
    product = cnp.nn.convolution(x, w, channels_last=True, padding=(1, 1))
    output = bias + product
    options = dict(output_path=tmp_path, num_threads=3, backend="sonic")
    unfused = mosaic.compile(output, fuse_kernels=False, **options)
    run = mosaic.compile(output, **options)
    assert unfused.plan[product.node] == "convolution"
    assert run.plan[product.node] == "inline"
    assert run.plan[output.node] == "convolution"
    assert run.arena_bytes < unfused.arena_bytes
    np.testing.assert_array_equal(run(), unfused())


def test_parallel_packed_projection(tmp_path):
    rng = np.random.default_rng(20)
    x = rng.standard_normal((2, 64, 256), dtype=np.float32)
    weight = rng.standard_normal((256, 512), dtype=np.float32)
    bias = rng.standard_normal(512, dtype=np.float32)
    result = cnp.nn.relu(cnp.asarray(x) @ cnp.asarray(weight) + cnp.asarray(bias))
    run = mosaic.compile(result, output_path=tmp_path, num_threads=3, backend="sonic")
    # Sixteen column panels divide unevenly across the three workers.
    for _ in range(2):
        np.testing.assert_allclose(run(), np.maximum(x @ weight + bias, 0), atol=4e-5, rtol=1e-5, strict=True)
        x *= -1


@pytest.mark.parametrize("threads", [1, 3])
def test_frozen_projection_panels(tmp_path, threads):
    rng = np.random.default_rng(21)
    x = rng.normal(0, 0.1, (2, 13, 256)).astype(np.float32)
    w = rng.normal(0, 0.1, (256, 512)).astype(np.float32)
    a, weight = cnp.asarray(x), cnp.asarray(w)
    product = a @ weight
    # Two projections can share one transformed copy of the constant.
    other = cnp.abs(a) @ weight
    run = mosaic.compile(product, other, constants=[weight], output_path=tmp_path, backend="sonic", num_threads=threads)
    original = w.copy()
    w.fill(0)
    for _ in range(2):
        first, second = run()
        np.testing.assert_allclose(first, x @ original, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(second, np.abs(x) @ original, atol=2e-6, rtol=1e-5)
        x *= -1


def test_frozen_weight_with_other_uses_keeps_its_layout(tmp_path):
    rng = np.random.default_rng(22)
    x = rng.normal(0, 0.1, (16, 256)).astype(np.float32)
    w = rng.normal(0, 0.1, (256, 256)).astype(np.float32)
    a, weight = cnp.asarray(x), cnp.asarray(w)
    product = a @ weight
    options = dict(backend="sonic", output_path=tmp_path, constants=[weight])
    actual, returned = mosaic.compile(product, weight, **options)()
    np.testing.assert_allclose(actual, x @ w, atol=2e-6, rtol=1e-5)
    np.testing.assert_array_equal(returned, w)
    actual, transposed = mosaic.compile(product, cnp.transpose(weight), **options)()
    np.testing.assert_allclose(actual, x @ w, atol=2e-6, rtol=1e-5)
    np.testing.assert_array_equal(transposed, w.T)


@pytest.mark.parametrize("threads", [1, 3])
def test_attention_projection_layouts(tmp_path, threads):
    rng = np.random.default_rng(23)
    x = rng.normal(0, 0.1, (2, 32, 192)).astype(np.float32)
    w = rng.normal(0, 0.1, (192, 256)).astype(np.float32)
    b = rng.normal(0, 0.1, 256).astype(np.float32)
    weight = cnp.asarray(w)
    projected = cnp.asarray(x) @ weight + cnp.asarray(b)
    split = cnp.reshape(projected, (2, 32, 8, 32))
    query = cnp.transpose(split, (0, 2, 1, 3))

    # The reverse transform follows a batched product split across row blocks.
    p = rng.normal(0, 0.1, (2, 8, 32, 64)).astype(np.float32)
    v = rng.normal(0, 0.1, (2, 8, 64, 32)).astype(np.float32)
    product = cnp.asarray(p) @ cnp.asarray(v)
    context = cnp.transpose(product, (0, 2, 1, 3))
    run = mosaic.compile(query, context, constants=[weight], output_path=tmp_path, backend="sonic", num_threads=threads)
    assert run.plan[projected.node] == run.plan[split.node] == run.plan[product.node] == "inline"
    assert run.plan[query.node] == run.plan[context.node] == "projection"
    assert run.arena_bytes == 0
    actual_query, actual_context = run()
    expected = (x @ w + b).reshape(2, 32, 8, 32).transpose(0, 2, 1, 3)
    np.testing.assert_allclose(actual_query, expected, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(actual_context, (p @ v).transpose(0, 2, 1, 3), atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("return_view", [True, False])
def test_attention_projection_keeps_requested_or_shared_view(tmp_path, return_view):
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    w = np.arange(128, dtype=np.float32).reshape(4, 32)
    split = cnp.reshape(cnp.asarray(x) @ cnp.asarray(w), (2, 3, 2, 16))
    query = cnp.transpose(split, (0, 2, 1, 3))
    first = split if return_view else cnp.sqrt(split)
    run = mosaic.compile(first, query, output_path=tmp_path, backend="sonic")
    assert run.plan[split.node] == "view"
    assert run.plan[query.node] == "kernel"
    actual, transposed = run()
    expected = (x @ w).reshape(2, 3, 2, 16)
    np.testing.assert_array_equal(actual, expected if return_view else np.sqrt(expected))
    np.testing.assert_array_equal(transposed, expected.transpose(0, 2, 1, 3))
