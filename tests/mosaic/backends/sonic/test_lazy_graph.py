import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.aligned_array import create_aligned_array


def test_reduce_lazy_pointwise_expressions(tmp_path):
    values = np.arange(2 * 3 * 17, dtype=np.float32).reshape(2, 3, 17) - 50
    bias = np.array([2, -1, 5], dtype=np.float32).reshape(1, 3, 1)
    x, b = cnp.asarray(values), cnp.asarray(bias)
    shifted = x + b
    outputs = (
        cnp.sum(shifted * shifted, axis=-1),
        cnp.mean(cnp.abs(x - b), axis=(0, -1), keepdims=True),
        cnp.max(cnp.nn.relu(x * b)),
    )

    # Each reduction has its own input expression. Even the repeated operand
    # of the square is consumed without allocating a tensor for it.
    graph = mosaic.compile_graph(*outputs, output_path=tmp_path, memory_limit_bytes=0)
    assert graph.required_bytes == graph.arena_bytes == 0
    run = graph.bind()
    unfused = mosaic.compile_graph(*outputs, output_path=tmp_path, fuse_kernels=False).bind()
    assert unfused.required_bytes >= values.nbytes
    for _ in range(2):
        expected = (
            np.sum((values + bias) ** 2, axis=-1),
            np.mean(np.abs(values - bias), axis=(0, -1), keepdims=True),
            np.max(np.maximum(values * bias, 0)),
        )
        for actual, baseline, reference in zip(run(), unfused(), expected, strict=True):
            np.testing.assert_array_equal(actual, baseline, strict=True)
            np.testing.assert_array_equal(actual, reference, strict=True)
        values *= -1


@pytest.mark.parametrize("request_product", [True, False])
def test_materialize_shared_projection_once(tmp_path, request_product):
    x = np.arange(15, dtype=np.float32).reshape(3, 5) - 8
    weight = np.arange(35, dtype=np.float32).reshape(5, 7) - 18
    product = cnp.asarray(x) @ cnp.asarray(weight)
    outputs = [cnp.sum(cnp.abs(product), axis=0), cnp.max(product * product, axis=-1)]
    if request_product:
        outputs.append(product)

    # Both reductions read the same projection. The caller's result buffer
    # can hold it when requested, otherwise one aligned arena slot suffices.
    product_bytes = np.prod(product.shape) * product.dtype.itemsize
    expected_bytes = 0 if request_product else (product_bytes + 63) // 64 * 64
    graph = mosaic.compile_graph(*outputs, output_path=tmp_path, memory_limit_bytes=expected_bytes)
    assert graph.required_bytes == expected_bytes
    storage = create_aligned_array((expected_bytes + 128,), np.uint8, alignment=64)
    storage.fill(0xA5)
    run = graph.bind(arena=storage[64:-64])
    out = [np.empty(var.shape, dtype=var.dtype) for var in outputs]
    for _ in range(2):
        result = x @ weight
        expected = [np.abs(result).sum(axis=0), (result * result).max(axis=-1)]
        if request_product:
            expected.append(result)
        for actual, buffer, reference in zip(run(out=out), out, expected, strict=True):
            assert actual is buffer
            np.testing.assert_array_equal(actual, reference, strict=True)
        x += 1
    assert np.all(storage[:64] == 0xA5)
    assert np.all(storage[-64:] == 0xA5)


def test_reshape_chain_writes_directly_to_output(tmp_path):
    values = np.arange(3 * 16, dtype=np.float32).reshape(3, 16) - 17
    x = cnp.asarray(values)
    result = cnp.reshape(cnp.reshape(x + x, (2, 3, 8)), (6, 8))
    graph = mosaic.compile_graph(result, output_path=tmp_path, memory_limit_bytes=0)
    assert graph.arena_bytes == 0
    run = graph.bind()
    storage = np.full(values.size + 2, -999, dtype=np.float32)
    out = storage[1:-1].reshape(result.shape)
    assert run(out=out) is out
    np.testing.assert_array_equal(out, (values + values).reshape(result.shape), strict=True)
    assert storage[0] == storage[-1] == -999


@pytest.mark.parametrize("keep_view", [False, True])
def test_only_overwrite_after_last_reader(tmp_path, keep_view):
    rng = np.random.default_rng(58)
    values = rng.standard_normal((8, 16), dtype=np.float32)
    matrix = np.eye(16, dtype=np.float32)
    x = cnp.asarray(values) @ cnp.asarray(matrix)
    scores = x + cnp.asarray(np.arange(16, dtype=np.float32))
    probs = cnp.nn.softmax(scores, axis=-1)
    # A view consumed after softmax keeps the original projection live. Without
    # that second reader softmax can consume the projection in place.
    if keep_view:
        view = cnp.reshape(cnp.reshape(x, (4, 32)), x.shape)
        result = probs + view
    else:
        result = cnp.sum(probs * probs, axis=-1)
    budget = (2 if keep_view else 1) * values.nbytes
    graph = mosaic.compile_graph(result, output_path=tmp_path, memory_limit_bytes=budget)
    assert graph.required_bytes == budget
    run = graph.bind()
    for _ in range(2):
        np.testing.assert_allclose(run(), cnp.nn.evaluate(result), rtol=1e-5, atol=1e-6)
        values *= -1


def test_reuse_one_arena_across_different_schedules(tmp_path):
    rng = np.random.default_rng(59)
    x = rng.standard_normal((16, 256), dtype=np.float32)
    weights = rng.standard_normal((256, 256), dtype=np.float32)
    projection = cnp.asarray(x) @ cnp.asarray(weights)
    first = mosaic.compile_graph(projection, num_threads=3, output_path=tmp_path)
    # The second program overwrites the entire first program's worker scratch.
    assert first.required_bytes > 0
    values = np.arange(first.required_bytes // 4, dtype=np.float32)
    a = cnp.asarray(values)
    second = mosaic.compile_graph((a + a) - a, fuse_kernels=False, output_path=tmp_path)
    assert second.required_bytes == first.required_bytes
    arena = create_aligned_array((first.arena_bytes,), dtype=np.uint8, alignment=64)
    project, shift = first.bind(arena), second.bind(arena)
    for _ in range(3):
        np.testing.assert_allclose(project(), x @ weights, rtol=1e-5, atol=5e-5)
        np.testing.assert_array_equal(shift(), values)
        x *= -1
