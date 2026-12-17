from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

import composit as cnp
from composit.numpy.core import create_input
import flashlight
import mosaic


def test_flashlight_graph_with_shared_projection_weights(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.ReLU(), torch.nn.Linear(7, 3)).eval()
        inputs = torch.randn(2, 9, 5)
    outputs = flashlight.trace(model, inputs)
    actual = mosaic.evaluate(outputs, output_path=tmp_path)
    np.testing.assert_allclose(actual, model(inputs).detach().numpy(), rtol=1e-5, atol=1e-6, strict=True)


@pytest.mark.parametrize("fuse_kernels", [True, False])
@pytest.mark.parametrize("reuse_buffers", [True, False])
def test_repeated_execution_with_shared_storage(tmp_path, fuse_kernels, reuse_buffers):
    x = np.arange(15, dtype=np.float32).reshape(3, 5)
    bias = np.arange(5, dtype=np.float32)
    features = cnp.asarray(x, "features")
    weight = cnp.asarray(bias, "bias")
    shifted = features + weight
    flattened = cnp.reshape(shifted, (15,))
    output = cnp.square(flattened) + flattened
    run = mosaic.compile(
        shifted,
        output,
        output_path=tmp_path,
        constants=[weight],
        fuse_kernels=fuse_kernels,
        reuse_buffers=reuse_buffers,
    )
    expected = x + bias
    first, second = run()
    x.fill(1)
    bias.fill(100)
    updated, _ = run()
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected.ravel() ** 2 + expected.ravel())
    np.testing.assert_array_equal(updated, np.broadcast_to(1 + np.arange(5), (3, 5)))


@pytest.mark.parametrize("reduce_output", [False, True])
def test_reuse_smallest_buffer_that_fits(reduce_output):
    from mosaic.backends.x86.passes.create_buffers import populate_buffer_descriptors

    x = cnp.asarray(np.ones((4, 16), dtype=np.float32))
    large = cnp.abs(x)
    small = cnp.mean(large, axis=-1, keepdims=True)
    centered = large - small
    # Both the full tensor and its row means become free at this subtraction.
    output = cnp.mean(centered, axis=-1, keepdims=True) if reduce_output else cnp.abs(centered)
    graph = populate_buffer_descriptors(output.graph, reuse_buffers=True, outputs={output.node})
    expected = small if reduce_output else large
    assert graph.nodes[output.node]["buffer_descriptors"] == graph.nodes[expected.node]["buffer_descriptors"]


def test_models_can_share_a_build_directory(tmp_path):
    x = np.arange(5, dtype=np.float32)
    features = cnp.asarray(x, "features")
    plus = mosaic.compile(features + features, output_path=tmp_path)
    times = mosaic.compile(features * features, output_path=tmp_path)
    np.testing.assert_array_equal(plus(), x + x)
    np.testing.assert_array_equal(times(), x * x)
    np.testing.assert_array_equal(plus(), x + x)


def test_validate_native_inputs_before_call(tmp_path):
    indices = np.array([[0, 2]], dtype=np.int64)
    ids = create_input("ids", lambda: indices, indices.shape, indices.dtype)
    table = np.arange(15, dtype=np.float32).reshape(3, 5)
    run = mosaic.compile(cnp.nn.embedding(ids, cnp.asarray(table)), output_path=tmp_path)
    np.testing.assert_array_equal(run(), table[indices])
    for value in (-1, 3):
        indices[0, 0] = value
        with pytest.raises(IndexError, match="Embedding index"):
            run()
    indices = np.zeros((1, 1), dtype=np.int64)
    with pytest.raises(ValueError, match="Expected ids"):
        run()
    indices = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected ids"):
        run()


def test_no_silent_fallback(tmp_path):
    x = cnp.asarray(np.ones((2, 3), dtype=np.float64))
    with pytest.raises(NotImplementedError, match="float32"):
        mosaic.compile(cnp.nn.relu(x), output_path=tmp_path)


def test_distinct_inputs_with_the_same_name(tmp_path):
    left = cnp.asarray(np.array([2], dtype=np.float32), "features")
    right = cnp.asarray(np.array([3], dtype=np.float32), "features")
    with pytest.raises(ValueError, match="Multiple input bindings for features"):
        mosaic.compile(left + left, right * right, output_path=tmp_path)
    np.testing.assert_array_equal(mosaic.evaluate(left + left, output_path=tmp_path), [4])
    np.testing.assert_array_equal(mosaic.evaluate(right + right, output_path=tmp_path), [6])


@pytest.mark.parametrize(
    "num_threads, error", [(0, ValueError), (-1, ValueError), (2**31, ValueError), (True, TypeError), (2.5, TypeError)]
)
def test_validate_num_threads(tmp_path, num_threads, error):
    features = cnp.asarray(np.ones(2, dtype=np.float32))
    for build in (mosaic.compile, mosaic.evaluate):
        with pytest.raises(error):
            build(features, output_path=tmp_path, num_threads=num_threads)


@pytest.mark.parametrize("fuse_kernels", [True, False])
def test_parallel_models(tmp_path, fuse_kernels):
    # Odd image height, a wide projection, and a narrower one exercise
    # different partitions. Use small integers for exact FP32 comparisons.
    rng = np.random.default_rng(12)

    def values(*shape):
        return rng.integers(-2, 3, size=shape, dtype=np.int8).astype(np.float32)

    pixels = values(1, 11, 16, 64)
    filters = cnp.asarray(values(64, 3, 3, 64))
    image = cnp.nn.convolution(cnp.asarray(pixels), filters, channels_last=True, padding=(1, 1))
    features = cnp.reshape(cnp.nn.relu(image), (176, 64))
    output = (features @ cnp.asarray(values(64, 256))) @ cnp.asarray(values(256, 128))
    # Both callables share a library and own distinct pools and scratch buffers.
    models = [mosaic.compile(output, output_path=tmp_path, fuse_kernels=fuse_kernels, num_threads=n) for n in (3, 4)]
    with ThreadPoolExecutor(max_workers=4) as callers:
        for _ in range(2):
            pixels[:] = values(*pixels.shape)
            expected = cnp.evaluate(output)
            for actual in callers.map(lambda run: run(), models * 4):
                np.testing.assert_array_equal(actual, expected, strict=True)


def test_parallel_batched_product(tmp_path):
    rng = np.random.default_rng(5)
    left = rng.standard_normal((5, 64, 64), dtype=np.float32)
    right = rng.standard_normal((5, 64, 64), dtype=np.float32)
    product = cnp.asarray(left) @ cnp.asarray(right)
    # More threads than heads leaves an idle worker at each barrier.
    for _ in range(3):
        actual = mosaic.evaluate(product, output_path=tmp_path, num_threads=6)
        np.testing.assert_allclose(actual, left @ right, rtol=1e-5, atol=1e-5)
        left *= -1
