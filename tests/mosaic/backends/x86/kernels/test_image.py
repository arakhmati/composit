import ctypes

import numpy as np
import pytest

import composit as cnp
from model_zoo.stable_diffusion.autoencoder_kl import interpolate
from mosaic.aligned_array import align_array, create_aligned_array
from mosaic.backends.x86.compile import compile_shared_library
from mosaic.backends.x86.kernels import image
from mosaic.ctypes import cast_numpy_array_to_pointer
from mosaic.tilelab.layout import DefaultLayout, TransposedLayout
from mosaic.tilelab.tile import AtomicTileConfig


def _tile(shape):
    return AtomicTileConfig(level_name="scalar", shape=shape, layout=DefaultLayout())


def _run(tmp_path, result, *inputs):
    name, module = image.generate_module(
        [_tile(array.shape) for array in inputs],
        _tile(result.shape),
        [array.dtype for array in inputs],
        result.dtype,
        result.graph.nodes[result.node]["operation"],
    )
    source = tmp_path / "image.cpp"
    module.save(source)
    kernel = getattr(ctypes.CDLL(compile_shared_library(source)), name)
    kernel.restype = None
    output = create_aligned_array(result.shape, result.dtype)
    kernel(*(cast_numpy_array_to_pointer(align_array(array)) for array in inputs), cast_numpy_array_to_pointer(output))
    return output


@pytest.mark.parametrize(
    "weight_shape, options",
    [
        ((4, 2, 3, 3), {}),
        ((3, 2, 3, 11), {"strides": (2, 1), "padding": (1, 2)}),
        ((16, 1, 1, 16), {"strides": (2, 2)}),
        ((8, 3, 3, 16), {"padding": (1, 1)}),
    ],
)
def test_convolution(tmp_path, weight_shape, options):
    rng = np.random.default_rng(37)
    pixels = rng.standard_normal((2, 5, 7, weight_shape[-1]), dtype=np.float32)
    weights = rng.standard_normal(weight_shape, dtype=np.float32)
    result = cnp.nn.convolution(cnp.asarray(pixels), cnp.asarray(weights), channels_last=True, **options)
    np.testing.assert_allclose(_run(tmp_path, result, pixels, weights), cnp.evaluate(result), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "shape,filter_shape,stride,padding",
    [
        ((2, 15, 19, 3), (64, 7, 7, 3), (2, 2), (3, 3)),  # RGB stem and partial pixel block.
        ((2, 7, 9, 193), (32, 3, 3, 193), (1, 1), (1, 1)),  # Accumulate separate filter rows.
        ((1, 9, 7, 12), (128, 3, 3, 12), (1, 1), (1, 1)),  # Multiple output channel blocks.
        ((1, 8, 8, 64), (64, 1, 1, 64), (1, 1), (0, 0)),
    ],
)
def test_packed_convolution(tmp_path, shape, filter_shape, stride, padding):
    # Integer-valued inputs keep all partial sums exact in float32.
    rng = np.random.default_rng(42)
    pixels = rng.integers(-4, 5, size=shape, dtype=np.int8).astype(np.float32)
    weights = rng.integers(-4, 5, size=filter_shape, dtype=np.int8).astype(np.float32)
    result = cnp.nn.convolution(
        cnp.asarray(pixels), cnp.asarray(weights), channels_last=True, strides=stride, padding=padding
    )
    np.testing.assert_array_equal(_run(tmp_path, result, pixels, weights), cnp.evaluate(result), strict=True)


def test_max_pool(tmp_path):
    pixels = -np.random.default_rng(37).random((2, 5, 7, 19), dtype=np.float32)
    pixels[0, 1, 2, 1] = np.nan
    result = cnp.nn.max_pool(
        cnp.asarray(pixels), channels_last=True, kernel_size=(3, 2), strides=(1, 2), padding=(1, 1)
    )
    np.testing.assert_array_equal(_run(tmp_path, result, pixels), cnp.evaluate(result))


def test_nearest_interpolate(tmp_path):
    pixels = np.arange(60, dtype=np.float32).reshape(2, 2, 5, 3)
    result = interpolate(cnp.asarray(pixels), channels_last=True)
    np.testing.assert_array_equal(_run(tmp_path, result, pixels), cnp.evaluate(result))


def test_image_kernel_requirements():
    pixels = cnp.asarray(np.zeros((1, 4, 5, 3), dtype=np.float32))
    result = cnp.nn.max_pool(pixels, channels_last=True, kernel_size=(2, 2))
    operation = result.graph.nodes[result.node]["operation"]
    source, dest = _tile(pixels.shape), _tile(result.shape)
    with pytest.raises(NotImplementedError, match="float32"):
        image.generate_module([source], dest, [np.float64], np.float32, operation)
    with pytest.raises(NotImplementedError, match="contiguous"):
        transposed = source.set(layout=TransposedLayout(order=(0, 3, 1, 2)))
        image.generate_module([transposed], dest, [np.float32], np.float32, operation)
    with pytest.raises(ValueError, match="output shape"):
        image.generate_module([source], source, [np.float32], np.float32, operation)
    average = cnp.nn.average_pool(pixels, channels_last=True, kernel_size=(2, 2))
    with pytest.raises(NotImplementedError, match="max pooling"):
        image.generate_module([source], dest, [np.float32], np.float32, average.graph.nodes[average.node]["operation"])
