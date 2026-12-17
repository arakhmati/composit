import numpy as np
import pytest

import composit as cnp
from model_zoo.stable_diffusion.autoencoder_kl import interpolate
import mosaic


@pytest.mark.parametrize(
    "shape, filters, strides, padding, threads",
    [
        ((2, 5, 7, 3), (5, 2, 3, 3), (2, 1), (1, 2), 1),
        ((1, 6, 9, 13), (8, 1, 1, 13), (1, 1), (0, 0), 1),
        ((2, 9, 11, 96), (32, 3, 3, 96), (1, 1), (1, 1), 3),
    ],
)
def test_convolution(tmp_path, shape, filters, strides, padding, threads):
    # Integer inputs keep each product and partial sum exactly representable.
    rng = np.random.default_rng(29)
    x = rng.integers(-3, 4, size=shape, dtype=np.int8).astype(np.float32)
    w = rng.integers(-3, 4, size=filters, dtype=np.int8).astype(np.float32)
    result = cnp.nn.convolution(cnp.asarray(x), cnp.asarray(w), channels_last=True, strides=strides, padding=padding)
    run = mosaic.compile(result, output_path=tmp_path, backend="sonic", num_threads=threads)
    expected = cnp.evaluate(result)
    np.testing.assert_array_equal(run(), expected, strict=True)
    x *= -1
    np.testing.assert_array_equal(run(), -expected, strict=True)


def test_pool_and_interpolate(tmp_path):
    pixels = -np.random.default_rng(19).random((2, 5, 7, 3), dtype=np.float32)
    pixels[1, 2, 3, 1] = np.nan
    pooled = cnp.nn.max_pool(
        cnp.asarray(pixels), channels_last=True, kernel_size=(3, 2), strides=(2, 1), padding=(1, 1)
    )
    result = interpolate(pooled, channels_last=True)
    actual = mosaic.evaluate(result, output_path=tmp_path, backend="sonic")
    np.testing.assert_array_equal(actual, cnp.evaluate(result), strict=True)
