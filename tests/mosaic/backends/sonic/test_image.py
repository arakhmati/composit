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
    if filters[0] == 5:
        # With five output channels the compiler selects a scalar panel.
        elements = np.prod(filters[1:])
        assert run.arena_bytes == (elements * 4 + 63) // 64 * 64
    expected = cnp.evaluate(result)
    np.testing.assert_array_equal(run(), expected, strict=True)
    x *= -1
    np.testing.assert_array_equal(run(), -expected, strict=True)


def test_large_convolution_with_dynamic_weights(tmp_path):
    # Cross two input-channel chunks and a partial spatial tile. Two diagonal
    # filters give an exact reference without materializing every image patch.
    x = np.random.default_rng(31).integers(-3, 4, size=(1, 64, 65, 256), dtype=np.int8).astype(np.float32)
    filters = np.zeros((128, 3, 3, 256), dtype=np.float32)
    filters[:, 0, 0, :128] = np.eye(128, dtype=np.float32)
    filters[:, 1, 1, 128:] = np.eye(128, dtype=np.float32)
    bias = np.arange(128, dtype=np.float32)
    conv = cnp.nn.convolution(cnp.asarray(x), cnp.asarray(filters), channels_last=True, padding=(1, 1))
    run = mosaic.compile(conv + cnp.asarray(bias), output_path=tmp_path, backend="sonic", num_threads=3)
    expected = x[..., 128:].copy()
    expected[:, 1:, 1:] += x[:, :-1, :-1, :128]
    np.testing.assert_array_equal(run(), expected + bias, strict=True)
    filters *= -1
    np.testing.assert_array_equal(run(), bias - expected, strict=True)


def test_pool_and_interpolate(tmp_path):
    pixels = -np.random.default_rng(19).random((2, 5, 7, 3), dtype=np.float32)
    pixels[1, 2, 3, 1] = np.nan
    pooled = cnp.nn.max_pool(
        cnp.asarray(pixels), channels_last=True, kernel_size=(3, 2), strides=(2, 1), padding=(1, 1)
    )
    result = interpolate(pooled, channels_last=True)
    actual = mosaic.evaluate(result, output_path=tmp_path, backend="sonic")
    np.testing.assert_array_equal(actual, cnp.evaluate(result), strict=True)


@pytest.mark.parametrize("threads, fused", [(1, False), (3, True)])
def test_frozen_winograd_filter(tmp_path, threads, fused):
    import torch

    # The last panel is partial, and a panel straddles the batch boundary.
    rng = np.random.default_rng(228)
    x = rng.normal(0, 0.3, size=(2, 46, 90, 128)).astype(np.float32)
    filters = rng.normal(0, 0.01, size=(128, 3, 3, 128)).astype(np.float32)
    bias = rng.normal(0, 0.02, size=128).astype(np.float32)
    weight = cnp.asarray(filters)
    conv = cnp.nn.convolution(cnp.asarray(x), weight, channels_last=True, padding=(1, 1))
    run = mosaic.compile(
        conv + cnp.asarray(bias),
        constants=[weight],
        output_path=tmp_path,
        backend="sonic",
        num_threads=threads,
        fuse_kernels=fused,
    )
    (source,) = tmp_path.glob("*.cpp")
    assert "sonic::winograd::prepare" in source.read_text()
    original = torch.tensor(filters).permute(0, 3, 1, 2)
    filters.fill(0)
    for _ in range(2):
        expected = torch.nn.functional.conv2d(
            torch.from_numpy(x).permute(0, 3, 1, 2), original, torch.from_numpy(bias), padding=1
        )
        np.testing.assert_allclose(run(), expected.permute(0, 2, 3, 1).numpy(), rtol=1e-5, atol=5e-6, strict=True)
        x *= -1
        bias *= -1
