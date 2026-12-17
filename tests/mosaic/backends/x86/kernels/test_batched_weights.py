from ctypes import cdll

import numpy as np
import pytest

from mosaic.aligned_array import create_aligned_array
from mosaic.backends.x86.compile import compile_shared_library
from mosaic.backends.x86.kernels.matrix_multiplication import generate_module
from mosaic.ctypes import cast_numpy_array_to_pointer
from mosaic.tilelab.layout import DefaultLayout, TransposedLayout
from mosaic.tilelab.tile import AtomicTileConfig, TileConfig, from_tilized_array, to_tilized_array


def _config(shape, transpose=False, tile=None):
    layout = DefaultLayout()
    if transpose:
        axes = tuple(range(len(shape)))
        layout = TransposedLayout(order=axes[:-2] + axes[-2:][::-1])
    scalar = AtomicTileConfig(level_name="scalar", shape=tile or shape, layout=layout)
    if tile is None:
        return scalar
    return TileConfig(level_name="outer", shape=shape, layout=layout, next_level_tile_config=scalar)


@pytest.mark.parametrize(
    "left,right,transpose,avx,tiles",
    [
        ((3, 5), (5, 7), False, False, None),
        ((5, 13), (13, 8), False, True, None),
        ((3, 5, 8), (8, 2), False, True, None),
        ((2, 7, 16), (16, 2), False, True, None),
        ((2, 6, 131), (131, 32), False, True, None),
        ((2, 3, 4, 11), (11, 5), False, True, None),
        ((2, 3, 4, 11), (11, 16), False, True, None),
        ((2, 3, 5, 7), (2, 3, 7, 5), False, True, None),
        ((2, 3, 7, 11), (2, 3, 11, 8), False, True, None),
        ((2, 3, 5, 8), (2, 3, 8, 7), True, True, None),
        ((2, 3, 5, 8), (2, 1, 8, 16), False, True, None),
        ((2, 3, 5, 8), (3, 8, 8), False, True, None),
        ((3, 4, 2), (2, 5), True, True, None),
        ((3, 4, 11), (11, 2), True, True, None),
        ((3, 4, 16), (16, 5), True, False, None),
        ((3, 4, 16), (16, 5), True, True, None),
        ((3, 4, 16), (16, 6), True, True, ((1, 2, 8), (8, 3), (1, 2, 3))),
        ((3, 4, 16), (16, 6), False, False, ((1, 2, 8), (8, 3), (1, 2, 3))),
    ],
)
def test_native_matmul(tmp_path, left, right, transpose, avx, tiles):
    rng = np.random.default_rng(32)
    a = rng.standard_normal(left, dtype=np.float32)
    b = rng.standard_normal(right, dtype=np.float32)
    actual = _run_kernel(tmp_path, a, b, transpose, avx, tiles)
    np.testing.assert_allclose(actual, a @ b, atol=2e-6, rtol=1e-5, strict=True)


@pytest.mark.parametrize(
    "left,right",
    [
        ((1, 128, 768), (768, 768)),
        ((1, 128, 768), (768, 3072)),
        ((1, 128, 3072), (3072, 768)),
        ((1, 12, 128, 64), (1, 12, 64, 128)),
        ((1, 12, 128, 128), (1, 12, 128, 64)),
        ((2, 8, 131), (131, 96)),  # Final partial panel, shared across batches.
        ((1, 20, 205), (205, 192)),  # 64 output channels and a partial 192-deep panel.
        ((2, 3, 20, 17), (2, 1, 17, 128)),  # One key matrix per batch, shared across heads.
    ],
)
def test_projection_and_attention_panels(tmp_path, left, right):
    # Keep every partial sum exactly representable in float32, even for K=3072.
    rng = np.random.default_rng(42)
    a = rng.integers(-8, 9, size=left, dtype=np.int8).astype(np.float32)
    b = rng.integers(-8, 9, size=right, dtype=np.int8).astype(np.float32)
    actual = _run_kernel(tmp_path, a, b, transpose=False, avx=True, tiles=None)
    np.testing.assert_array_equal(actual, a @ b, strict=True)


def _run_kernel(tmp_path, a, b, transpose, avx, tiles):
    a_tile, b_tile, output_tile = tiles or (None, None, None)
    a_config = _config(a.shape, tile=a_tile)
    b_config = _config(b.shape, transpose=transpose, tile=b_tile)
    output_config = _config(a.shape[:-1] + b.shape[-1:], tile=output_tile)

    symbol, module = generate_module(
        [a_config, b_config], output_config, [a.dtype, b.dtype], a.dtype, use_avx_manually=avx
    )
    source = tmp_path / "matmul.cpp"
    module.save(source)
    kernel = getattr(cdll.LoadLibrary(compile_shared_library(source)), symbol)
    kernel.restype = None

    a_flat = to_tilized_array(a, a_config)
    b_flat = to_tilized_array(b, b_config)
    size = np.prod(output_config.shape)
    output = create_aligned_array((size + 8,), a.dtype)
    output.fill(np.nan)
    kernel(*(cast_numpy_array_to_pointer(array) for array in (a_flat, b_flat, output)))
    assert np.isnan(output[size:]).all()
    return from_tilized_array(output[:size], output_config)


@pytest.mark.parametrize(
    "left,right,output",
    [
        ((3, 4, 8), (7, 2), (3, 4, 2)),
        ((3, 4, 8), (2, 8, 2), (3, 4, 2)),
        ((3, 4, 8), (8, 2), (4, 2)),
    ],
)
def test_reject_incompatible_matrix_shapes(left, right, output):
    with pytest.raises(ValueError, match="dimensions"):
        generate_module(
            [_config(left), _config(right)],
            _config(output),
            [np.float32, np.float32],
            np.float32,
            use_avx_manually=True,
        )
