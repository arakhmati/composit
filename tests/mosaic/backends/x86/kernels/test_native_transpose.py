from ctypes import CDLL

import numpy as np

import codegen as c
from mosaic.aligned_array import create_aligned_array
from mosaic.backends.x86.compile import compile_shared_library
from mosaic.backends.x86.kernels import transpose
from mosaic.ctypes import cast_numpy_array_to_pointer
from mosaic.tilelab.layout import DefaultLayout
from mosaic.tilelab.tile import AtomicTileConfig


def test_contiguous_axis_swaps(tmp_path):
    def tile(shape):
        return AtomicTileConfig(level_name="tile", shape=shape, layout=DefaultLayout())

    module = c.Module([], [])
    cases = {}
    for shape, axes in [
        ((2, 3, 17, 19), (0, 1, 3, 2)),  # Attention with both row and column tails.
        ((2, 7, 3, 9), (0, 2, 1, 3)),  # Whole attention heads.
        ((2, 3, 9, 11), (0, 2, 3, 1)),  # NCHW to NHWC.
        ((2, 3, 5, 32), (0, 3, 1, 2)),  # NHWC to NCHW.
        ((3, 2, 5, 7), (3, 2, 1, 0)),  # General permutation.
    ]:
        x = create_aligned_array(shape, np.float32)
        x.flat[:] = np.arange(x.size)
        expected = x.transpose(axes)
        name, kernel = transpose.generate_module([tile(shape)], tile(expected.shape), [x.dtype], x.dtype, axes)
        module += kernel
        cases[name] = x, expected

    source = tmp_path / "swaps.cpp"
    module.save(source)
    library = CDLL(compile_shared_library(source))
    for name, (x, expected) in cases.items():
        output = create_aligned_array(expected.shape, x.dtype)
        output.fill(np.nan)
        kernel = getattr(library, name)
        kernel.restype = None
        kernel(cast_numpy_array_to_pointer(x), cast_numpy_array_to_pointer(output))
        np.testing.assert_array_equal(output, expected)
