"""C++26 host conversions for native Blackhole BF16 and BFP8_B tensors."""

import ctypes as ct
from functools import cache
from math import prod
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mosaic.backends.x86.passes.generate_and_compile import _compile


@cache
def _codec():
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        lib = _compile(
            """
#include <sonic/blackhole_bfp.hpp>
using namespace sonic::blackhole::bfp;
extern "C" void fold_bn(const float* w, const float* m, const float* v, const float* g, const float* b,
                        float e, size_t n, size_t k, size_t block, float* out, uint8_t* packed_bias) {
    fold(w, m, v, g, b, e, n, k, block, out, packed_bias);
}
extern "C" void pack_bf16(const float* input, uint16_t* output, size_t count) {
    for (size_t i = 0; i < count; ++i) output[i] = bf16(input[i]);
}
extern "C" void unpack_bf16(const uint16_t* input, float* output, size_t count) {
    for (size_t i = 0; i < count; ++i) output[i] = std::bit_cast<float>(uint32_t(input[i]) << 16);
}
extern "C" void pack_bfp(const float* input, uint8_t* output, size_t k, size_t n, size_t block,
                         size_t depth, size_t group, bool ohwi) {
    Layout{k, n, block, depth, group, ohwi}.pack(input, output);
}
extern "C" void unpack_bfp(const uint8_t* input, float* output, size_t k, size_t n, size_t block,
                           size_t depth, size_t group, bool ohwi) {
    Layout{k, n, block, depth, group, ohwi}.unpack(input, output);
}
""",
            Path(tmp),
            backend="sonic",
        )
        for func in (lib.pack_bf16, lib.unpack_bf16):
            func.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
            func.restype = None
        for func in (lib.pack_bfp, lib.unpack_bfp):
            func.argtypes = [ct.c_void_p, ct.c_void_p] + [ct.c_size_t] * 5 + [ct.c_bool]
            func.restype = None
        lib.fold_bn.argtypes = [ct.c_void_p] * 5 + [ct.c_float] + [ct.c_size_t] * 3 + [ct.c_void_p] * 2
        lib.fold_bn.restype = None
        return lib


def pack_bf16(value):
    """Round FP32 to BF16, returning contiguous uint16 words in the original shape."""
    src = np.asarray(value, dtype=np.float32, order="C")
    dst = np.empty(src.shape, dtype=np.uint16)
    _codec().pack_bf16(src.ctypes.data, dst.ctypes.data, src.size)
    return dst


def unpack_bf16(value):
    """Widen BF16 words to FP32 without changing the shape."""
    src = np.asarray(value, order="C")
    if src.dtype != np.uint16:
        raise TypeError("Expected uint16 BF16 words")
    dst = np.empty(src.shape, dtype=np.float32)
    _codec().unpack_bf16(src.ctypes.data, dst.ctypes.data, src.size)
    return dst


def _positive(value):
    if isinstance(value, (bool, np.bool_)) or index(value) <= 0:
        raise ValueError("Expected a positive integer")
    return index(value)


def _layout(shape, group_tiles, stream):
    shape = tuple(map(_positive, shape))
    if len(shape) == 4:
        n, k = shape[0], prod(shape[1:])
    elif len(shape) == 2 and stream is None:
        k, n = shape
    else:
        raise ValueError("Expected an OHWI filter or a non-streamed K×N matrix")
    block = (n + 15) // 16 * 16
    depth = (k + 15) // 16 * 16
    tiles = block * depth // 256
    if stream is None:
        group_tiles = _positive(group_tiles)
        if tiles % group_tiles:
            raise ValueError("group_tiles must divide the number of 16×16 faces")
    else:
        block, depth = map(_positive, stream)
        if any(x % 16 for x in (k, n, block, depth)):
            raise ValueError("Streamed K, N, block_columns and slice_depth must be multiples of 16")
        block, depth = min(block, n), min(depth, k)
    return tiles * 272, (k, n, block, depth, group_tiles, len(shape) == 4)


def _pack(value, group_tiles, stream):
    src = np.asarray(value, dtype=np.float32, order="C")
    size, layout = _layout(src.shape, group_tiles, stream)
    dst = np.empty(size, dtype=np.uint8)
    _codec().pack_bfp(src.ctypes.data, dst.ctypes.data, *layout)
    return dst


def _unpack(packed, shape, group_tiles, stream):
    shape = tuple(shape)
    size, layout = _layout(shape, group_tiles, stream)
    src = np.frombuffer(packed, dtype=np.uint8)
    if src.size != size:
        raise ValueError(f"Expected {size} BFP8_B bytes, received {src.size}")
    dst = np.empty(shape, dtype=np.float32)
    _codec().unpack_bfp(src.ctypes.data, dst.ctypes.data, *layout)
    return dst


def pack_bfp8_b(value, *, group_tiles=1):
    """Pack K×N or OHWI weights into a contiguous uint8 upload, padding K and N to 16.

    Faces advance along K within each 16-column output panel. Each group
    starts with 16 exponent bytes per face followed by 256 codes per face.
    """
    return _pack(value, group_tiles, None)


def unpack_bfp8_b(packed, shape, *, group_tiles=1):
    """Decode a packed upload to the original FP32 K×N or OHWI shape."""
    return _unpack(packed, shape, group_tiles, None)


def pack_stream_filter(value, block_columns, slice_depth):
    """Pack OHWI weights in output block, K slice, then SrcA group order.

    Each group contains up to four panels of 16 output channels. The last
    block, slice and group occupy only their actual number of faces.
    """
    return _pack(value, 0, (block_columns, slice_depth))


def unpack_stream_filter(packed, shape, block_columns, slice_depth):
    """Decode the streamed BFP8_B filter back to FP32 OHWI order."""
    return _unpack(packed, shape, 0, (block_columns, slice_depth))


def round_bfp8_b(value):
    """Quantize and widen FP32 in groups of 16 along the last axis."""
    value = np.asarray(value, dtype=np.float32)
    if not value.ndim or not value.size:
        raise ValueError("Expected a nonempty array with a channel axis")
    matrix = value.reshape(-1, value.shape[-1])
    return unpack_bfp8_b(pack_bfp8_b(matrix), matrix.shape).reshape(value.shape)


def fold_bn(weight, mean, variance, gamma, beta, epsilon, columns):
    """Fold frozen normalization into an OHWI filter and a BFP8_B bias per column block."""
    columns = _positive(columns)
    arrays = [np.asarray(a, dtype=np.float32, order="C") for a in (weight, mean, variance, gamma, beta)]
    if arrays[0].ndim != 4 or not arrays[0].size:
        raise ValueError("Expected a nonempty OHWI filter")
    n = arrays[0].shape[0]
    if n % 16 or columns > 128 or columns % 16 or any(a.shape != (n,) for a in arrays[1:]):
        raise ValueError("Invalid folded convolution shape")
    scaled = np.empty_like(arrays[0])
    bias = np.empty(n + (n + columns - 1) // columns * 16, dtype=np.uint8)
    _codec().fold_bn(
        *(a.ctypes.data for a in arrays),
        float(epsilon),
        n,
        scaled.size // n,
        columns,
        scaled.ctypes.data,
        bias.ctypes.data,
    )
    return scaled, bias
