"""Contiguous NHWC image kernels. Convolution weights use OHWI order."""

from math import gcd, prod
from operator import index
from textwrap import indent

import numpy as np

import codegen as c
from composit.introspection import class_name
from mosaic.backends.x86.avx import float_vector_ops
from mosaic.backends.x86.constants import AVX_SIZE, MEMORY_ALIGNMENT
from mosaic.backends.x86.kernel_name import create_kernel_name
from mosaic.backends.x86.kernels.matrix_multiplication import mm256_reduce_add_ps
from mosaic.tilelab.layout import DefaultLayout
from mosaic.tilelab.tile import AtomicTileConfig


def _dimensions(values, size, minimum=1):
    dims = tuple(index(value) for value in values)
    if len(dims) != size or min(dims) < minimum:
        raise ValueError(f"Expected {size} dimensions >= {minimum}, got {dims}")
    return dims


def _shape(config):
    if not isinstance(config, AtomicTileConfig) or not isinstance(config.layout, DefaultLayout):
        raise NotImplementedError("Image kernels require contiguous atomic tiles")
    return _dimensions(config.shape, 4)


def _pair(operation, name, default):
    values = getattr(operation, name, None)
    return (default, default) if values is None else _dimensions(values, 2, default)


def should_parallelize_convolution(inputs, output):
    # Each output element is one dot product over an HWC filter.
    return prod(output.shape) * prod(inputs[1].shape[1:]) >= 4_194_304


def _pack_filters(height, width, out_channels):
    return out_channels % 32 == 0 and height * width >= 49 and width >= 4


def _panel_rows(kh, kw, channels):
    # Split large filters by row to keep the packed panel in cache.
    return 1 if kh * kw * channels > 1536 else kh


def convolution_scratch_bytes(inputs, output):
    _, height, width, out_channels = output.shape
    if not _pack_filters(height, width, out_channels):
        return 0
    _, kh, kw, channels = inputs[1].shape
    # At most four 16-lane FP32 vectors per input channel, including AVX-512.
    return _panel_rows(kh, kw, channels) * kw * channels * 64 * np.dtype(np.float32).itemsize


def _schedule_convolution(loops, *, parallel):
    if not parallel:
        return """
    constexpr int64_t oc_begin = 0, oc_end = OC, row_begin = 0, row_end = N * OH;
    """ + loops

    # Splitting small feature maps by whole cache lines avoids packing the
    # same filters on every worker. Large maps benefit from spatial locality.
    return """
    constexpr int64_t Group = Block < 16 ? 16 : Block;
    constexpr int64_t Groups = OC / Group;
    const bool by_channel = OH * OW < 4096 && OC % Group == 0 && Groups >= pool->size()
                            && reinterpret_cast<uintptr_t>(output) % 64 == 0;
    const int64_t tasks = by_channel ? Groups : N * OH;
    mosaic_parallel_for(pool, tasks, [&](int64_t begin, int64_t end, [[maybe_unused]] MosaicScratch& scratch) {
        const int64_t oc_begin = by_channel ? begin * Group : 0;
        const int64_t oc_end = by_channel ? end * Group : OC;
        const int64_t row_begin = by_channel ? 0 : begin;
        const int64_t row_end = by_channel ? N * OH : end;
        """ + indent(loops, "    ") + "\n    });"


def _packed_convolution(out_channels, rows, *, parallel):
    # Interleave OHWI filters by output channel. A filter vector now updates
    # several neighboring pixels, without a horizontal reduction per output.
    constants = f"constexpr int64_t OC = {out_channels}, Rows = {rows};" + float_vector_ops(allow_avx512=True) + """
    constexpr int Pixels = 4;
    constexpr int Vectors = Lanes == 16 && OC % 64 == 0 ? 4 : 2;
    constexpr int Block = Vectors * Lanes;
    constexpr int64_t K = KH * KW * C;
    constexpr int64_t Size = Rows * KW * C;
    struct alignas(64) Panel { float data[Size][Block]; };
    static const float zero[C] = {};"""
    # A worker owns its scratch panel and all filter rows for each output.
    if parallel:
        loops = """
    static_assert(sizeof(Panel) <= sizeof(scratch.data));
    auto* packed = new (scratch.data) Panel;"""
    else:
        loops = "std::unique_ptr<Panel> packed(new Panel);"
    loops += """
    for (int64_t oc = oc_begin; oc < oc_end; oc += Block) {
        for (int ky0 = 0; ky0 < KH; ky0 += Rows) {
            // Read a cache line from each filter at a time.
            for (int64_t i = 0; i < Size; i += 16)
                for (int j = 0; j < Block; ++j)
                    for (int t = 0; t < 16 && i + t < Size; ++t)
                        packed->data[i+t][j] = weights[(oc+j)*K + ky0*KW*C + i+t];

            for (int64_t row = row_begin; row < row_end; ++row) {
                const int64_t n = row / OH, oy = row % OH;
                for (int64_t ox = 0; ox < OW; ox += Pixels) {
                    float* dest = output + (row * OW + ox) * OC + oc;
                    Vector sums[Pixels][Vectors] = {};
                    if (ky0)
                        for (int p = 0; p < Pixels && ox+p < OW; ++p)
                            for (int j = 0; j < Vectors; ++j)
                                sums[p][j] = load(dest + p*OC + j*Lanes);

                    for (int ky = ky0; ky < ky0 + Rows; ++ky) {
                        const int64_t y = oy * SH + ky - PH;
                        if (y < 0 || y >= H) continue;
                        const float* line = input + (n * H + y) * W * C;
                        for (int kx = 0; kx < KW; ++kx) {
                            const float* pixels[Pixels];
                            for (int p = 0; p < Pixels; ++p) {
                                const int64_t x = (ox+p) * SW + kx - PW;
                                pixels[p] = x < 0 || x >= W ? zero : line + x * C;
                            }
                            for (int64_t ic = 0; ic < C; ++ic) {
                                const auto* panel = packed->data[((ky-ky0)*KW + kx)*C + ic];
                                Vector w[Vectors];
                                for (int j = 0; j < Vectors; ++j)
                                    w[j] = load(panel + j*Lanes);
                                #pragma GCC unroll 4
                                for (int p = 0; p < Pixels; ++p) {
                                    const auto value = splat(pixels[p][ic]);
                                    for (int j = 0; j < Vectors; ++j)
                                        sums[p][j] = fma(w[j], value, sums[p][j]);
                                }
                            }
                        }
                    }
                    for (int p = 0; p < Pixels && ox+p < OW; ++p)
                        for (int j = 0; j < Vectors; ++j)
                            store(dest + p*OC + j*Lanes, sums[p][j]);
                }
            }
        }
    }"""
    return constants + _schedule_convolution(loops, parallel=parallel)


def _convolution(out_channels, *, parallel):
    # Reuse each input vector across a block of output channels. Use a divisor
    # of OC so the last block needs no masking, even for RGB outputs.
    constants = f"""
    constexpr int64_t OC = {out_channels}, Block = {gcd(out_channels, AVX_SIZE)};
    constexpr int64_t LANES = {AVX_SIZE}, V = C / LANES * LANES;
    {mm256_reduce_add_ps}
    """
    loops = """
    for (int64_t oc = oc_begin; oc < oc_end; oc += Block) {
        for (int64_t row = row_begin; row < row_end; ++row) {
            const int64_t n = row / OH, oy = row % OH;
            for (int64_t ox = 0; ox < OW; ++ox) {
                __m256 sums[Block] = {};
                float tails[Block] = {};
                for (int64_t ky = 0; ky < KH; ++ky) {
                    const int64_t y = oy * SH + ky - PH;
                    if (y < 0 || y >= H) continue;
                    for (int64_t kx = 0; kx < KW; ++kx) {
                        const int64_t x = ox * SW + kx - PW;
                        if (x < 0 || x >= W) continue;
                        const float* pixel = input + ((n * H + y) * W + x) * C;
                        const float* kernel = weights + ((oc * KH + ky) * KW + kx) * C;
                        for (int64_t ic = 0; ic < V; ic += LANES) {
                            const __m256 patch = _mm256_loadu_ps(pixel + ic);
                            for (int64_t j = 0; j < Block; ++j) {
                                const __m256 filter = _mm256_loadu_ps(kernel + j * KH * KW * C + ic);
                                sums[j] = _mm256_fmadd_ps(patch, filter, sums[j]);
                            }
                        }
                        for (int64_t ic = V; ic < C; ++ic)
                            for (int64_t j = 0; j < Block; ++j)
                                tails[j] += pixel[ic] * kernel[j * KH * KW * C + ic];
                    }
                }
                float* dest = output + (row * OW + ox) * OC + oc;
                for (int64_t j = 0; j < Block; ++j)
                    dest[j] = _mm256_reduce_add_ps(sums[j]) + tails[j];
            }
        }
    }"""
    return constants + _schedule_convolution(loops, parallel=parallel)


def _max_pool():
    return """
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oy = 0; oy < OH; ++oy) {
            for (int64_t ox = 0; ox < OW; ++ox) {
                float* dest = output + ((n * OH + oy) * OW + ox) * C;
                for (int64_t c = 0; c < C; ++c)
                    dest[c] = -INFINITY;
                for (int64_t ky = 0; ky < KH; ++ky) {
                    const int64_t y = oy * SH + ky - PH;
                    if (y < 0 || y >= H) continue;
                    for (int64_t kx = 0; kx < KW; ++kx) {
                        const int64_t x = ox * SW + kx - PW;
                        if (x < 0 || x >= W) continue;
                        const float* pixel = input + ((n * H + y) * W + x) * C;
                        for (int64_t c = 0; c < C; ++c)
                            if (pixel[c] > dest[c] || isnan(pixel[c]))
                                dest[c] = pixel[c];
                    }
                }
            }
        }
    }"""


def _window(operation, input_shapes, *, parallel):
    (batch, height, width, channels), *filters = input_shapes
    if filters:
        out_channels, kh, kw, in_channels = filters[0]
        if in_channels != channels:
            raise ValueError("Convolution filter channels must match the input")
    else:
        if operation.pool_function is not np.max:
            raise NotImplementedError("Only max pooling is supported")
        out_channels = channels
        kh, kw = _dimensions(operation.kernel_size, 2)
        loops = _max_pool()

    sh, sw = _pair(operation, "strides", 1)
    ph, pw = _pair(operation, "padding", 0)
    oh = (height + 2 * ph - kh) // sh + 1
    ow = (width + 2 * pw - kw) // sw + 1
    if filters:
        # Amortize packing across a spatial map. Keep short maps and irregular
        # channel counts on the direct dot product path.
        if _pack_filters(oh, ow, out_channels):
            loops = _packed_convolution(out_channels, _panel_rows(kh, kw, channels), parallel=parallel)
        else:
            loops = _convolution(out_channels, parallel=parallel)
    body = f"""
    constexpr int64_t N = {batch}, H = {height}, W = {width}, C = {channels};
    constexpr int64_t OH = {oh}, OW = {ow};
    constexpr int64_t KH = {kh}, KW = {kw};
    constexpr int64_t SH = {sh}, SW = {sw}, PH = {ph}, PW = {pw};
    {loops}"""
    return (batch, oh, ow, out_channels), (kh, kw, sh, sw, ph, pw), body


def _interpolate(shape):
    batch, height, width, channels = shape
    body = f"""
    constexpr int64_t H = {height}, W = {width}, C = {channels};
    for (int64_t n = 0; n < {batch}; ++n) {{
        for (int64_t y = 0; y < 2 * H; ++y) {{
            for (int64_t x = 0; x < 2 * W; ++x) {{
                const float* pixel = input + ((n * H + y / 2) * W + x / 2) * C;
                float* dest = output + ((n * 2 * H + y) * 2 * W + x) * C;
                for (int64_t c = 0; c < C; ++c)
                    dest[c] = pixel[c];
            }}
        }}
    }}"""
    return (batch, 2 * height, 2 * width, channels), (2, 2), body


def generate_module(input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation, *, parallel=False):
    kind = class_name(operation)
    if kind not in ("convolution", "pool", "interpolate") or not operation.channels_last:
        raise NotImplementedError(f"Expected an NHWC image operation, got {operation}")
    inputs = ["input", "weights"] if kind == "convolution" else ["input"]
    if len(input_tile_configs) != len(inputs) or len(input_dtypes) != len(inputs):
        raise ValueError(f"Expected {len(inputs)} inputs for {kind}")
    if any(np.dtype(dtype) != np.float32 for dtype in (*input_dtypes, output_dtype)):
        raise NotImplementedError("Image kernels require float32")

    input_shapes = tuple(_shape(config) for config in input_tile_configs)
    if kind == "interpolate":
        expected, parameters, body = _interpolate(input_shapes[0])
    else:
        expected, parameters, body = _window(operation, input_shapes, parallel=parallel)
    if _shape(output_tile_config) != expected:
        raise ValueError(f"Expected {kind} output shape {expected}, got {output_tile_config.shape}")

    kernel_name = create_kernel_name("image", kind, *input_shapes, parameters)
    input_type = c.Type("float").const().pointer().restrict().aligned(MEMORY_ALIGNMENT)
    output_type = c.Type("float").pointer().restrict().aligned(MEMORY_ALIGNMENT)
    arguments = [c.variable(input_type, name) for name in inputs]
    arguments.append(c.variable(output_type, "output"))
    if parallel:
        kernel_name += "_parallel"
        arguments.append(c.variable(c.Type("MosaicPool").pointer(), "pool"))
    function = c.Function(
        return_type=c.Type("void"),
        name=c.Identifier(kernel_name),
        arguments=arguments,
        body=c.block(c.Text(body)),
    ).extern_c()
    includes = [c.Include("math.h"), c.Include("stdint.h")]
    if kind == "convolution":
        includes.extend([c.Include("immintrin.h"), c.Include("memory")])
    return kernel_name, c.Module(includes=includes, members=[function])
