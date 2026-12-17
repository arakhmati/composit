from typing import Union

import math
import pathlib

import codegen as c
from mosaic.tilelab.layout import DefaultLayout, TransposedLayout

from mosaic.tilelab.tile import AtomicTileConfig, TileConfig
from mosaic.backends.x86.avx import _mm256_load_ps, _mm256_fmadd_ps, float_vector_ops
from mosaic.backends.x86.constants import AVX_SIZE, MEMORY_ALIGNMENT
from mosaic.backends.x86.kernel_name import create_kernel_name

OffsetType = Union[c.Variable, c.Expression]

InputType = c.Type("float").const().pointer().restrict().aligned(MEMORY_ALIGNMENT)
OutputType = c.Type("float").pointer().restrict().aligned(MEMORY_ALIGNMENT)
Vector256Type = c.Type("__m256")


mm256_reduce_add_ps = c.Lambda(""" \
auto _mm256_reduce_add_ps = [](const auto& x) {
    /* ( x3+x7, x2+x6, x1+x5, x0+x4 ) */
    const __m128 x128 = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    /* ( -, -, x1+x3+x5+x7, x0+x2+x4+x6 ) */
    const __m128 x64 = _mm_add_ps(x128, _mm_movehl_ps(x128, x128));
    /* ( -, -, -, x0+x1+x2+x3+x4+x5+x6+x7 ) */
    const __m128 x32 = _mm_add_ss(x64, _mm_shuffle_ps(x64, x64, 0x55));
    /* Conversion to float is a no-op on x86-64 */
    return _mm_cvtss_f32(x32);
};
""")


def _can_block(inputs, output_tile_config):
    a, b = inputs
    contiguous = all(
        isinstance(config, AtomicTileConfig) and isinstance(config.layout, DefaultLayout)
        for config in (a, b, output_tile_config)
    )
    # Keep single-row products, odd output widths and custom tile layouts on
    # the general path. Blocking is useful when rows can share weight loads.
    blocked_width = b.shape[-1] == 2 or b.shape[-1] % AVX_SIZE == 0
    rows = math.prod(a.shape[:-1]) if len(b.shape) == 2 else a.shape[-2]
    return contiguous and rows > 1 and a.shape[-1] > 0 and blocked_width


def should_parallelize(inputs, output):
    a, b = inputs
    if len(a.shape) < 2 or len(b.shape) < 2 or not _can_block(inputs, output):
        return False
    # Two-column QA heads run scalar loops and amortize dispatch sooner.
    minimum = 131_072 if b.shape[-1] == 2 else 1_048_576
    return math.prod(output.shape) * a.shape[-1] >= minimum


def generate_module(
    input_tile_configs,
    output_tile_config,
    input_dtypes,
    output_dtype,
    *,
    use_avx_manually: bool,
    enable_tracy: bool = False,
    parallel: bool = False,
):
    a, b = input_tile_configs
    if len(a.shape) < 2 or len(b.shape) < 2 or a.shape[-1] != b.shape[-2]:
        raise ValueError(f"Incompatible matrix dimensions: {a.shape} @ {b.shape}")
    if output_tile_config.shape != a.shape[:-1] + b.shape[-1:]:
        raise ValueError("Mosaic matmul requires the output batch dimensions to match the left operand")

    kernel_name = create_kernel_name(
        pathlib.Path(__file__).stem,
        input_tile_configs[0],
        input_tile_configs[1],
        use_avx_manually,
    )

    input_a_var = c.variable(InputType, "input_a_var")
    input_b_var = c.variable(InputType, "input_b_var")
    output_var = c.variable(OutputType, "output_var")
    arguments = [input_a_var, input_b_var, output_var]
    if parallel:
        kernel_name += "_parallel"
        arguments.append(c.variable(c.Type("MosaicPool").pointer(), "pool"))

    if use_avx_manually and not enable_tracy and _can_block(input_tile_configs, output_tile_config):
        body = _contiguous_body(a.shape, b.shape, parallel=parallel)
    else:
        body = initialize_output(output_tile_config, output_var)
        body += generate_body(
            arguments=[input_a_var, input_b_var, output_var],
            input_a_tile_config=a,
            input_b_tile_config=b,
            offsets=dict(input_a_var=c.literal(0), input_b_var=c.literal(0), output_var=c.literal(0)),
            use_avx_manually=use_avx_manually,
            enable_tracy=enable_tracy,
        )

    includes = [
        c.Include("immintrin.h"),
        c.Include("stdint.h"),
    ]
    if enable_tracy:
        includes.append(c.Include("tracy/Tracy.hpp"))

    module = c.Module(
        includes=includes,
        members=[
            c.Function(
                return_type=c.Type("void"),
                name=c.Identifier(kernel_name),
                arguments=arguments,
                body=body,
            ).extern_c()
        ],
    )
    return kernel_name, module


def initialize_output(output_tile_config, output_var):
    index = c.variable(c.Type("uint32_t"), "index")
    num_iterations = math.prod(output_tile_config.shape)

    value = c.literal(0)
    loop = c.ForLoop(
        c.Declare(index, c.literal(0)),
        index < c.literal(num_iterations),
        c.add_in_place(index, c.literal(1)),
        c.block(c.assign(output_var[index], value)),
    )

    return c.block(loop)


def input_b_is_transposed(tile_config):
    if not isinstance(tile_config.layout, TransposedLayout):
        return False

    order = tuple(tile_config.layout.order)
    contiguous_order = tuple(range(len(order)))
    if order[:-2] == contiguous_order[:-2] and order[-2:] != contiguous_order[-2:]:
        return True
    return False


def _right_batch_index(batch, left_shape, right_shape):
    # The output batch index follows the left operand. A shared weight matrix
    # has no batch stride, whereas attention may use one matrix per batch/head.
    if not right_shape:
        return c.literal(0)
    if left_shape == right_shape:
        return batch
    if len(right_shape) > len(left_shape):
        raise ValueError("Cannot broadcast the right matrix to the left batch dimensions")

    # Right-align the batch axes and skip singleton dimensions.
    index = c.literal(0)
    left_stride = right_stride = 1
    for left, right in zip(reversed(left_shape), reversed(right_shape)):
        if right != 1:
            if right != left:
                raise ValueError(f"Incompatible matmul batch dimensions: {left_shape} and {right_shape}")
            coordinate = (batch % c.literal(left_stride * left)) / c.literal(left_stride)
            index = index + coordinate * c.literal(right_stride)
        left_stride *= left
        right_stride *= right
    return index


def _contiguous_body(a_shape, b_shape, *, parallel=False):
    *batch_shape, m, k = a_shape
    n = b_shape[-1]
    if len(b_shape) == 2:
        # All rows share one weight matrix, even across batch boundaries.
        m *= math.prod(batch_shape)
        batch_shape = []
    batch = c.variable(c.Type("int64_t"), "batch")
    right_batch = _right_batch_index(batch, batch_shape, list(b_shape[:-2]))
    rows = next(size for size in (4, 3, 2, 1) if m % size == 0)
    body = f"\n    constexpr int64_t M = {m}, K = {k}, N = {n}, Rows = {rows};"
    if n != 2:
        # Use wide registers only for complete blocks. BERT projections
        # compute four rows of 64 outputs in 16 vector accumulators.
        wide = m >= 16 and m % 4 == 0 and n % 32 == 0 and k >= 16
        body += float_vector_ops(allow_avx512=wide)
        body += """
#ifdef __AVX512VL__
        constexpr int NarrowVectors = N % 32 == 0 ? 4 : N % 16 == 0 ? 2 : 1;
#else
        constexpr int NarrowVectors = N % 16 == 0 ? 2 : 1;
#endif
        constexpr int Vectors = Lanes == 8 ? NarrowVectors : N % 64 == 0 ? 4 : 2;
        constexpr int Height = Lanes == 16 && Vectors < 4 && M % 8 == 0 ? 8 : Rows;
        constexpr bool Pack = Lanes == 16 && N > 64;"""

    # A worker owns each output for the whole reduction. Partition attention
    # by head, wide projections by weight panel, and narrow outputs by rows.
    batches = math.prod(batch_shape)
    batch_start, batch_stop = 0, batches
    col_start, col_stop = 0, "N"
    row_start, row_stop = 0, "M"
    count = None
    if parallel:
        if batches >= 4:
            count = batches
            batch_start, batch_stop = "begin", "end"
        elif n >= 256:
            count = "N / (Vectors * Lanes)"
            col_start, col_stop = "begin * Vectors * Lanes", "end * Vectors * Lanes"
        else:
            height = "Rows" if n == 2 else "Height"
            count = f"M / {height}"
            row_start, row_stop = f"begin * {height}", f"end * {height}"

    if count is not None:
        body += f"\n    mosaic_parallel_for(pool, {count}, [&](int64_t begin, int64_t end, MosaicScratch&) {{"
    body += f"""
    for (int64_t batch = {batch_start}; batch < {batch_stop}; ++batch) {{
        const float* a = input_a_var + batch * M * K;
        const float* b = input_b_var + {right_batch.value} * K * N;
        float* out = output_var + batch * M * N;"""
    if n == 2:
        # The QA head has just two columns. Accumulate independent rows
        # together without reading a full vector beyond the end of a row.
        body += f"""
        for (int64_t row = {row_start}; row < {row_stop}; row += Rows) {{"""
        body += """
            float sums[Rows][N] = {};
            for (int64_t p = 0; p < K; ++p)
                for (int i = 0; i < Rows; ++i)
                    for (int j = 0; j < N; ++j)
                        sums[i][j] += a[(row + i) * K + p] * b[p * N + j];
            for (int i = 0; i < Rows; ++i)
                for (int j = 0; j < N; ++j)
                    out[(row + i) * N + j] = sums[i][j];
        }"""
    else:
        # Small batches can reuse a deeper weight panel (up to 48 KiB).
        # Read the strided weights once per panel, preserving K order.
        body += f"""
        constexpr int Block = Pack && M <= 256 && K >= 192 ? 192 : 128;
        for (int64_t start = 0; start < K; start += Block) {{
            const int64_t stop = start + Block < K ? start + Block : K;
            for (int64_t col = {col_start}; col < {col_stop}; col += Vectors * Lanes) {{
                Vector panel[Block][Vectors];
                if constexpr (Pack)
                    for (int64_t p = start; p < stop; ++p)
                        for (int j = 0; j < Vectors; ++j)
                            panel[p - start][j] = load(b + p * N + col + j * Lanes);
                for (int64_t row = {row_start}; row < {row_stop}; row += Height) {{"""
        body += """
                    float* dest = out + row * N + col;
                    Vector sums[Height][Vectors] = {};
                    if (start)
                        for (int i = 0; i < Height; ++i)
                            for (int j = 0; j < Vectors; ++j)
                                sums[i][j] = load(dest + i * N + j * Lanes);
                    for (int64_t p = start; p < stop; ++p) {
                        Vector weights[Vectors];
                        for (int j = 0; j < Vectors; ++j)
                            weights[j] = Pack ? panel[p - start][j] : load(b + p * N + col + j * Lanes);
                        for (int i = 0; i < Height; ++i) {
                            const auto value = splat(a[(row + i) * K + p]);
                            for (int j = 0; j < Vectors; ++j)
                                sums[i][j] = fma(value, weights[j], sums[i][j]);
                        }
                    }
                    for (int i = 0; i < Height; ++i)
                        for (int j = 0; j < Vectors; ++j)
                            store(dest + i * N + j * Lanes, sums[i][j]);
                }
            }
        }"""
    body += "\n    }"
    if count is not None:
        body += "\n    });"
    return c.block(c.Text(body))


def generate_body(
    arguments,
    *,
    input_a_tile_config,
    input_b_tile_config,
    offsets,
    use_avx_manually: bool,
    enable_tracy: bool = False,
):
    input_a_var, input_b_var, output_var = arguments

    level_name = input_a_tile_config.level_name

    inner_loop_increment = c.literal(1)
    outer_loop_body_after = c.block()

    b = c.variable(c.Type("uint32_t"), f"{level_name}_b")
    m = c.variable(c.Type("uint32_t"), f"{level_name}_m")
    n = c.variable(c.Type("uint32_t"), f"{level_name}_n")
    k = c.variable(c.Type("uint32_t"), f"{level_name}_k")

    *b_sizes, m_size, k_size = input_a_tile_config.num_tiles_per_axis()
    *right_sizes, right_k, n_size = input_b_tile_config.num_tiles_per_axis()
    if k_size != right_k or isinstance(input_a_tile_config, TileConfig) != isinstance(input_b_tile_config, TileConfig):
        raise ValueError("Incompatible matmul tile shapes")
    b_size = math.prod(b_sizes)
    right_batch = _right_batch_index(b, b_sizes, right_sizes)
    right_offset = offsets["input_b_var"] + right_batch * c.literal(
        k_size * n_size * math.prod(input_b_tile_config.tile_shape)
    )

    if isinstance(input_a_tile_config, TileConfig):
        output_tile_volume = math.prod([*input_a_tile_config.tile_shape[:-1], input_b_tile_config.tile_shape[-1]])

        next_a_offset = c.variable(c.Type("uint32_t"), f"{level_name}_next_a_offset")
        next_b_offset = c.variable(c.Type("uint32_t"), f"{level_name}_next_b_offset")
        next_output_offset = c.variable(c.Type("uint32_t"), f"{level_name}_next_output_offset")

        declare_next_a_offset = next_a_offset << (
            offsets["input_a_var"]
            + (b * c.literal(m_size) * c.literal(k_size) * c.literal(math.prod(input_a_tile_config.tile_shape)))
            + ((m * c.literal(k_size) + k) * c.literal(math.prod(input_a_tile_config.tile_shape)))
        )
        declare_next_output_offset = next_output_offset << (
            offsets["output_var"]
            + (b * c.literal(m_size) * c.literal(n_size) * c.literal(output_tile_volume))
            + ((m * c.literal(n_size) + n) * c.literal(output_tile_volume))
        )

        if input_b_is_transposed(input_b_tile_config):
            declare_next_b_offset = next_b_offset << (
                right_offset + ((n * c.literal(k_size) + k) * c.literal(math.prod(input_b_tile_config.tile_shape)))
            )
            inner_loop_index = k
            inner_loop_size = c.literal(k_size)
            outer_loop_index = n
            outer_loop_size = c.literal(n_size)

            inner_loop_body = c.block(declare_next_a_offset, declare_next_b_offset)
            outer_loop_body_before = c.block(declare_next_output_offset)
        else:
            declare_next_b_offset = next_b_offset << (
                right_offset + ((k * c.literal(n_size) + n) * c.literal(math.prod(input_b_tile_config.tile_shape)))
            )
            inner_loop_index = n
            inner_loop_size = c.literal(n_size)
            outer_loop_index = k
            outer_loop_size = c.literal(k_size)

            inner_loop_body = c.block(declare_next_b_offset, declare_next_output_offset)
            outer_loop_body_before = c.block(declare_next_a_offset)

        inner_loop_body += generate_body(
            arguments=arguments,
            input_a_tile_config=input_a_tile_config.next_level_tile_config,
            input_b_tile_config=input_b_tile_config.next_level_tile_config,
            offsets=dict(input_a_var=next_a_offset, input_b_var=next_b_offset, output_var=next_output_offset),
            use_avx_manually=use_avx_manually,
        )

    else:
        if input_b_is_transposed(input_b_tile_config):
            inner_loop_index = k
            inner_loop_size = c.literal(k_size)
            outer_loop_index = n
            outer_loop_size = c.literal(n_size)

            # Aligned loads need complete vectors on every row of both operands.
            if use_avx_manually and k_size % AVX_SIZE == 0:
                inner_loop_increment = c.literal(AVX_SIZE)

                input_a_vector = c.variable(Vector256Type, "input_a_vector")
                input_b_vector = c.variable(Vector256Type, "input_b_vector")
                output_vector = c.variable(Vector256Type, "output_vector")

                outer_loop_body_before = c.block(
                    output_vector << c.invoke(c.Identifier("_mm256_setzero_ps")),
                )

                inner_loop_body = c.block(
                    input_a_vector
                    << _mm256_load_ps(
                        input_a_var
                        + offsets["input_a_var"]
                        + b * c.literal(m_size) * c.literal(k_size)
                        + m * c.literal(k_size)
                        + k
                    ),
                    input_b_vector << _mm256_load_ps(input_b_var + right_offset + n * c.literal(k_size) + k),
                    c.assign(
                        output_vector,
                        _mm256_fmadd_ps(
                            input_a_vector,
                            input_b_vector,
                            output_vector,
                        ),
                    ),
                )

                outer_loop_body_after = c.block(
                    mm256_reduce_add_ps,
                    c.Statement(
                        c.add_in_place(
                            output_var[
                                offsets["output_var"]
                                + b * c.literal(m_size) * c.literal(n_size)
                                + m * c.literal(n_size)
                                + n
                            ],
                            c.invoke(c.Identifier("_mm256_reduce_add_ps"), output_vector),
                        )
                    ),
                )

            else:
                a_index = c.variable(c.Type("uint32_t"), "a_index")
                b_index = c.variable(c.Type("uint32_t"), "b_index")
                output_index = c.variable(c.Type("uint32_t"), "output_index")

                declare_a_index = a_index << (
                    offsets["input_a_var"] + (b * c.literal(m_size) * c.literal(k_size)) + (m * c.literal(k_size) + k)
                )
                declare_b_index = b_index << (right_offset + (n * c.literal(k_size) + k))
                declare_output_index = output_index << (
                    offsets["output_var"] + (b * c.literal(m_size) * c.literal(n_size)) + (m * c.literal(n_size) + n)
                )
                inner_loop_body = c.block(
                    declare_a_index,
                    declare_b_index,
                    c.Statement(
                        c.add_in_place(
                            output_var[output_index],
                            input_a_var[a_index] * input_b_var[b_index],
                        )
                    ),
                )
                outer_loop_body_before = c.block(declare_output_index)

        else:
            inner_loop_index = n
            inner_loop_size = c.literal(n_size)
            outer_loop_index = k
            outer_loop_size = c.literal(k_size)

            a_index = c.variable(c.Type("uint32_t"), "a_index")
            b_index = c.variable(c.Type("uint32_t"), "b_index")
            output_index = c.variable(c.Type("uint32_t"), "output_index")

            declare_a_index = a_index << (
                offsets["input_a_var"] + (b * c.literal(m_size) * c.literal(k_size)) + (m * c.literal(k_size) + k)
            )
            declare_b_index = b_index << (right_offset + (k * c.literal(n_size) + n))
            declare_output_index = output_index << (
                offsets["output_var"] + (b * c.literal(m_size) * c.literal(n_size)) + (m * c.literal(n_size) + n)
            )

            inner_loop_body = c.block(
                declare_b_index,
                declare_output_index,
                c.Statement(
                    c.add_in_place(
                        output_var[output_index],
                        input_a_var[a_index] * input_b_var[b_index],
                    )
                ),
            )
            outer_loop_body_before = c.block(declare_a_index)

    inner_loop = c.ForLoop(
        c.Declare(inner_loop_index, c.literal(0)),
        inner_loop_index < c.literal(inner_loop_size),
        c.add_in_place(inner_loop_index, inner_loop_increment),
        inner_loop_body,
    )

    outer_loop = c.ForLoop(
        c.Declare(outer_loop_index, c.literal(0)),
        outer_loop_index < c.literal(outer_loop_size),
        c.add_in_place(outer_loop_index, c.literal(1)),
        outer_loop_body_before + c.block(inner_loop) + outer_loop_body_after,
    )

    m_loop_body = [outer_loop]
    if level_name == "l1_cache" and enable_tracy:
        mark_m_loop_zone = c.Statement(c.Text('ZoneScopedNS("l1_cache_m_loop", 4)'))
        m_loop_body.insert(0, mark_m_loop_zone)

    m_loop = c.ForLoop(
        c.Declare(m, c.literal(0)),
        m < c.literal(m_size),
        c.add_in_place(m, c.literal(1)),
        c.block(*m_loop_body),
    )

    b_loop_body = [m_loop]
    if level_name == "l1_cache" and enable_tracy:
        mark_b_loop_zone = c.Statement(c.Text('ZoneScopedNS("l1_cache_b_loop", 4)'))
        b_loop_body.insert(0, mark_b_loop_zone)

    b_loop = c.ForLoop(
        c.Declare(b, c.literal(0)),
        b < c.literal(b_size),
        c.add_in_place(b, c.literal(1)),
        c.block(*b_loop_body),
    )

    main_block = [b_loop]

    if enable_tracy:
        mark_frame = c.Statement(c.Text("FrameMark"))
        main_block.append(mark_frame)

    return c.block(*main_block)
