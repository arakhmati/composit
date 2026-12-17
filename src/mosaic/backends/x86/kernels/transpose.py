import math
import pathlib

import codegen as c

from mosaic.tilelab.layout import DefaultLayout
from mosaic.tilelab.tile import AtomicTileConfig, TileConfig
from mosaic.backends.x86.constants import MEMORY_ALIGNMENT
from mosaic.backends.x86.kernel_name import create_kernel_name

InputType = c.Type("float").const().pointer().restrict().aligned(MEMORY_ALIGNMENT)
OutputType = c.Type("float").pointer().restrict().aligned(MEMORY_ALIGNMENT)


def generate_module(input_tile_configs, output_tile_config, input_dtypes, output_dtype, axes):
    input_tile_config, *_ = input_tile_configs
    kernel_name = create_kernel_name(
        pathlib.Path(__file__).stem,
        input_tile_config,
        axes,
    )
    input_var = c.variable(InputType, "input_var")
    output_var = c.variable(OutputType, "output_var")

    body = None
    if all(
        isinstance(tile, AtomicTileConfig) and isinstance(tile.layout, DefaultLayout)
        for tile in (input_tile_config, output_tile_config)
    ):
        body = _contiguous_swap(input_tile_config.shape, axes)
    includes = [c.Include("stdint.h")]
    arguments = [input_var, output_var]
    if body is None:
        body = generate_body(
            arguments,
            input_tile_config,
            output_tile_config,
            axes,
            offsets=dict(input=c.literal(0), output=c.literal(0)),
        )
    else:
        includes.extend([c.Include("immintrin.h"), c.Include("string.h")])

    function = c.Function(c.Type("void"), c.Identifier(kernel_name), arguments, body).extern_c()
    return kernel_name, c.Module(includes=includes, members=[function])


def transpose_sequence(sequence, axes):
    new_sequence = list(sequence)
    for axis, new_axis in enumerate(axes):
        new_sequence[new_axis] = sequence[axis]
    return tuple(new_sequence)


def compute_offset(offset, indices, num_tiles_per_axis, next_level_volume):
    for axis, index in enumerate(indices):
        offset = offset + index * c.literal(math.prod(num_tiles_per_axis[axis + 1 :]))
    offset = offset * c.literal(next_level_volume)
    return offset


def _contiguous_swap(shape, axes):
    """Collapse adjacent groups of axes: [batch, rows, columns, block] -> [batch, columns, rows, block]."""
    changed = [i for i, axis in enumerate(axes) if axis != i]
    if not changed:
        return None
    start, end = changed[0], changed[-1] + 1
    split = axes[start]
    if tuple(axes[start:end]) != (*range(split, end), *range(start, split)):
        return None
    batches = math.prod(shape[:start])
    rows = math.prod(shape[start:split])
    cols = math.prod(shape[split:end])
    block = math.prod(shape[end:])
    if block == 1 and cols < 8:
        return None  # Keep the sequential read loop for narrow inputs such as RGB pixels.

    return c.block(c.Text(f"""
    constexpr uint64_t rows = {rows}, cols = {cols}, block = {block};
    for (uint64_t b = 0; b < {batches}; ++b) {{
        const float* src = input_var + b * rows * cols * block;
        float* dst = output_var + b * rows * cols * block;
        if constexpr (block > 1 || rows < 8) {{
            // Keep whole attention heads contiguous, and interleave short rows such as RGB planes.
            for (uint64_t j = 0; j < cols; ++j)
                for (uint64_t i = 0; i < rows; ++i)
                    memcpy(dst + (j*rows+i)*block, src + (i*cols+j)*block, block*sizeof(float));
        }} else {{
            for (uint64_t j = 0; j + 8 <= cols; j += 8) {{
                for (uint64_t i = 0; i + 8 <= rows; i += 8) {{
                    // Transpose 8x8 in registers so both reads and writes are contiguous.
                    __m256 data[8], pairs[8], halves[8];
                    for (int r = 0; r < 8; ++r)
                        data[r] = _mm256_loadu_ps(src + (i+r)*cols + j);
                    for (int r = 0; r < 8; r += 2) {{
                        pairs[r]   = _mm256_unpacklo_ps(data[r], data[r+1]);
                        pairs[r+1] = _mm256_unpackhi_ps(data[r], data[r+1]);
                    }}
                    for (int r = 0; r < 8; r += 4) {{
                        for (int p = 0; p < 2; ++p) {{
                            halves[r+2*p]   = _mm256_shuffle_ps(pairs[r+p], pairs[r+p+2], 0x44);
                            halves[r+2*p+1] = _mm256_shuffle_ps(pairs[r+p], pairs[r+p+2], 0xEE);
                        }}
                    }}
                    for (int r = 0; r < 4; ++r) {{
                        _mm256_storeu_ps(dst + (j+r)*rows + i, _mm256_permute2f128_ps(halves[r], halves[r+4], 0x20));
                        _mm256_storeu_ps(dst + (j+r+4)*rows + i, _mm256_permute2f128_ps(halves[r], halves[r+4], 0x31));
                    }}
                }}
            }}
            for (uint64_t i = rows - rows%8; i < rows; ++i)
                for (uint64_t j = 0; j < cols; ++j)
                    dst[j*rows+i] = src[i*cols+j];
            for (uint64_t j = cols - cols%8; j < cols; ++j)
                for (uint64_t i = 0; i < rows - rows%8; ++i)
                    dst[j*rows+i] = src[i*cols+j];
        }}
    }}"""))


def generate_body(arguments, input_tile_config, output_tile_config, axes, offsets):
    input_var, output_var = arguments

    level_name = input_tile_config.level_name

    input_num_tiles_per_axis = input_tile_config.num_tiles_per_axis()
    output_num_tiles_per_axis = output_tile_config.num_tiles_per_axis()

    input_ranges = tuple(num_tiles for num_tiles in input_num_tiles_per_axis)
    output_ranges = tuple(num_tiles for num_tiles in output_num_tiles_per_axis)

    input_indices = [
        c.variable(c.Type("uint32_t"), f"{level_name}_index_input_{axis}") for axis, _ in enumerate(input_ranges)
    ]
    output_indices = [
        c.variable(c.Type("uint32_t"), f"{level_name}_index_output_{axis}") for axis, _ in enumerate(output_ranges)
    ]

    if isinstance(input_tile_config, TileConfig):
        next_input_offset = c.variable(c.Type("uint32_t"), f"{level_name}_next_input_offset")
        next_output_offset = c.variable(c.Type("uint32_t"), f"{level_name}_next_output_offset")

        declare_next_input_offset = next_input_offset << (
            compute_offset(
                offsets["input"], input_indices, input_num_tiles_per_axis, math.prod(input_tile_config.tile_shape)
            )
        )

        declare_next_output_offset = next_output_offset << (
            compute_offset(
                offsets["output"],
                output_indices,
                output_num_tiles_per_axis,
                math.prod(output_tile_config.tile_shape),
            )
        )

        inner_loop_body = c.block(declare_next_input_offset, declare_next_output_offset)
        inner_loop_body += generate_body(
            arguments=arguments,
            input_tile_config=input_tile_config.next_level_tile_config,
            output_tile_config=output_tile_config.next_level_tile_config,
            axes=axes,
            offsets=dict(input=next_input_offset, output=next_output_offset),
        )
    else:
        input_index = c.variable(c.Type("uint32_t"), "input_index")
        output_index = c.variable(c.Type("uint32_t"), "output_index")

        declare_index = input_index << (compute_offset(offsets["input"], input_indices, input_num_tiles_per_axis, 1))
        declare_output_index = output_index << (
            compute_offset(offsets["output"], output_indices, output_num_tiles_per_axis, 1)
        )

        inner_loop_body = c.block(
            declare_index, declare_output_index, c.assign(output_var[output_index], input_var[input_index])
        )

    loop = inner_loop_body
    for input_index, output_index, num_input_iterations in zip(
        reversed(input_indices), reversed(transpose_sequence(output_indices, axes)), reversed(input_ranges)
    ):
        loop = c.ForLoop(
            c.Declare(input_index, c.literal(0)),
            input_index < c.literal(num_input_iterations),
            c.add_in_place(input_index, c.literal(1)),
            loop + c.block(c.Statement(c.add_in_place(output_index, c.literal(1)))),
        )
        declare_output_index = c.block(output_index << (c.literal(0)))
        loop = declare_output_index + c.block(loop)

    return loop
