import ctypes
from functools import cache
import math
import pathlib
import sys

import codegen as c

from mosaic.tilelab.tile import AtomicTileConfig, TileConfig
from mosaic.backends.x86.constants import MEMORY_ALIGNMENT
from mosaic.backends.x86.kernel_name import create_kernel_name

InputType = c.Type("float").const().pointer().restrict().aligned(MEMORY_ALIGNMENT)
OutputType = c.Type("float").pointer().restrict().aligned(MEMORY_ALIGNMENT)

operation_to_c_function = {
    "exp": "expf",
    "sqrt": "checked_sqrt",
    "gelu": "geluf",
    "relu": "reluf",
    "silu": "siluf",
}


@cache
def _has_vector_erff():
    # glibc 2.35+ exports this x86-64 AVX2 entry point through libm.
    # Check the symbol because some builds omit the optional vector library.
    if sys.platform != "linux":
        return False
    try:
        return hasattr(ctypes.CDLL("libmvec.so.1"), "_ZGVdN8v_erff")
    except OSError:
        return False


def _vector_gelu(count):
    return c.block(c.Text(f"""
    constexpr uint64_t count = {count};
    const __m256 inv_sqrt2 = _mm256_set1_ps(1.0f / sqrtf(2.0f));
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    uint64_t i = 0;
    for (; i + 8 <= count; i += 8) {{
        const __m256 x = _mm256_loadu_ps(input_var + i);
        const __m256 erf = _ZGVdN8v_erff(_mm256_mul_ps(x, inv_sqrt2));
        const __m256 cdf = _mm256_mul_ps(half, _mm256_add_ps(one, erf));
        _mm256_storeu_ps(output_var + i, _mm256_mul_ps(x, cdf));
    }}
    for (; i < count; ++i) {{
        const float x = input_var[i];
        output_var[i] = x * (0.5f * (1.0f + erff(x / sqrtf(2.0f))));
    }}"""))


def generate_module(input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation):
    input_tile_config, *_ = input_tile_configs
    kernel_name = create_kernel_name(
        pathlib.Path(__file__).stem,
        input_tile_config,
        operation,
    )

    input_var = c.variable(InputType, "input_var")
    output_var = c.variable(OutputType, "output_var")

    arguments = [input_var, output_var]
    module = c.Module(includes=[c.Include("math.h"), c.Include("stdint.h")], members=[])
    count = math.prod(input_tile_config.shape)
    if operation == "gelu" and isinstance(input_tile_config, AtomicTileConfig) and count >= 8 and _has_vector_erff():
        module.includes.append(c.Include("immintrin.h"))
        module.members.append(c.Text('extern "C" __m256 _ZGVdN8v_erff(__m256);'))
        body = _vector_gelu(count)
    else:
        body = generate_body(arguments, input_tile_config=input_tile_config, operation=operation)
    module.members.append(c.Function(c.Type("void"), c.Identifier(kernel_name), arguments, body).extern_c())
    return kernel_name, module


def generate_body(arguments, *, input_tile_config, operation):
    lambdas = []
    if operation == "gelu":
        lambdas = [
            c.Lambda("auto cdf = [](float input) { return 0.5f * (1.0f + erff(input / sqrtf(2.0f))); };"),
            c.Lambda("auto geluf = [&cdf](float input) { return input * cdf(input); };"),
        ]
    elif operation == "sqrt":
        # Keep negative roots as NaN and allow vectorized square roots without fast-math.
        lambdas = [c.Lambda("auto checked_sqrt = [](float input) { return input >= 0.0f ? sqrtf(input) : NAN; };")]
    elif operation == "relu":
        lambdas = [c.Lambda("auto reluf = [](float input) { return input < 0.0f ? 0.0f : input; };")]
    elif operation == "silu":
        lambdas = [c.Lambda("auto siluf = [](float input) { return input / (1.0f + expf(-input)); };")]

    body = c.block(*lambdas)
    body += generate_loops(
        arguments, input_tile_config=input_tile_config, operation=operation, offsets=dict(input=c.literal(0))
    )
    return body


def compute_index(offset, indices):
    return sum(indices, offset)


def compute_offset(sequence, axis, offset):
    return math.prod(sequence[axis:]) * offset


def generate_loops(arguments, *, input_tile_config, operation, offsets):
    level_name = input_tile_config.level_name

    num_tiles_per_axis = tuple(num_tiles for num_tiles in input_tile_config.num_tiles_per_axis())
    indices = [
        c.variable(c.Type("uint32_t"), f"{level_name}_index_{axis}") for axis, _ in enumerate(num_tiles_per_axis)
    ]
    tile_volume = math.prod(input_tile_config.tile_shape)

    index = c.variable(c.Type("uint32_t"), f"{level_name}_index")
    declare_index = index << (compute_index(offsets["input"], indices))

    loop_body = c.block(declare_index)
    if isinstance(input_tile_config, TileConfig):
        loop_body += generate_loops(
            arguments,
            input_tile_config=input_tile_config.next_level_tile_config,
            operation=operation,
            offsets=dict(input=index),
        )
    else:
        input_var, output_var = arguments
        computation = c.assign(output_var[index], c.invoke(operation_to_c_function[operation], input_var[index]))
        loop_body += c.block(computation)

    for reversed_axis, (index, num_iterations) in enumerate(zip(reversed(indices), reversed(num_tiles_per_axis))):
        axis = len(indices) - reversed_axis - 1
        increment = compute_offset(num_tiles_per_axis, axis + 1, tile_volume)
        limit = compute_offset(num_tiles_per_axis, axis, tile_volume)

        loop = c.ForLoop(
            c.Declare(index, c.literal(0)),
            index < c.literal(limit),
            c.add_in_place(index, c.literal(increment)),
            loop_body,
        )
        loop_body = c.block(loop)

    return loop_body
