"""Lower affine normalizations to Sonic's contiguous row and image kernels."""

from math import prod


def body(operation, shapes, output, parallel=False):
    source, scale, bias, epsilon = shapes
    if source != output or scale != bias or epsilon:
        raise ValueError("Invalid normalization input shapes")
    silu = str(operation.silu).lower()
    if operation.groups is not None and not operation.channels_first:
        pixels = prod(source[1:-1])
        kernel = f"group_norm<{source[0]}, {pixels}, {source[-1]}, {operation.groups}, {silu}>"
    else:
        # LayerNorm and channels-first GroupNorm reduce contiguous rows.
        if operation.channels_first:
            groups = operation.groups
            rows = source[0] * groups
            channels, spatial = source[1] // groups, prod(source[2:])
        else:
            groups = spatial = 1
            rows, channels = prod(source[:-1]), source[-1]
        kernel = f"row_norm<{rows}, {groups}, {channels}, {spatial}, {silu}>"
    dispatch = "fn(0, count);"
    if parallel:
        dispatch = """
        mosaic_parallel_for(pool, count, [&](int64_t begin, int64_t end, MosaicScratch&) {
            fn(begin, end);
        });"""
    return f"""
    const auto dispatch = [&](int64_t count, const auto& fn) {{ {dispatch} }};
    sonic::normalization::{kernel}(input0, input1, input2, *input3, output, dispatch);"""
