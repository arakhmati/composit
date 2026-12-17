"""Lower contiguous NHWC images and OHWI filters to Sonic tensor operations."""

from math import prod
from operator import index

import numpy as np


def scratch_bytes(shapes):
    # One panel holds at most 16 OHWI filters, including alignment padding.
    return 16 * prod(shapes[1][1:]) * np.dtype(np.float32).itemsize


def _pair(values, minimum):
    if values is None:
        return minimum, minimum
    pair = tuple(map(index, values))
    if len(pair) != 2 or min(pair) < minimum:
        raise ValueError(f"Expected two dimensions >= {minimum}, got {pair}")
    return pair


def body(kind, operation, shapes, output, *, parallel=False, bias=False):
    if bias:
        if kind != "convolution" or len(shapes) != 3 or shapes[2] not in ((output[-1],), (1, 1, 1, output[-1])):
            raise ValueError("Sonic convolution bias must contain one value per output channel")
        shapes = shapes[:2]
    if not operation.channels_last or any(len(shape) != 4 for shape in shapes):
        raise NotImplementedError("Sonic image operations require rank-4 NHWC inputs")
    n, h, w, channels = map(index, shapes[0])
    if kind == "interpolate":
        if output != (n, 2 * h, 2 * w, channels):
            raise ValueError("Sonic nearest interpolation requires 2x spatial dimensions")
        return f"sonic::image::nearest_2x<{n}, {h}, {w}, {channels}>(input0, output);"

    if kind == "convolution":
        out_channels, kh, kw, in_channels = map(index, shapes[1])
        if in_channels != channels:
            raise ValueError("Convolution filter channels must match the input")
    elif kind == "pool" and operation.pool_function is np.max:
        out_channels = channels
        kh, kw = _pair(operation.kernel_size, 1)
    else:
        raise NotImplementedError("Sonic supports only max pooling for 2D images")

    sh, sw = _pair(getattr(operation, "strides", None), 1)
    ph, pw = _pair(getattr(operation, "padding", None), 0)
    oh = (h + 2 * ph - kh) // sh + 1
    ow = (w + 2 * pw - kw) // sw + 1
    if output != (n, oh, ow, out_channels):
        raise ValueError(f"Unexpected Sonic {kind} output shape {output}")
    window = f"sonic::image::window<{n}, {h}, {w}, {channels}, {kh}, {kw}, {sh}, {sw}, {ph}, {pw}>"
    if kind == "pool":
        return f"{window}::max_pool(input0, output);"
    types = f"""
    using Window = {window};
    using Panel = Window::filter_panel<{out_channels}>;"""
    function = f"Window::convolution<{out_channels}, {'true' if bias else 'false'}>"
    bias_arg = ", input2" if bias else ""
    if parallel:
        return types + f"""
    mosaic_parallel_for(pool, {n * oh}, [=](int64_t begin, int64_t end, MosaicScratch& scratch) {{
        static_assert(sizeof(Panel) <= sizeof(scratch.data));
        auto* panel = new (scratch.data) Panel;
        {function}(input0, input1, output, begin, end, *panel{bias_arg});
    }});"""
    return types + f"""
    auto panel = std::make_unique_for_overwrite<Panel>();
    {function}(input0, input1, output, 0, {n * oh}, *panel{bias_arg});"""
