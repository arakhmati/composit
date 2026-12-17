"""Lower contiguous NHWC images and OHWI filters to Sonic tensor operations."""

from math import prod
from operator import index

import numpy as np


def scratch_bytes(shapes):
    # AVX-512 spatial tiles reuse a group of up to 256 packed OHWI filters.
    oc, kh, kw, channels = shapes[1]
    tiled = kh == kw == 3 and channels % 128 == 0 and oc % 128 == 0
    filters = min(256, oc) if tiled else 32
    return filters * prod(shapes[1][1:]) * np.dtype(np.float32).itemsize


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
    static_assert(sizeof(Panel) <= sizeof(scratch.data));
    auto* panel = new (scratch.data) Panel;
    {function}(input0, input1, output, 0, {n * oh}, *panel{bias_arg});"""


def mark_frozen_filters(graph, frozen, outputs):
    """Only change layout when every consumer uses the same transform."""
    from composit.introspection import class_name
    from composit.numpy.core import get_operands
    from .fusion import WithBias

    def compatible(weight, node):
        attributes = graph.nodes[node]
        op = attributes["operation"]
        if isinstance(op, WithBias):
            op = op.operation
        if class_name(op) != "convolution" or not op.channels_last:
            return False
        operands = tuple(n for n, _ in get_operands(graph, node))
        if operands[1] != weight or operands.count(weight) != 1:
            return False
        if _pair(getattr(op, "strides", None), 1) != (1, 1) or _pair(getattr(op, "padding", None), 0) != (1, 1):
            return False
        n, h, w, oc = attributes["shapes"][0]
        channels = graph.nodes[weight]["shapes"][0][-1]
        # The specialized kernel uses 32-bit indices for the image offsets.
        return h * w >= 4096 and h % 2 == w % 2 == 0 and n * h * w * max(channels, oc) < 2**31

    for node in frozen - outputs:
        if node not in graph:
            continue
        shape = graph.nodes[node]["shapes"][0]
        if len(shape) != 4:
            continue
        oc, kh, kw, channels = shape
        if kh != 3 or kw != 3 or channels % 128 or oc % 128 or max(channels, oc) > 512:
            continue
        consumers = graph.succ[node]
        if consumers and all(compatible(node, consumer) for consumer in consumers):
            graph = graph.add_node(
                node, storage_shape=(16, oc, channels), initializer=f"sonic_winograd_{channels}_{oc}"
            )
    return graph


def initializer(attributes):
    import codegen as c

    oc, _, _, channels = attributes["shapes"][0]
    name = attributes["initializer"]
    code = f"""
extern "C" void {name}(const float* input, float* output) {{
    sonic::winograd::prepare<{channels}, {oc}>(input, output);
}}"""
    return c.Module(includes=[c.Include("sonic/winograd.hpp")], members=[c.Text(code)])


def winograd(shapes, output, *, parallel=False, bias=False):
    n, h, w, channels = shapes[0]
    oc = shapes[1][0]
    if output != (n, h, w, oc) or channels != shapes[1][-1]:
        raise ValueError(f"Incompatible Winograd shapes {shapes} -> {output}")
    code = f"""
    using Kernel = sonic::winograd::convolution<{n}, {h}, {w}, {channels}, {oc}, {str(bias).lower()}>;
    using Workspace = Kernel::workspace;"""
    args = f'input0, input1, {"input2" if bias else "nullptr"}, output'
    # The header verifies this bound for the compiled tile size.
    size = 16 * 96 * (channels + oc) * np.dtype(np.float32).itemsize
    if parallel:
        code += f"""
    mosaic_parallel_for(pool, Kernel::count, [=](int64_t begin, int64_t end, MosaicScratch& scratch) {{
        static_assert(sizeof(Workspace) <= sizeof(scratch.data));
        auto* work = new (scratch.data) Workspace;
        Kernel::run({args}, *work, begin, end);
    }});"""
        return code, size
    return (
        code + f"""
    static_assert(sizeof(Workspace) <= sizeof(scratch.data));
    auto* work = new (scratch.data) Workspace;
    Kernel::run({args}, *work, 0, Kernel::count);""",
        size,
    )
