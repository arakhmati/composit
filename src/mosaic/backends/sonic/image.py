"""Validate NHWC image operations and prepare frozen OHWI filters for Sonic."""

from operator import index

import numpy as np


def _pair(values, minimum):
    if values is None:
        return minimum, minimum
    pair = tuple(map(index, values))
    if len(pair) != 2 or min(pair) < minimum:
        raise ValueError(f"Expected two dimensions >= {minimum}, got {pair}")
    return pair


def metadata(kind, operation, shapes, output):
    """Return kernel size, strides and padding for the C++ graph node."""
    if not operation.channels_last or any(len(shape) != 4 for shape in shapes):
        raise NotImplementedError("Sonic image operations require rank-4 NHWC inputs")
    n, h, w, channels = map(index, shapes[0])
    if kind == "interpolate":
        if output != (n, 2 * h, 2 * w, channels):
            raise ValueError("Sonic nearest interpolation requires 2x spatial dimensions")
        return ()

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
    return kh, kw, sh, sw, ph, pw


def mark_frozen_filters(graph, frozen, outputs):
    """Only change layout when every consumer uses the same transform."""
    from composit.introspection import class_name
    from composit.numpy.core import get_operands

    def convolution_only(weight, node):
        attributes = graph.nodes[node]
        op = attributes["operation"]
        if class_name(op) != "convolution" or not op.channels_last:
            return False
        operands = tuple(n for n, _ in get_operands(graph, node))
        return operands[1] == weight and operands.count(weight) == 1

    def winograd(node, channels):
        attributes = graph.nodes[node]
        op = attributes["operation"]
        if _pair(getattr(op, "strides", None), 1) != (1, 1) or _pair(getattr(op, "padding", None), 0) != (1, 1):
            return False
        n, h, w, oc = attributes["shapes"][0]
        # The specialized kernel uses 32-bit indices for the image offsets.
        return h * w >= 4096 and h % 2 == w % 2 == 0 and n * h * w * max(channels, oc) < 2**31

    def small_image(node):
        _, h, w, _ = graph.nodes[node]["shapes"][0]
        return h * w < 4096

    for node in frozen - outputs:
        if node not in graph:
            continue
        shape = graph.nodes[node]["shapes"][0]
        if len(shape) != 4:
            continue
        oc, kh, kw, channels = shape
        consumers = graph.succ[node]
        if not consumers or not all(convolution_only(node, consumer) for consumer in consumers):
            continue
        transformable = kh == kw == 3 and channels % 128 == oc % 128 == 0 and max(channels, oc) <= 512
        if transformable and all(winograd(c, channels) for c in consumers):
            graph = graph.add_node(
                node,
                packing="winograd",
                storage_shape=(16, oc, channels),
                initializer=f"sonic_winograd_{channels}_{oc}",
            )
        elif oc % 8 == 0 and (kh == kw == 1 or all(map(small_image, consumers))):
            # Large spatial kernels can require a different tile width.
            graph = graph.add_node(node, packing="panels", initializer=f"sonic_filter_{oc}_{kh * kw * channels}")
    return graph


def initializer(attributes):
    import codegen as c

    oc, kh, kw, channels = attributes["shapes"][0]
    name = attributes["initializer"]
    direct = attributes["packing"] == "panels"
    header, dims = ("image", (oc, kh * kw * channels)) if direct else ("winograd", (channels, oc))
    code = f"""
extern "C" void {name}(const float* input, float* output) {{
    sonic::{header}::prepare<{dims[0]}, {dims[1]}>(input, output);
}}"""
    return c.Module(includes=[c.Include(f"sonic/{header}.hpp")], members=[c.Text(code)])
