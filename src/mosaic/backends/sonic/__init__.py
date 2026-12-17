"""Lower whole Composit graphs to Sonic CPU tensor templates."""

from hashlib import blake2s
import math

import numpy as np

import codegen as c
from composit.introspection import class_name
from composit.numpy.core import get_operands
from mosaic.ctypes import get_ctype_string_from_numpy_dtype
from . import matmul, pointwise, reduction
from .fusion import Normalization, PointwiseExpression, WithBias
from .softmax import Softmax

_IMAGE = {"convolution", "pool", "interpolate"}
_REDUCTION = {"embedding", "sum", "mean", "max"}
_SUPPORTED = _IMAGE | _REDUCTION | pointwise.UNARY | pointwise.BINARY | {"Input", "reshape", "transpose", "matmul"}


def validate_graph(graph, input_var_to_scheme):
    """Check the entire graph before allocating storage or invoking the compiler."""
    if input_var_to_scheme:
        raise NotImplementedError("Sonic requires contiguous tensors without custom tile schemes")
    for node, data in graph.nodes(data=True):
        op = data["operation"]
        kind = class_name(op)
        if kind not in _SUPPORTED:
            raise NotImplementedError(f"Sonic does not support {kind}")
        if kind == "reshape" and op.order != "C":
            raise NotImplementedError("Sonic reshape requires C order")
        if kind in {"sum", "mean", "max"}:
            if getattr(op, "initial", np._NoValue) is not np._NoValue or op.where is not np._NoValue:
                raise NotImplementedError("Sonic reductions do not support initial or where")
        if 0 in data["shapes"][0]:
            raise NotImplementedError("Sonic requires non-empty tensors")
        dtype = data["dtypes"][0]
        operands = [graph.nodes[pred]["dtypes"][i] for pred, i in get_operands(graph, node)]
        if kind in {"Input", "reshape"} and dtype == np.int64:
            continue
        if kind == "embedding":
            if operands != [np.dtype("int64"), np.dtype("float32")] or dtype != np.float32:
                raise NotImplementedError("Sonic embedding requires int64 indices and float32 weights")
        elif dtype != np.float32 or any(t != np.float32 for t in operands):
            raise NotImplementedError(f"Sonic requires float32 tensors for {kind}")


def _transpose(shape, axes):
    rank = len(shape)
    if not rank:
        raise NotImplementedError("Sonic transpose requires at least one axis")
    axes = reversed(range(rank)) if axes is None else axes
    permutation = ", ".join(str(axis % rank) for axis in axes)
    dimensions = ", ".join(map(str, shape))
    return f"""
    using namespace sonic::lazy_computation;
    auto a = as_lazy_computation<float, sonic::shape::shape_t<{dimensions}>>(input0);
    evaluate_to(transpose<order_t<{permutation}>>(a), output);"""


def generate_kernel(attributes, inputs, num_threads):
    operation = attributes["operation"]
    bias = isinstance(operation, WithBias)
    activation = None
    if bias:
        activation = operation.activation
        operation = operation.operation
    kind = class_name(operation)
    if kind in {"Input", "reshape"}:
        # The compile-time layout aliases reshapes to their input.
        return None, None, False, 0

    shapes = [tuple(data["shapes"][index]) for data, index in inputs]
    output = tuple(attributes["shapes"][0])
    parallel = False
    scratch = 0
    includes = [c.Include("algorithm"), c.Include("cstdint"), c.Include("sonic/lazy_computation.hpp")]
    if kind == "matmul":
        rows = math.prod(output[:-1])
        parallel = num_threads > 1 and rows > 1 and math.prod(output) * shapes[0][-1] >= 1_048_576
        includes.append(c.Include("sonic/projection.hpp"))
        packed = "packed_columns" in inputs[1][0]
        body = matmul.body(*shapes[:2], output, parallel=parallel, bias=bias, activation=activation, packed=packed)
        if not packed:
            scratch = matmul.scratch_bytes(shapes, parallel=parallel)
    elif isinstance(operation, (Normalization, Softmax)):
        if isinstance(operation, Normalization):
            from . import normalization as emitter
        else:
            from . import softmax as emitter

        parallel = num_threads > 1 and math.prod(output) >= 65_536 and math.prod(output[:-1]) > 1
        includes.append(c.Include(f"sonic/{kind.lower()}.hpp"))
        body = emitter.body(operation, shapes, output, parallel=parallel)
    elif kind == "transpose":
        body = _transpose(shapes[0], operation.axes)
    elif kind in _IMAGE:
        from . import image

        includes.append(c.Include("sonic/image.hpp"))
        if kind == "convolution" and num_threads > 1:
            parallel = math.prod(output) * math.prod(shapes[1][1:]) >= 4_194_304
        if kind == "convolution" and "initializer" in inputs[1][0]:
            includes.append(c.Include("sonic/winograd.hpp"))
            body, scratch = image.winograd(shapes, output, parallel=parallel, bias=bias)
        else:
            if kind == "convolution":
                scratch = image.scratch_bytes(shapes)
            body = image.body(kind, operation, shapes, output, parallel=parallel, bias=bias)
    elif kind in _REDUCTION:
        includes.append(c.Include("sonic/reduction.hpp"))
        body = reduction.body(kind, operation, shapes, output)
    else:
        includes.append(c.Include("sonic/pointwise.hpp"))
        if isinstance(operation, PointwiseExpression):
            body = pointwise.fused_body(shapes, output, operation.steps)
        else:
            body = pointwise.body(kind, shapes, output)

    # Equal shapes can have different permutations, strides, padding or reduction axes.
    signature = blake2s(body.encode(), digest_size=12).hexdigest()
    name = f"sonic_{kind}_{signature}"
    arguments = []
    for i, (data, index) in enumerate(inputs):
        dtype = get_ctype_string_from_numpy_dtype(data["dtypes"][index])
        arguments.append(c.variable(c.Type(dtype).const().pointer(), f"input{i}"))
    arguments.append(c.variable(c.Type("float").pointer(), "output"))
    if parallel:
        arguments.append(c.variable(c.Type("MosaicPool").pointer(), "pool"))
    elif scratch:
        arguments.append(c.variable(c.Type("MosaicScratch").reference(), "scratch"))
    function = c.Function(c.Type("void"), c.Identifier(name), arguments, c.block(c.Text(body))).static()
    return name, c.Module(includes=includes, members=[function]), parallel, scratch
