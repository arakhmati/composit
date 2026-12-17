"""Lower contiguous FP32 pointwise operations to Sonic lazy expressions."""

import math

import numpy as np

UNARY = {"abs", "exp", "sqrt", "relu", "silu", "gelu"}
BINARY = {"add", "subtract", "multiply", "divide"}


def _shape(dimensions):
    return f"shape_t<{', '.join(map(str, dimensions))}>"


def _validate(kind, shapes, output):
    if kind not in UNARY | BINARY:
        raise NotImplementedError(f"Sonic does not support pointwise operation {kind}")
    if len(shapes) != (1 if kind in UNARY else 2) or np.broadcast_shapes(*shapes) != output:
        raise ValueError(f"Incompatible {kind} shapes {shapes} for output {output}")


def _inputs(shapes, output):
    # Flatten contiguous inputs and scalars, including rank-zero outputs.
    if all(shape == output or math.prod(shape) == 1 for shape in shapes):
        shapes = [(math.prod(shape),) for shape in shapes]
        output = (math.prod(output),)
    else:
        shapes = [(1,) * (len(output) - len(shape)) + shape for shape in shapes]

    lines = ["using namespace sonic::lazy_computation;", "using sonic::shape::shape_t;"]
    for i, shape in enumerate(shapes):
        lines.append(f"auto x{i} = as_lazy_computation<float, {_shape(shape)}>(input{i});")
    return lines, shapes, output


def _evaluate(lines, expression, output):
    vectorize = output[-1] % 8 == 0
    vector = "<sonic::tensor::vector8_float32>" if vectorize else ""
    lines.append(f"evaluate_to{vector}({expression}, output);")
    return "\n    ".join(lines)


def body(kind, shapes, output):
    _validate(kind, shapes, output)
    lines, shapes, output = _inputs(shapes, output)
    if kind in {"abs", "sqrt"}:
        expression = f"sonic::lazy_computation::{kind}(x0)"
    elif kind in {"exp", "silu", "gelu"}:
        op = f"[](auto x) {{ return sonic::pointwise::{kind}(x); }}"
        expression = f"sonic::pointwise::map<{_shape(output)}>({op}, x0)"
    elif kind == "add" and shapes[0] == shapes[1]:
        expression = "x0 + x1"
    else:
        args = "x0" if kind in UNARY else "x0, x1"
        expression = f"sonic::pointwise::map<{_shape(output)}>(sonic::pointwise::{kind}, {args})"
    return _evaluate(lines, expression, output)


def fused_body(shapes, output, steps):
    """Evaluate a pointwise DAG in one pass, naming shared values once per element or vector."""
    lines, _, result_shape = _inputs(shapes, output)
    parameters = ", ".join(f"auto v{i}" for i in range(len(shapes)))
    lines.append(f"const auto fused = []({parameters}) {{")
    values = list(shapes)
    for kind, operands in steps:
        _validate(kind, [values[i] for i in operands], output)
        args = ", ".join(f"v{i}" for i in operands)
        lines.append(f"    const auto v{len(values)} = sonic::pointwise::{kind}({args});")
        values.append(output)
    lines.append(f"    return v{len(values) - 1};")
    lines.append("};")
    inputs = ", ".join(f"x{i}" for i in range(len(shapes)))
    expression = f"sonic::pointwise::map<{_shape(result_shape)}>(fused, {inputs})"
    return _evaluate(lines, expression, result_shape)
