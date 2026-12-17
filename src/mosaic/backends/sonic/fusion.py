"""Serialize the Composit graph for Sonic's consteval planner and read back its rewrites."""

from dataclasses import dataclass
from functools import lru_cache
import json
from operator import index
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from composit.introspection import class_name
from composit.multidigraph import MultiDiGraph, topological_traversal
from composit.numpy.core import get_operands
from extensions.sonic import INCLUDE_DIR
from .softmax import Softmax


@dataclass(frozen=True)
class WithBias:
    operation: object
    activation: str | None


@dataclass(frozen=True)
class PointwiseExpression:
    # Each operand indexes a leaf input or an earlier result in this expression.
    steps: tuple


@dataclass(frozen=True)
class Normalization:
    groups: int | None  # None means layer normalization over the final axis.
    channels_first: bool
    silu: bool


def _values(sequence):
    return "{" + ", ".join(str(index(value)) for value in sequence) + "}"


def _metadata(operation, inputs, shape, requested):
    axes = getattr(operation, "axis", None)
    if axes is None:
        axes = ()
    elif not isinstance(axes, tuple):
        axes = (axes,)
    # NumPy's omitted keepdims sentinel is truthy but drops the axis.
    keepdims = getattr(operation, "keepdims", None) is True
    channels_last = bool(getattr(operation, "channels_last", False))
    return (
        f"{{{json.dumps(class_name(operation))}, {_values(inputs)}, {_values(shape)}, {_values(axes)}, "
        f"{int(requested)}, {int(channels_last)}, {int(keepdims)}}}"
    )


@lru_cache(maxsize=16)
def _compile_plan(compiler, metadata):
    # The transient program prints a table already computed by the compiler.
    # No pointers, tensor contents or user-provided node names enter the source.
    source = f"""
#include <sonic/fusion.hpp>
constexpr sonic::fusion::Node graph[] = {{
{metadata}
}};
constexpr auto plan = sonic::fusion::Planner(graph).plan;
int main() {{ plan.print(); }}
"""
    with TemporaryDirectory() as directory:
        executable = Path(directory) / ("plan.exe" if os.name == "nt" else "plan")
        command = [compiler, "-std=c++20", "-x", "c++", "-I", INCLUDE_DIR]
        if os.name == "nt":
            command.append("-static")
        subprocess.run([*command, "-", "-o", executable], input=source, text=True, check=True)
        return subprocess.check_output([executable], text=True)


def _operation(tag, attributes, original):
    """Decode a C++ replacement using the original graph's operation objects."""
    if tag == "softmax":
        return Softmax()
    if tag == "norm":
        groups, channels_first, silu = attributes
        return Normalization(groups or None, bool(channels_first), bool(silu))
    if tag == "bias":
        producer, activation = attributes
        return WithBias(original[producer], None if activation == -1 else class_name(original[activation]))
    if tag == "map":
        steps = []
        for offset in range(0, len(attributes), 3):
            node, left, right = attributes[offset : offset + 3]
            steps.append((class_name(original[node]), (left,) if right == -1 else (left, right)))
        return PointwiseExpression(tuple(steps))
    raise ValueError(f"Unknown Sonic plan record {tag!r}")


def fuse(graph, outputs):
    order = list(topological_traversal(graph))
    position = {node: i for i, node in enumerate(order)}
    original = [graph.nodes[node]["operation"] for node in order]
    inputs = [tuple(position[pred] for pred, _ in get_operands(graph, node)) for node in order]
    metadata = ",\n".join(
        _metadata(original[i], inputs[i], graph.nodes[node]["shapes"][0], node in outputs)
        for i, node in enumerate(order)
    )
    plan = _compile_plan(os.environ.get("CXX", "g++"), metadata) if order else ""
    if not plan:
        return graph

    operations = original.copy()
    for record in plan.splitlines():
        target, tag, *payload = record.split()
        i = int(target)
        if tag == "remove":
            operations[i] = None
            continue
        count, *values = map(int, payload)
        inputs[i] = tuple(values[:count])
        operations[i] = _operation(tag, values[count:], original)

    result = MultiDiGraph()
    for i, node in enumerate(order):
        if operations[i] is None:
            continue
        data = graph.nodes[node].set("operation", operations[i])
        result = result.add_node(node, **data)
        for slot, pred in enumerate(inputs[i]):
            result = result.add_edge(order[pred], node, source_output_index=0, sink_input_index=slot)
    return result
