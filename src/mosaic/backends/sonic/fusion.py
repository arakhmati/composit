"""Identify Sonic expressions before assigning any intermediate buffers."""

from dataclasses import dataclass

from composit.introspection import class_name
from composit.multidigraph import MultiDiGraph, topological_traversal
from composit.numpy.core import get_operands
from . import pointwise


@dataclass(frozen=True)
class WithBias:
    operation: object
    activation: str | None


@dataclass(frozen=True)
class PointwiseExpression:
    # Each operand indexes a leaf input or an earlier result in this expression.
    steps: tuple


def fuse(graph, outputs):
    order = list(topological_traversal(graph))
    position = {node: i for i, node in enumerate(order)}
    operations = {n: graph.nodes[n]["operation"] for n in order}
    inputs = {n: tuple(pred for pred, _ in get_operands(graph, n)) for n in order}
    removed = set()

    def shape(n):
        return graph.nodes[n]["shapes"][0]

    def kind(n):
        return class_name(operations[n])

    def private(n):
        # Repeated operands of the same consumer can share a local value.
        return n not in outputs and len(graph.succ[n]) == 1

    # A projection or convolution can add its bias just before storing each
    # output. Prefer this over including the add in a later pointwise pass.
    for node in order:
        if kind(node) != "add":
            continue
        for producer, bias in (inputs[node], inputs[node][::-1]):
            op = kind(producer)
            if producer == bias or op not in {"matmul", "convolution"} or not private(producer):
                continue
            if op == "convolution" and (not operations[producer].channels_last or len(shape(bias)) not in (1, 4)):
                continue
            if shape(node) != shape(producer) or not shape(bias):
                continue
            if shape(bias)[-1] != shape(node)[-1] or any(d != 1 for d in shape(bias)[:-1]):
                continue
            sink, activation = node, None
            if op == "matmul" and private(node):
                consumer = next(iter(graph.succ[node]))
                if kind(consumer) in {"relu", "gelu"}:
                    sink, activation = consumer, kind(consumer)
                    removed.add(node)
            operations[sink] = WithBias(operations[producer], activation)
            inputs[sink] = (*inputs[producer], bias)
            removed.add(producer)
            break

    # Grow each expression backwards. Broadcasting is allowed at the leaves.
    # Keeping smaller intermediate shapes separate avoids recomputing them
    # for every broadcast element.
    pointwise_ops = pointwise.UNARY | pointwise.BINARY
    for sink in reversed(order):
        if sink in removed or kind(sink) not in pointwise_ops:
            continue
        members = {sink}
        pending = [sink]
        leaves = {}
        while pending:
            for pred in inputs[pending.pop()]:
                if pred in members:
                    continue
                if kind(pred) in pointwise_ops and private(pred) and shape(pred) == shape(sink):
                    members.add(pred)
                    pending.append(pred)
                else:
                    leaves.setdefault(pred, len(leaves))
        if len(members) == 1:
            continue
        indices = dict(leaves)
        steps = []
        for node in sorted(members, key=position.get):
            steps.append((kind(node), tuple(indices[p] for p in inputs[node])))
            indices[node] = len(indices)
        inputs[sink] = tuple(leaves)
        operations[sink] = PointwiseExpression(tuple(steps))
        removed.update(members - {sink})

    if not removed:
        return graph
    result = MultiDiGraph()
    for node in order:
        if node in removed:
            continue
        data = graph.nodes[node].set("operation", operations[node])
        result = result.add_node(node, **data)
        for index, pred in enumerate(inputs[node]):
            result = result.add_edge(pred, node, source_output_index=0, sink_input_index=index)
    return result
