"""Serialize a Composit DAG as a single lazy Sonic model in C++."""

from operator import index
from pathlib import Path

import numpy as np

from composit.introspection import class_name
from composit.multidigraph import topological_traversal
from composit.numpy.core import Input, get_operands
from . import image, matmul, _IMAGE, _POINTWISE


def _values(numbers):
    return "{" + ", ".join(str(index(n)) for n in numbers) + "}"


def _metadata(operation, shapes, output):
    kind = class_name(operation)
    axes = window = ()
    if kind in _IMAGE:
        window = image.metadata(kind, operation, shapes, output)
    elif kind == "matmul":
        matmul.validate(*shapes, output)
    elif kind == "embedding":
        ids, (_, width) = shapes
        if output != (*ids, width):
            raise ValueError("Sonic embedding output must match the IDs and table width")
    elif kind == "transpose":
        rank = len(shapes[0])
        if not rank:
            raise NotImplementedError("Sonic transpose requires at least one axis")
        axes = reversed(range(rank)) if operation.axes is None else (index(axis) % rank for axis in operation.axes)
    elif kind in {"sum", "mean", "max"}:
        rank = len(shapes[0])
        if rank:
            axes = (
                range(rank)
                if operation.axis is None
                else (index(axis) % rank for axis in np.atleast_1d(operation.axis))
            )
    elif kind in _POINTWISE and np.broadcast_shapes(*shapes) != output:
        raise ValueError(f"Incompatible {kind} shapes {shapes} for output {output}")
    return _values(axes), window


def _workers():
    pool = Path(__file__).parents[1] / "x86" / "thread_pool.hpp"
    return pool.read_text() + """
extern "C" MosaicPool* sonic_start() noexcept {
    try {
        auto pool = std::make_unique<MosaicPool>();
        pool->start(Program::workers, false);
        return pool.release();
    } catch (...) {
        return nullptr;
    }
}"""


def expressions(graph, outputs, frozen):
    order = list(topological_traversal(graph))
    position = {node: i for i, node in enumerate(order)}
    external = {node: i for i, node in reversed(list(enumerate(outputs)))}
    nodes, inputs, weights = [], [], []
    initializers = {}

    for node in order:
        attributes = graph.nodes[node]
        op = attributes["operation"]
        operands = list(get_operands(graph, node))
        ids = _values(position[p] for p, _ in operands)
        shapes = [tuple(graph.nodes[p]["shapes"][k]) for p, k in operands]
        shape = tuple(attributes["shapes"][0])
        axes, window = _metadata(op, shapes, shape)
        input_slot = weight_slot = -1
        if isinstance(op, Input):
            if node in frozen:
                weight_slot = len(weights)
                weights.append(node)
                if "initializer" in attributes:
                    emitter = matmul if "packed_columns" in attributes else image
                    initializers[attributes["initializer"]] = str(emitter.initializer(attributes))
            else:
                input_slot = len(inputs)
                inputs.append(node)
        fields = (
            external.get(node, -1),
            bool(getattr(op, "channels_last", False)),
            getattr(op, "keepdims", None) is True,
            input_slot,
            weight_slot,
            attributes["dtypes"][0] == np.int64,
        )
        packing = attributes.get("packing", "plain")
        args = ", ".join([*(str(int(x)) for x in fields), f"Packing::{packing}", *map(str, window)])
        nodes.append(f"{{Op::{class_name(op)}, {ids}, {_values(shape)}, {axes}, {args}}}")

    node_table = ",\n    ".join(nodes)
    results = _values(position[node] for node in outputs)
    return node_table, results, initializers, inputs, weights, order


def generate(graph, outputs, frozen, threads, reuse, fuse, options):
    node_table, results, initializers, inputs, weights, order = expressions(graph, outputs, frozen)
    capacities = ", ".join(f"{value}ULL" for value in options)
    helpers = "\n".join(initializers.values())
    source = f"""
#include <sonic/graph.hpp>

{helpers}
using sonic::graph::Op;
using sonic::graph::Packing;
constexpr sonic::graph::Node expressions[] = {{
    {node_table}
}};
constexpr std::array<int, {len(outputs)}> results{results};
constexpr sonic::graph::model model(expressions, {threads}, {int(fuse)});
using Program = sonic::graph::program<model, {int(reuse)}, {capacities}>;
using MosaicScratch = Program::scratch;
{_workers() if threads > 1 else "using MosaicPool = void;"}

extern "C" std::size_t sonic_arena_bytes() {{ return Program::memory.bytes; }}
extern "C" std::size_t sonic_required_bytes() {{ return Program::memory.required_bytes; }}
extern "C" std::size_t sonic_arena_attempts() {{ return Program::memory.attempts; }}
extern "C" int sonic_workers() {{ return Program::workers; }}
extern "C" const char* const* sonic_plan() {{
    static constexpr auto methods = [] {{
        std::array<const char*, model.size> result{{}};
        for (int i = 0; i < model.size; ++i) result[i] = sonic::graph::name(model.steps[i].method);
        return result;
    }}();
    return methods.data();
}}

extern "C" void* sonic_allocate() noexcept {{
    return ::operator new(Program::memory.bytes, std::align_val_t{{64}}, std::nothrow);
}}
extern "C" void sonic_release(void* p) noexcept {{
    ::operator delete(p, std::align_val_t{{64}});
}}

extern "C" void run_model(void* arena, const void* const* inputs, const void* const* weights,
                          void* const* outputs, void* pool) {{
    const sonic::graph::runtime<Program, MosaicPool> runtime{{
        static_cast<unsigned char*>(arena), inputs, weights, outputs, static_cast<MosaicPool*>(pool)
    }};
    runtime.run<results>();
}}
"""
    return source, inputs, weights, order
