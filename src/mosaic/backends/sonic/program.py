"""Emit a single Sonic model with a compile-time storage layout."""

import math
from pathlib import Path

import codegen as c
from composit.multidigraph import topological_traversal
from composit.numpy.core import Input, get_operands
from mosaic.ctypes import get_ctype_string_from_numpy_dtype
from . import generate_kernel, image, matmul


def _workers(count):
    return f"""
extern "C" MosaicPool* sonic_start(void* arena) noexcept {{
    try {{
        auto pool = std::make_unique<MosaicPool>();
        auto* data = static_cast<unsigned char*>(arena) + program.memory.scratch_offset;
        auto* scratch = new (data) MosaicScratch[{count}];
        pool->start({count}, scratch);
        return pool.release();
    }} catch (...) {{
        return nullptr;
    }}
}}"""


def _source(nodes, edges, options, scratch, workers, statements):
    args = ", ".join(f"{v}ULL" for v in options)
    node_table = ",\n    ".join(nodes)
    edge_table = ", ".join(edges)
    extra = f"{workers or 1} * sizeof(MosaicScratch)" if workers or scratch else "0"
    body = "\n    ".join(statements)
    return f"""
constexpr sonic::arena::graph<{len(nodes)}, {len(edges)}, {args}> program{{
    std::array<sonic::arena::node, {len(nodes)}>{{{{
    {node_table}
    }}}},
    std::array<sonic::arena::edge, {len(edges)}>{{{{{edge_table}}}}},
    {extra}
}};

extern "C" std::size_t sonic_arena_bytes() {{ return program.memory.bytes; }}
extern "C" std::size_t sonic_required_bytes() {{ return program.memory.required_bytes; }}
extern "C" std::size_t sonic_arena_attempts() {{ return program.memory.attempts; }}

extern "C" void* sonic_allocate() noexcept {{
    return ::operator new(program.memory.bytes, std::align_val_t{{64}}, std::nothrow);
}}
extern "C" void sonic_release(void* p) noexcept {{
    ::operator delete(p, std::align_val_t{{64}});
}}
{_workers(workers) if workers else ""}

extern "C" void run_model(void* arena, const void* const* inputs, const void* const* weights,
                          void* const* outputs, void* pool) {{
    auto* data = static_cast<unsigned char*>(arena);
    {body}
}}"""


def generate(graph, outputs, frozen, threads, reuse, options):
    order = list(topological_traversal(graph))
    index = {node: i for i, node in enumerate(order)}
    external = {node: i for i, node in reversed(list(enumerate(outputs)))}
    nodes, edges, calls = [], [], []
    inputs, weights = [], []
    pointers, modules = {}, {}
    direct = set()
    workers = 0
    scratch = set()

    for i, node in enumerate(order):
        attributes = graph.nodes[node]
        operands = list(get_operands(graph, node))
        args = [(graph.nodes[p], k) for p, k in operands]
        edges.extend(f"{{{index[p]}, {i}}}" for p, _ in operands)
        dtype = attributes["dtypes"][0]
        scalar = get_ctype_string_from_numpy_dtype(dtype)
        alias = -1
        element_size = "0"
        if isinstance(attributes["operation"], Input):
            if node in frozen:
                pointers[node] = f"static_cast<const {scalar}*>(weights[{len(weights)}])"
                weights.append(node)
                if "initializer" in attributes:
                    emitter = matmul if "packed_columns" in attributes else image
                    modules[attributes["initializer"]] = emitter.initializer(attributes)
            else:
                pointers[node] = f"static_cast<const {scalar}*>(inputs[{len(inputs)}])"
                inputs.append(node)
        else:
            name, module, parallel, space = generate_kernel(attributes, args, threads)
            if name is None:
                parent = operands[0][0]
                alias = index[parent]
                pointers[node] = pointers[parent]
            else:
                modules[name] = module
                if node in external:
                    direct.add(external[node])
                    pointers[node] = f"static_cast<{scalar}*>(outputs[{external[node]}])"
                else:
                    element_size = f"sizeof({scalar})"
                    pointers[node] = f"reinterpret_cast<{scalar}*>(data + program.memory.offsets[{i}])"
                arguments = [pointers[p] for p, _ in operands] + [pointers[node]]
                if space:
                    scratch.add(space)
                if parallel:
                    workers = threads
                    arguments.append("static_cast<MosaicPool*>(pool)")
                elif space:
                    arguments.append("*new (data + program.memory.scratch_offset) MosaicScratch")
                calls.append(f"{name}({', '.join(arguments)});")
        retain = "true" if not reuse or node in external else "false"
        shape = ", ".join(map(str, attributes["shapes"][0]))
        nodes.append(f"{{{element_size}, {{{shape}}}, {retain}, {alias}}}")

    for i, node in enumerate(outputs):
        # Inputs, reshape views and duplicate outputs retain their original storage.
        if i not in direct:
            dtype = graph.nodes[node]["dtypes"][0]
            count = math.prod(graph.nodes[node]["shapes"][0]) * dtype.itemsize
            calls.append(f"std::memcpy(outputs[{i}], {pointers[node]}, {count});")

    module = c.Module(includes=[c.Include(s) for s in ("sonic/arena.hpp", "new", "cstring", "cstdint")], members=[])
    if workers or scratch:
        workspaces = ",\n    ".join(sorted(scratch))
        module.members.append(c.Text(f"using MosaicScratch = sonic::arena::scratch<{workspaces}>;"))
    if workers:
        runtime = Path(__file__).parents[1] / "x86" / "thread_pool.hpp"
        module.members.append(c.Text(runtime.read_text()))
    for kernel in modules.values():
        module += kernel
    module.members.append(c.Text(_source(nodes, edges, options, scratch, workers, calls)))
    return str(module), inputs, weights, bool(workers)
