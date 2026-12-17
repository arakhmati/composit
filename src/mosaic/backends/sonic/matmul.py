import math

import codegen as c
from composit.introspection import class_name
from composit.numpy.core import get_operands
from mosaic.backends.matmul import right_batch_index

PANEL_WIDTH = 32


def mark_frozen_panels(graph, frozen, outputs):
    """A single physical layout must serve every use of each frozen weight."""
    from .fusion import WithBias

    def projection_only(weight, consumer):
        operation = graph.nodes[consumer]["operation"]
        if isinstance(operation, WithBias):
            operation = operation.operation
        if class_name(operation) != "matmul":
            return False
        operands = tuple(n for n, _ in get_operands(graph, consumer))
        return operands[1] == weight and operands.count(weight) == 1

    for node in frozen - outputs:
        if node not in graph:
            continue
        shape = graph.nodes[node]["shapes"][0]
        if len(shape) != 2 or shape[0] < 192 or shape[1] < 256 or shape[1] % PANEL_WIDTH:
            continue
        consumers = graph.succ[node]
        if consumers and all(projection_only(node, consumer) for consumer in consumers):
            k, n = shape
            graph = graph.add_node(node, packed_columns=PANEL_WIDTH, initializer=f"sonic_pack_{k}_{n}")
    return graph


def initializer(attributes):
    k, n = attributes["shapes"][0]
    name = attributes["initializer"]
    columns = attributes["packed_columns"]
    code = f"""
extern "C" void {name}(const float* input, float* output) {{
    sonic::projection::prepare<{k}, {n}, {columns}>(input, output);
}}"""
    return c.Module(includes=[c.Include("sonic/projection.hpp")], members=[c.Text(code)])


def _split_columns(left, right):
    # Parallelizing over rows replicates the packed weight panel per worker.
    # Short, wide projections can instead give every column a single owner.
    return len(right) == 2 and 8 <= math.prod(left[:-1]) <= 256 and right[1] >= 256 and right[1] % PANEL_WIDTH == 0


def _rows(left, right, parallel):
    total = math.prod(left[:-1])
    # A block may span batches only when all rows share one weight matrix.
    m = total if math.prod(right[:-2]) == 1 else left[-2]
    rows = m
    if parallel and not _split_columns(left, right):
        rows = next(r for r in (32, 16, 8, 4, 2, 1) if m % r == 0 and (r == 1 or total >= 4 * r))
    return rows, total // rows, m // rows


def _panel_bytes(rows, k, n):
    # One register tile's worth of columns. Reserve for the widest ISA variant.
    if rows < 8 or n < 256 or not 192 <= k <= 4096:
        return 0
    return k * PANEL_WIDTH * 4


def scratch_bytes(shapes, parallel=True):
    left, right = shapes[:2]
    rows, _, _ = _rows(left, right, parallel)
    return _panel_bytes(rows, left[-1], right[-1])


def body(left, right, output, *, parallel=False, bias=False, activation=None, packed=False):
    if len(left) < 2 or len(right) < 2 or left[-1] != right[-2]:
        raise ValueError(f"Incompatible matrix dimensions: {left} @ {right}")
    if output != left[:-1] + right[-1:]:
        raise ValueError("Sonic matmul requires the output batch dimensions to match the left operand")
    if activation not in (None, "relu", "gelu"):
        raise ValueError(f"Unsupported Sonic projection activation {activation!r}")

    batch = c.variable(c.Type("int64_t"), "batch")
    right_batch = right_batch_index(batch, left[:-2], right[:-2])
    rows, blocks, blocks_per_batch = _rows(left, right, parallel)
    pack = not packed and bool(_panel_bytes(rows, left[-1], right[-1]))
    setup, panel = "", "nullptr"
    if pack:
        setup = """using Panel = sonic::projection::weight_panel<K, N>;
    static_assert(sizeof(Panel) <= sizeof(scratch.data));
    auto* panel = new (scratch.data) Panel;"""
        panel = "panel"
    options = f"{str(bias).lower()}, sonic::projection::activation::{activation or 'none'}, {str(pack).lower()}"
    if packed:
        options += f", {PANEL_WIDTH}"
    if parallel and _split_columns(left, right):
        scratch = " scratch" if pack else ""
        return f"""
    constexpr int64_t Rows = {rows}, K = {left[-1]}, N = {right[-1]};
    mosaic_parallel_for(pool, N / {PANEL_WIDTH}, [=](int64_t begin, int64_t end, MosaicScratch&{scratch}) {{
        {setup}
        sonic::projection::project<Rows, K, N, {options}>(
            input0, input1, {"input2" if bias else "nullptr"}, output, {panel},
            begin * {PANEL_WIDTH}, end * {PANEL_WIDTH});
    }});"""
    begin, end = ("begin", "end") if parallel else (0, blocks)
    loop = f"""
    constexpr int64_t Rows = {rows}, K = {left[-1]}, N = {right[-1]};
    {setup}
    for (int64_t block = {begin}; block < {end}; ++block) {{
        [[maybe_unused]] const int64_t batch = block / {blocks_per_batch};
        sonic::projection::project<Rows, K, N, {options}>(
            input0 + block * Rows * K, input1 + {right_batch.value} * K * N,
            {"input2" if bias else "nullptr"}, output + block * Rows * N, {panel});
    }}
"""
    if parallel:
        scratch = " scratch" if pack else ""
        return (
            f"mosaic_parallel_for(pool, {blocks}, "
            f"[=](int64_t begin, int64_t end, MosaicScratch&{scratch}) {{{loop}}});"
        )
    return loop
