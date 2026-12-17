import math

import codegen as c
from mosaic.backends.matmul import right_batch_index


def _split_columns(left, right):
    # Parallelizing over rows replicates the packed weight panel per worker.
    # Short, wide projections can instead give every column a single owner.
    return len(right) == 2 and 8 <= math.prod(left[:-1]) <= 256 and right[1] >= 256 and right[1] % 32 == 0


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
    return k * (32 if k <= 2048 else 16) * 4


def scratch_bytes(shapes):
    left, right = shapes[:2]
    rows, _, _ = _rows(left, right, True)
    return _panel_bytes(rows, left[-1], right[-1])


def body(left, right, output, *, parallel=False, bias=False, activation=None):
    if len(left) < 2 or len(right) < 2 or left[-1] != right[-2]:
        raise ValueError(f"Incompatible matrix dimensions: {left} @ {right}")
    if output != left[:-1] + right[-1:]:
        raise ValueError("Sonic matmul requires the output batch dimensions to match the left operand")
    if activation not in (None, "relu", "gelu"):
        raise ValueError(f"Unsupported Sonic projection activation {activation!r}")

    batch = c.variable(c.Type("int64_t"), "batch")
    right_batch = right_batch_index(batch, left[:-2], right[:-2])
    rows, blocks, blocks_per_batch = _rows(left, right, parallel)
    pack = bool(_panel_bytes(rows, left[-1], right[-1]))
    setup, panel = "", "nullptr"
    if pack:
        setup = "using Panel = sonic::projection::weight_panel<K, N>;"
        if parallel:
            setup += """
    static_assert(sizeof(Panel) <= sizeof(scratch.data));
    auto* panel = new (scratch.data) Panel;"""
            panel = "panel"
        else:
            setup += "\n    auto panel = std::make_unique_for_overwrite<Panel>();"
            panel = "panel.get()"
    options = f"{str(bias).lower()}, sonic::projection::activation::{activation or 'none'}, {str(pack).lower()}"
    if parallel and _split_columns(left, right):
        return f"""
    constexpr int64_t Rows = {rows}, K = {left[-1]}, N = {right[-1]};
    mosaic_parallel_for(pool, N / 32, [=](int64_t begin, int64_t end, MosaicScratch& scratch) {{
        {setup}
        sonic::projection::project<Rows, K, N, {options}>(
            input0, input1, {"input2" if bias else "nullptr"}, output, {panel}, begin * 32, end * 32);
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
