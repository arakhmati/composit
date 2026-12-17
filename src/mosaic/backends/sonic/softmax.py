"""Emit a stable last-axis softmax from a Sonic plan."""

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class Softmax:
    pass


def body(operation, shapes, output, parallel=False):
    rows, width = prod(output[:-1]), output[-1]
    kernel = f"sonic::softmax::compute<{rows}, {width}>"
    if parallel:
        return f"""
    mosaic_parallel_for(pool, {rows}, [=](int64_t begin, int64_t end, MosaicScratch&) {{
        {kernel}(input0, output, begin, end);
    }});"""
    return f"{kernel}(input0, output, 0, {rows});"
