"""Validate whole Composit graphs before passing them to Sonic."""

import numpy as np

from composit.introspection import class_name
from composit.numpy.core import get_operands

_IMAGE = {"convolution", "pool", "interpolate"}
_POINTWISE = {"abs", "exp", "sqrt", "relu", "silu", "gelu", "add", "subtract", "multiply", "divide"}
_SUPPORTED = _IMAGE | _POINTWISE | {"Input", "reshape", "transpose", "matmul", "embedding", "sum", "mean", "max"}


def validate_graph(graph, input_var_to_scheme, *, blackhole=False):
    """Check the entire graph before allocating storage or invoking the compiler."""
    if input_var_to_scheme:
        raise NotImplementedError("Sonic requires contiguous tensors without custom tile schemes")
    for node, data in graph.nodes(data=True):
        op = data["operation"]
        kind = class_name(op)
        if kind not in _SUPPORTED and not (blackhole and kind == "causal_mask"):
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
