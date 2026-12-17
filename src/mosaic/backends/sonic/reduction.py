import numpy as np


def _shape(dimensions):
    # Sonic's stride calculation needs one dimension even for a scalar.
    return f"sonic::shape::shape_t<{', '.join(map(str, dimensions or (1,)))}>"


def body(kind, operation, shapes, output):
    if kind == "embedding":
        ids, (rows, width) = shapes
        if output != (*ids, width):
            raise ValueError("Sonic embedding output must match the IDs and table width")
        return f"sonic::reduction::embedding<{_shape(ids)}, {rows}, {width}>(input0, input1, output);"

    (shape,) = shapes
    rank = len(shape)
    axes = (
        range(rank)
        if not rank or operation.axis is None
        else {int(axis) % rank for axis in np.atleast_1d(operation.axis)}
    )
    # Dropping singleton axes changes the visible shape but preserves flat storage.
    outer = tuple(1 if i in axes else dim for i, dim in enumerate(shape))
    inner = tuple(dim if i in axes else 1 for i, dim in enumerate(shape))
    if output not in (outer, tuple(dim for i, dim in enumerate(shape) if i not in axes)):
        raise ValueError(f"Incompatible Sonic {kind} output shape {output}")
    return (
        f"sonic::reduction::reduce<sonic::reduction::operation::{kind}, "
        f"{_shape(shape)}, {_shape(outer)}, {_shape(inner)}>(input0, output);"
    )
