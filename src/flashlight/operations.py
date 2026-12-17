"""Explicitly supported ATen overloads. All tensor computations go through Composit."""

from functools import cache
from itertools import accumulate
import math
import operator

import numpy as np
import torch

import composit as cnp
from composit.types import LazyTensor

from . import nn

aten = torch.ops.aten

_UNARY = {
    aten.exp.default: cnp.exp,
    aten.sqrt.default: cnp.sqrt,
    aten.reciprocal.default: cnp.reciprocal,
    aten.sin.default: cnp.sin,
    aten.cos.default: cnp.cos,
    aten.tanh.default: cnp.tanh,
    aten.log.default: cnp.log,
    aten.square.default: cnp.square,
    aten.neg.default: lambda x: x * -1,
}

_BINARY = {
    aten.add.Tensor: cnp.add,
    aten.sub.Tensor: cnp.subtract,
    aten.rsub.Scalar: cnp.subtract,
    aten.mul.Tensor: cnp.multiply,
    aten.div.Tensor: cnp.divide,
    aten.pow.Tensor_Scalar: cnp.power,
    aten.pow.Tensor_Tensor: cnp.power,
    aten.pow.Scalar: cnp.power,
    aten.matmul.default: cnp.matmul,
    aten.mm.default: cnp.matmul,
    aten.bmm.default: cnp.matmul,
}

_REDUCTIONS = {
    aten.sum.default: cnp.sum,
    aten.sum.dim_IntList: cnp.sum,
    aten.mean.default: cnp.mean,
    aten.mean.dim: cnp.mean,
}

# These mappings read the actual input arrays at evaluation time. In particular,
# they never bake a batch size into a reshape, a slice boundary or a scalar.
_BATCH_FLEXIBLE = {
    *_UNARY,
    *_BINARY,
    *_REDUCTIONS,
    aten.linear.default,
    aten.embedding.default,
    aten.abs.default,
    aten.gelu.default,
    aten.relu.default,
    aten.sigmoid.default,
    aten.silu.default,
    aten.layer_norm.default,
    aten.softmax.int,
    aten.max.default,
    aten.max.dim,
    aten.amax.default,
    aten.var.dim,
    aten.var.correction,
    aten.transpose.int,
    aten.t.default,
    aten.permute.default,
    aten.cat.default,
    aten.clone.default,
    aten.detach.default,
    aten._to_copy.default,
    aten._assert_tensor_metadata.default,
    operator.getitem,
}


def can_reuse_batch(graph):
    return all(node.target in _BATCH_FLEXIBLE for node in graph.nodes if node.op == "call_function")


_SHAPE_OPERATORS = {
    operator.add,
    operator.sub,
    operator.mul,
    operator.floordiv,
    operator.truediv,
    operator.mod,
    operator.neg,
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
}


@cache
def numpy_dtype(dtype):
    try:
        return torch.empty(0, dtype=dtype, device="cpu").numpy().dtype
    except TypeError as error:
        raise NotImplementedError(f"no NumPy equivalent for {dtype}") from error


def _cast(value, dtype):
    if not isinstance(value, LazyTensor):
        return cnp.asarray(np.asarray(value, dtype=dtype))
    return value if value.dtype == dtype else cnp.astype(value, dtype=dtype)


def _transpose(x, dim0, dim1):
    axes = list(range(x.rank))
    axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
    return cnp.transpose(x, axes=tuple(axes))


def _reshape(x, shape):
    return cnp.reshape(x, tuple(shape))


def _flatten(x, start_dim=0, end_dim=-1):
    if not x.rank:
        return cnp.reshape(x, (1,))
    start, stop = start_dim % x.rank, end_dim % x.rank + 1
    return cnp.reshape(x, x.shape[:start] + (math.prod(x.shape[start:stop]),) + x.shape[stop:])


def _unflatten(x, dim, sizes):
    axis = dim % x.rank
    return cnp.reshape(x, x.shape[:axis] + tuple(sizes) + x.shape[axis + 1 :])


def _unsqueeze(x, dim):
    axis = dim % (x.rank + 1)
    return cnp.reshape(x, x.shape[:axis] + (1,) + x.shape[axis:])


def _squeeze(x, dim=None):
    if dim is None:
        dim = range(x.rank)
    dims = (dim,) if isinstance(dim, int) else dim
    axes = {d % x.rank for d in dims} if x.rank else set()
    return cnp.reshape(x, tuple(size for i, size in enumerate(x.shape) if i not in axes or size != 1))


def _expand(x, size, *, implicit=False):
    # -1 preserves the corresponding input dimension, aligned from the right.
    shape = tuple(x.shape[i] if n == -1 else n for i, n in enumerate(size, start=-len(size)))
    return cnp.broadcast_to(x, shape)


def _index(x, dim, index):
    indices = [slice(None)] * x.rank
    indices[dim] = index
    return x[tuple(indices)]


def _slice(x, dim=0, start=None, end=None, step=1):
    return _index(x, dim, slice(start, end, step))


def _split(x, sizes, dim=0):
    if isinstance(sizes, int):
        boundaries = tuple(range(sizes, x.shape[dim], sizes)) if sizes else ()
    else:
        boundaries = tuple(accumulate(sizes))[:-1]
    if not boundaries:
        return (x,)
    return cnp.split(x, indices_or_sections=boundaries, axis=dim)


def _reduce(function, x, dim=None, keepdim=False, **kwargs):
    return function(x, axis=tuple(dim) if dim else None, keepdims=keepdim, **kwargs)


def _variance(x, dim=None, unbiased=True, keepdim=False, *, correction=None):
    ddof = int(unbiased) if correction is None else correction
    return cnp.var(x, axis=tuple(dim) if dim else None, keepdims=keepdim, ddof=ddof)


def _softmax(x, dim, dtype=None):
    if dtype is not None:
        x = _cast(x, numpy_dtype(dtype))
    return cnp.nn.softmax(x, axis=dim)


_MAPPINGS = {
    **nn.MAPPINGS,
    aten.abs.default: cnp.abs,
    aten.view.default: _reshape,
    aten._unsafe_view.default: _reshape,
    aten.reshape.default: _reshape,
    aten.flatten.using_ints: _flatten,
    aten.unflatten.int: _unflatten,
    aten.unsqueeze.default: _unsqueeze,
    aten.squeeze.default: _squeeze,
    aten.squeeze.dim: _squeeze,
    aten.squeeze.dims: _squeeze,
    aten.expand.default: _expand,
    aten.transpose.int: _transpose,
    aten.t.default: lambda x: cnp.transpose(x),
    aten.permute.default: lambda x, dims: cnp.transpose(x, axes=tuple(dims)),
    aten.slice.Tensor: _slice,
    aten.select.int: _index,
    aten.split.Tensor: _split,
    aten.split_with_sizes.default: _split,
    aten.max.default: cnp.max,
    aten.max.dim: lambda x, dim, keepdim=False: (cnp.max(x, axis=dim, keepdims=keepdim),),
    aten.amax.default: lambda *args, **kw: _reduce(cnp.max, *args, **kw),
    aten.var.dim: _variance,
    aten.var.correction: _variance,
    aten.softmax.int: _softmax,
}


def lower(node, args, kwargs):
    target = node.target
    # Shape arithmetic runs on concrete dimensions, never on tensor data.
    if target == aten.sym_size.int:
        return args[0].shape[args[1]]
    if target == aten.sym_numel.default:
        return math.prod(args[0].shape)
    if target in _SHAPE_OPERATORS and all(isinstance(v, (int, float)) for v in args):
        return target(*args)
    if target == aten._assert_scalar.default:
        if not isinstance(args[0], bool):
            raise NotImplementedError("expected a shape constraint")
        if not args[0]:
            raise ValueError(args[1])
        return None
    if target == operator.getitem:
        # Export uses getitem to unpack multiple operator outputs.
        return operator.getitem(*args)
    if target == aten._assert_tensor_metadata.default:
        # Export validates casts against the static input signature.
        return None
    if target in (aten._native_batch_norm_legit_no_training.default, aten.max.dim):
        if any(user.target != operator.getitem or user.args[1] != 0 for user in node.users):
            raise NotImplementedError("only the first output is supported")

    meta = node.meta.get("val")
    if target in _UNARY:
        result = _UNARY[target](_cast(args[0], numpy_dtype(meta.dtype)))
    elif target in _BINARY:
        # Use the captured output dtype for Python scalars and mixed tensor operands.
        left, right = (_cast(value, numpy_dtype(meta.dtype)) for value in args)
        if target == aten.rsub.Scalar:
            left, right = right, left
        if kwargs.get("alpha", 1) != 1:
            right = right * kwargs["alpha"]
        result = _BINARY[target](left, right)
    elif target in _REDUCTIONS:
        result = _reduce(_REDUCTIONS[target], *args, dtype=numpy_dtype(meta.dtype))
    elif target == aten.cat.default:
        tensors = [_cast(t, numpy_dtype(meta.dtype)) for t in args[0]]
        result = cnp.concatenate(tensors, axis=args[1] if len(args) > 1 else 0)
    elif target == aten.detach.default:
        result = args[0]
    elif target in (aten.clone.default, aten._to_copy.default):
        # NumPy astype makes a copy even when the dtype stays the same.
        result = cnp.astype(args[0], dtype=numpy_dtype(meta.dtype))
    elif target in _MAPPINGS:
        result = _MAPPINGS[target](*args, **kwargs)
    else:
        raise NotImplementedError("no Composit mapping")

    if isinstance(result, LazyTensor):
        # Comparing a SymInt to a concrete integer would specialize the example shape.
        shape_matches = result.rank == meta.ndim and all(
            isinstance(dim, torch.SymInt) or size == dim for size, dim in zip(result.shape, meta.shape)
        )
        if not shape_matches or result.dtype != numpy_dtype(meta.dtype):
            raise NotImplementedError(f"expected {tuple(meta.shape)} {meta.dtype}, got {result.shape} {result.dtype}")
    return result
