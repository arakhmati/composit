"""Explicitly supported ATen overloads. All tensor computations go through Composit."""

from functools import cache
from itertools import accumulate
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

_RESHAPES = {
    aten.reshape.default,
    aten.view.default,
    aten._unsafe_view.default,
    aten.flatten.using_ints,
    aten.unflatten.int,
    aten.unsqueeze.default,
    aten.squeeze.default,
    aten.squeeze.dim,
    aten.squeeze.dims,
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
    elif target in _RESHAPES:
        result = cnp.reshape(args[0], tuple(meta.shape))
    elif target == aten.expand.default:
        result = cnp.broadcast_to(args[0], tuple(meta.shape))
    elif target in (aten.clone.default, aten.detach.default):
        result = args[0]
    elif target == aten._to_copy.default:
        result = _cast(args[0], numpy_dtype(meta.dtype))
    elif target in _MAPPINGS:
        result = _MAPPINGS[target](*args, **kwargs)
    else:
        raise NotImplementedError("no Composit mapping")

    if isinstance(result, LazyTensor) and (
        result.shape != tuple(meta.shape) or result.dtype != numpy_dtype(meta.dtype)
    ):
        raise NotImplementedError(f"expected {tuple(meta.shape)} {meta.dtype}, got {result.shape} {result.dtype}")
    return result
