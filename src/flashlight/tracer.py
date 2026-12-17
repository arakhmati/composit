from contextlib import nullcontext
from contextvars import ContextVar
import inspect
from uuid import uuid4

import numpy as np
import torch
from torch._export.utils import _check_input_constraints_for_graph
from torch.export.graph_signature import InputKind, OutputKind
from torch.fx.experimental import _config
from torch.fx.node import map_arg
from torch.utils._pytree import tree_leaves_with_path, tree_map, tree_structure

import composit as cnp
from composit.numpy.core import create_input
from composit.types import LazyTensor

from .operations import can_reuse_batch, lower, numpy_dtype


class UnsupportedOperation(NotImplementedError):
    """A captured operation or option has no supported Composit equivalent."""


class _Function(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, args, kwargs):
        return self.function(*args, **kwargs)


def _example(value, *, device="cpu", distinct=False):
    if isinstance(value, LazyTensor):
        # Capture shapes without evaluating the upstream Composit graph.
        dtype = torch.from_numpy(np.empty((), dtype=value.dtype)).dtype
        return torch.empty(value.shape, dtype=dtype, device=device)
    if distinct and isinstance(value, torch.Tensor):
        # Export otherwise merges placeholders if two arguments share an example tensor.
        return value.detach().requires_grad_(value.requires_grad)
    return value


def _snapshot(value, name, *, shared=False):
    if not isinstance(value, torch.Tensor):
        return value
    try:
        snapshot = value.detach().cpu().numpy().copy()
    except TypeError as error:
        raise UnsupportedOperation(f"Cannot convert {name} ({value.dtype}, {value.layout})") from error
    if shared:
        snapshot.setflags(write=False)
    return cnp.asarray(snapshot, name=name)


def _function_shapes(function, args, kwargs, shapes):
    # The wrapper's forward signature groups positional and keyword arguments.
    if isinstance(shapes, dict):
        names = inspect.signature(function).bind(*args, **kwargs).arguments
        if names.keys() != shapes.keys():
            raise ValueError(f"Expected dynamic_shapes for {tuple(names)}")
        positional = tuple(names)[: len(args)]
        return tuple(shapes[name] for name in positional), {name: shapes[name] for name in kwargs}
    if len(shapes) != len(args) + len(kwargs):
        raise ValueError("Expected one shape specification per argument")
    return tuple(shapes[: len(args)]), dict(zip(kwargs, shapes[len(args) :], strict=True))


def _check_input(node, value, ranges):
    expected = node.meta.get("val")
    if not isinstance(expected, torch.Tensor):
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Expected {node.name} to equal {expected!r}")
        return
    if not isinstance(value, torch.Tensor) or value.dtype != expected.dtype or value.ndim != expected.ndim:
        raise ValueError(f"Expected {node.name} to be a rank-{expected.ndim} tensor of dtype {expected.dtype}")
    for axis, (size, dim) in enumerate(zip(value.shape, expected.shape, strict=True)):
        if isinstance(dim, torch.SymInt):
            bounds = ranges.get(dim.node.expr)
            if bounds is not None and not bounds.lower <= size <= bounds.upper:
                raise ValueError(f"{node.name}.shape[{axis}] must be in [{bounds.lower}, {bounds.upper}], got {size}")


def _fits_batch(shapes, capacity):
    # Only the leading dimension may shrink. Image batches always use their exact shape.
    return all(
        len(shape) < 4 and shape[1:] == limit[1:] and (not shape or shape[0] <= limit[0])
        for shape, limit in zip(shapes, capacity, strict=True)
    )


def _evaluate_tensors(tensors):
    """Evaluate related tensors together so shared upstream inputs are read once."""
    if not tensors:
        return ()
    result = cnp.evaluate(*tensors)
    return (result,) if len(tensors) == 1 else result


class _ForwardGraph:
    """A concrete Composit graph with per-call input arrays and shared weights."""

    def __init__(self, trace, flat):
        # The NumPy evaluator reads each Input synchronously. Bindings are local
        # to a forward, so the graph keeps no references to previous batches.
        self.arrays = ContextVar("flashlight_inputs")
        arrays = self.arrays
        scope = uuid4().hex
        values = trace.constants.copy()
        for index, (node, value) in enumerate(zip(trace.inputs, flat, strict=True)):
            if isinstance(value, (torch.Tensor, LazyTensor)):
                try:
                    dtype = numpy_dtype(value.dtype) if isinstance(value, torch.Tensor) else value.dtype
                except NotImplementedError as error:
                    raise UnsupportedOperation(str(error)) from error
                value = create_input(f"{scope}.{node.name}", lambda i=index: arrays.get()[i], tuple(value.shape), dtype)
            values[node] = value
        self.spec = trace.output_spec
        outputs = _lower_graph(trace.graph, values, self.spec)
        self.leaves = self.spec.flatten_up_to(outputs)
        self.tensors = [leaf for leaf in self.leaves if isinstance(leaf, LazyTensor)]

    def __call__(self, flat):
        if not self.tensors:
            return self.spec.unflatten(self.leaves)
        lazy_inputs = iter(_evaluate_tensors([value for value in flat if isinstance(value, LazyTensor)]))

        def as_array(value):
            if isinstance(value, LazyTensor):
                return next(lazy_inputs)
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().numpy()
            return value

        with self.arrays.set(tuple(map(as_array, flat))):
            results = _evaluate_tensors(self.tensors)
        # A result can be a view of a shared weight or buffer.
        arrays = (array if array.flags.writeable else array.copy() for array in results)
        return self.spec.unflatten([next(arrays) if isinstance(leaf, LazyTensor) else leaf for leaf in self.leaves])


class _Trace:
    """Share immutable parameters, but bind a fresh set of inputs on each call."""

    _MAX_GRAPHS = 8

    def __init__(self, program, input_spec, dynamic):
        self.graph = program.graph
        self.input_spec = input_spec
        self.output_spec = program.call_spec.out_spec
        self.constants = {}
        self.inputs = []
        scope = uuid4().hex
        placeholders = (node for node in self.graph.nodes if node.op == "placeholder")
        for node, spec in zip(placeholders, program.graph_signature.input_specs, strict=True):
            if spec.kind == InputKind.USER_INPUT:
                self.inputs.append(node)
            elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
                state = program.state_dict if spec.target in program.state_dict else program.constants
                self.constants[node] = _snapshot(state[spec.target], f"{scope}.{node.name}", shared=True)
            else:
                raise UnsupportedOperation(f"Unsupported exported input {spec.kind}")

        self.ranges = program.range_constraints
        # Use only export's generated guard function, never the exported forward.
        self.guards = program.module().get_submodule("_guards_fn") if dynamic else None
        self.batch_flexible = dynamic and can_reuse_batch(self.graph)
        self._graphs = {}

    def _validate(self, args, kwargs):
        flat = self.input_spec.flatten_up_to((args, kwargs))
        if self.guards is not None:
            examples = [_example(value, device="meta") for value in flat]
            for node, example in zip(self.inputs, examples, strict=True):
                _check_input(node, example, self.ranges)
            try:
                # Generated guards alone miss divisibility for dimensions such as 2 * batch.
                paths = tree_leaves_with_path(self.input_spec.unflatten(examples))
                _check_input_constraints_for_graph(self.inputs, paths, self.ranges)
                self.guards(*examples)
            except (AssertionError, RuntimeError, ArithmeticError) as error:
                raise ValueError(f"Inputs violate the exported shape constraints ({error})") from error
        return flat

    def _forward_graph(self, flat, *, exact_shape=False):
        shapes = tuple(tuple(x.shape) for x in flat if isinstance(x, (torch.Tensor, LazyTensor)))
        graphs = self._graphs
        if shapes in graphs:
            return graphs[shapes]
        if not exact_shape and self.batch_flexible:
            compatible = [key for key in graphs if _fits_batch(shapes, key)]
            if compatible:
                return graphs[min(compatible)]
        graph = _ForwardGraph(self, flat)
        # Bound the number of concrete graphs retained by a long-lived trace.
        updated = {**graphs, shapes: graph}
        if len(updated) > self._MAX_GRAPHS:
            del updated[next(iter(updated))]
        self._graphs = updated
        return graph

    def forward(self, *args, exact_shape=False, **kwargs):
        """Evaluate to NumPy, preferring an exact graph then a compatible larger batch.

        Set exact_shape=True to require a graph for the actual input shapes.
        Build it once if missing and keep it available for later calls.
        """
        flat = self._validate(args, kwargs)
        return self._forward_graph(flat, exact_shape=exact_shape)(flat)

    def __call__(self, *args, **kwargs):
        flat = self._validate(args, kwargs)
        scope = uuid4().hex
        values = self.constants.copy()
        for node, value in zip(self.inputs, flat, strict=True):
            values[node] = _snapshot(value, f"{scope}.{node.name}")
        return _lower_graph(self.graph, values, self.output_spec)


def trace(model, *args, dynamic_shapes=None, **kwargs):
    """Trace a PyTorch module or function into existing Composit operations.

    By default, return lazy outputs for the supplied inputs. With dynamic_shapes
    specified using torch.export.Dim, return a callable that binds new inputs
    to the same export. Each call returns lazy outputs with concrete shapes.
    Its forward method evaluates cached Composit graphs into NumPy arrays.
    """
    module = model
    dynamic = dynamic_shapes is not None
    if isinstance(dynamic_shapes, torch.export.ShapesCollection):
        dynamic_shapes = dynamic_shapes.dynamic_shapes(model, args, kwargs)
    examples, options = tree_map(lambda v: _example(v, distinct=dynamic), (args, kwargs))
    if not isinstance(model, torch.nn.Module):
        module = _Function(model)
        examples, options = (examples, options), {}
        if dynamic:
            dynamic_shapes = _function_shapes(model, args, kwargs, dynamic_shapes)
    # Keep guards for branches on whether a dynamic dimension is zero or one.
    config = _config.patch(backed_size_oblivious=True) if dynamic else nullcontext()
    with config:
        program = torch.export.export(module, examples, options, strict=False, dynamic_shapes=dynamic_shapes)
        # Functionalize internal mutations without requesting ATen operator decompositions.
        program = program.run_decompositions({})
    for spec in program.graph_signature.output_specs:
        if spec.kind != OutputKind.USER_OUTPUT:
            raise UnsupportedOperation(f"Flashlight does not support {spec.kind.name} on {spec.target}")

    convert = _Trace(program, tree_structure((args, kwargs)), dynamic)
    # Reject unsupported operations at trace time even for reusable traces.
    if dynamic:
        convert._forward_graph(convert._validate(args, kwargs))
        return convert
    return convert(*args, **kwargs)


def _lower_graph(graph, values, output_spec):
    for node in graph.nodes:
        if node.op == "placeholder":
            continue
        elif node.op == "call_function":
            operands, options = map_arg((node.args, node.kwargs), values.__getitem__)
            try:
                values[node] = lower(node, operands, options)
            except NotImplementedError as error:
                raise UnsupportedOperation(f"Cannot map {node.target} at node '{node.name}' ({error})") from error
        elif node.op == "output":
            outputs = map_arg(node.args[0], values.__getitem__)
            return output_spec.unflatten(outputs)
        else:
            raise UnsupportedOperation(f"Unexpected export node {node.format_node()}")
