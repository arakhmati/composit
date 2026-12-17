from uuid import uuid4

import numpy as np
import torch
from torch.export.graph_signature import InputKind, OutputKind
from torch.fx.node import map_arg
from torch.utils._pytree import tree_map

import composit as cnp
from composit.types import LazyTensor

from .operations import lower


class UnsupportedOperation(NotImplementedError):
    """A captured operation or option has no supported Composit equivalent."""


class _Function(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *args, **kwargs):
        return self.function(*args, **kwargs)


def _example(value):
    if isinstance(value, LazyTensor):
        # Capture shapes without evaluating the upstream Composit graph.
        dtype = torch.from_numpy(np.empty((), dtype=value.dtype)).dtype
        return torch.empty(value.shape, dtype=dtype)
    return value


def _inputs(program, args, kwargs):
    user_inputs = iter(program.call_spec.in_spec.flatten_up_to((args, kwargs)))
    # Composit identifies graph inputs by name, even when combining separate traces.
    scope = uuid4().hex
    for spec in program.graph_signature.input_specs:
        if spec.kind == InputKind.USER_INPUT:
            value = next(user_inputs)
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
            state = program.state_dict if spec.target in program.state_dict else program.constants
            value = state[spec.target]
        else:
            raise UnsupportedOperation(f"Unsupported exported input {spec.kind}")

        if isinstance(value, torch.Tensor):
            # Export gives each placeholder a unique name, including lifted parameters.
            name = f"{scope}.{spec.arg.name}"
            try:
                snapshot = value.detach().cpu().numpy().copy()
            except TypeError as error:
                raise UnsupportedOperation(f"Cannot convert {spec.arg.name} ({value.dtype}, {value.layout})") from error
            yield cnp.asarray(snapshot, name=name)
        else:
            yield value


def trace(model, *args, **kwargs):
    """Trace a PyTorch module or function with fixed inputs and return lazy Composit outputs.

    Tensor inputs and weights are snapshotted. Existing LazyTensor inputs retain
    their graphs. Use eval mode for inference and cnp.evaluate on tensor outputs.
    """
    module = model if isinstance(model, torch.nn.Module) else _Function(model)
    examples, options = tree_map(_example, (args, kwargs))
    program = torch.export.export(module, examples, options, strict=False)
    # Functionalize internal mutations without requesting ATen operator decompositions.
    program = program.run_decompositions({})
    for spec in program.graph_signature.output_specs:
        if spec.kind != OutputKind.USER_OUTPUT:
            raise UnsupportedOperation(f"Flashlight does not support {spec.kind.name} on {spec.target}")

    inputs = _inputs(program, args, kwargs)
    values = {}
    for node in program.graph.nodes:
        if node.op == "placeholder":
            values[node] = next(inputs)
        elif node.op == "call_function":
            operands, options = map_arg((node.args, node.kwargs), values.__getitem__)
            try:
                values[node] = lower(node, operands, options)
            except NotImplementedError as error:
                raise UnsupportedOperation(f"Cannot map {node.target} at node '{node.name}' ({error})") from error
        elif node.op == "output":
            outputs = map_arg(node.args[0], values.__getitem__)
            return program.call_spec.out_spec.unflatten(outputs)
        else:
            raise UnsupportedOperation(f"Unexpected export node {node.format_node()}")
