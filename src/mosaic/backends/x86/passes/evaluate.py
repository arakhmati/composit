from ctypes import c_void_p
from functools import lru_cache
import math
import os
from operator import index
from pathlib import Path
from threading import Lock

import numpy as np
from pyrsistent import pmap
from toolz import first

from composit.introspection import class_name
from composit.multidigraph import topological_traversal
from composit.numpy.core import Input, get_operands
from composit.types import Node
from mosaic.backends.x86.types import ModelWithKernelFusion
from mosaic.backends.x86.passes.compile_to_mosaic_model import compile_to_mosaic_model


def _embedding_limits(graph):
    """Validate dynamic token IDs before letting native code index a table."""
    limits = {}
    for node, data in graph.nodes(data=True):
        if class_name(data["operation"]) != "embedding":
            continue
        (indices, _), (weights, _) = get_operands(graph, node)
        while class_name(graph.nodes[indices]["operation"]) in {"Tilize", "reshape"}:
            indices = first(graph.predecessors(indices))
        if not isinstance(graph.nodes[indices]["operation"], Input):
            raise NotImplementedError("Native embedding indices must come from an input")
        rows = first(graph.nodes[weights]["shapes"])[0]
        limits[indices] = min(rows, limits.get(indices, rows))
    return limits


def _thread_count(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("num_threads must be an integer")
    count = index(value)
    if not 1 <= count <= 2**31 - 1:
        raise ValueError("num_threads must be a positive 32-bit integer")
    return count


def compile(
    *output_vars,
    output_path,
    input_var_to_scheme=None,
    reuse_buffers=True,
    fuse_kernels=True,
    constants=(),
    num_threads=1,
    backend="x86",
    target="cpu",
    autotune=False,
    performance_model=None,
    fidelity_phases=4,
    precision="fp32",
    memory_limit_bytes=None,
    arena_sizes=(),
):
    """Compile fixed-shape Composit outputs to a callable model.

    Calling the returned function reads the current input arrays and returns
    independent NumPy results. Pass input tensors in constants to copy them
    once during compilation. Each callable owns its scratch buffers and
    worker pool. num_threads includes the caller and defaults to one.
    Choose backend="sonic" to lower supported FP32 graphs to Sonic C++ templates.
    Sonic supports simulated Blackhole devices via target="blackhole", "quietbox" or "galaxy".
    Set autotune=True to search Blackhole schedules at compile time. Supply
    performance_model to override individual cost model rates. Set fidelity_phases
    to 1–4 to select Blackhole matrix precision. Four phases are the default.
    For fused, autotuned single-Blackhole convolution graphs, set precision to
    "bfp8_b_weights" for compact filters or "bfp8_b" to also round activations.
    Both accept FP32 inputs. Inspect run.plan["precision_inputs"] for physical formats.
    """
    if backend != "sonic" and precision != "fp32":
        raise ValueError("Reduced precision requires a Sonic Blackhole target")
    if backend != "sonic" and (type(fidelity_phases) is not int or fidelity_phases != 4):
        raise ValueError("fidelity_phases requires a Sonic Blackhole target")
    if backend != "sonic" and (autotune is not False or performance_model is not None):
        raise ValueError("Performance tuning requires a Sonic Blackhole target")
    if backend != "sonic" and target != "cpu":
        raise ValueError("Only Sonic supports a non-CPU target")
    if backend == "sonic":
        from mosaic.backends.sonic.runtime import compile_graph

        return compile_graph(
            *output_vars,
            output_path=output_path,
            constants=constants,
            target=target,
            autotune=autotune,
            performance_model=performance_model,
            fidelity_phases=fidelity_phases,
            precision=precision,
            reuse_buffers=reuse_buffers,
            fuse_kernels=fuse_kernels,
            num_threads=num_threads,
            memory_limit_bytes=memory_limit_bytes,
            arena_sizes=arena_sizes,
            input_var_to_scheme=input_var_to_scheme,
        ).bind()
    if backend != "x86":
        raise ValueError(f"Unknown Mosaic backend {backend!r}. Expected 'x86' or 'sonic'.")
    if memory_limit_bytes is not None or arena_sizes:
        raise ValueError("Arena options require the Sonic backend")
    if not output_vars:
        raise ValueError("Expected at least one output")
    # Fusion may remove a non-input intermediate from the compiled graph.
    frozen = set()
    for var in constants:
        if not isinstance(var.graph.nodes[var.node]["operation"], Input):
            raise ValueError(f"Expected an input tensor for constant {var.node.name}")
        frozen.add(var.node)
    model = compile_to_mosaic_model(
        *output_vars,
        input_var_to_scheme=pmap(input_var_to_scheme or {}),
        output_path=Path(output_path),
        reuse_buffers=reuse_buffers,
        fuse_kernels=fuse_kernels,
        num_threads=_thread_count(num_threads),
    )
    graph = model.graph
    buffers = model.buffer_descriptor_to_buffer

    def buffer(node):
        return buffers[first(graph.nodes[node]["buffer_descriptors"])]

    limits = _embedding_limits(graph)
    inputs = []
    for node, data in graph.nodes(data=True):
        if not isinstance(data["operation"], Input):
            continue
        shape = first(data["shapes"])
        storage = buffer(node).array[: math.prod(shape)].reshape(shape)
        binding = (node.name, data["operation"], storage, limits.get(node))
        if node in frozen:
            _copy_input(*binding)
        else:
            inputs.append(binding)

    outputs = []
    for var in output_vars:
        node = var.node
        if input_var_to_scheme and not isinstance(graph.nodes[node]["operation"], Input):
            node = Node(name=f"untilize_{var.name}")
        outputs.append(buffer(node).array[: math.prod(var.shape)].reshape(var.shape))

    if isinstance(model, ModelWithKernelFusion):
        pointers = (c_void_p * len(buffers))(*(buffers[key].array.ctypes.data for key in sorted(buffers)))

        def execute():
            model.run_model(pointers)

    else:
        calls = []
        for node in topological_traversal(graph):
            if node in model.node_to_run_kernel:
                operands = [buffer(pred).data() for pred, _ in get_operands(graph, node)]
                calls.append((model.node_to_run_kernel[node], (*operands, buffer(node).data())))

        def execute():
            for kernel, arguments in calls:
                kernel(*arguments)

    locks = {os.getpid(): Lock()}

    def run():
        # ctypes releases the GIL while the model uses its scratch buffers.
        # A fork can copy a locked model without the thread holding it.
        pid = os.getpid()
        if pid not in locks:
            locks.setdefault(pid, Lock())
        with locks[pid]:
            for binding in inputs:
                _copy_input(*binding)
            execute()
            results = [output.copy() for output in outputs]
        return results[0] if len(results) == 1 else results

    return run


def _copy_input(name, operation, storage, limit):
    array = np.asarray(operation())
    if array.shape != storage.shape or array.dtype != storage.dtype:
        raise ValueError(f"Expected {name} with {storage.shape} {storage.dtype}, got {array.shape} {array.dtype}")
    storage[...] = array
    # Validate the actual snapshot passed to C++, even if the caller mutates its input.
    if limit is not None and (np.any(storage < 0) or np.any(storage >= limit)):
        raise IndexError(f"Embedding index outside [0, {limit}) in {name}")


# Repeated evaluate calls can reuse the last build. An explicit compile always
# produces independent storage and owns the lifetime of its frozen inputs.
_cached_compile = lru_cache(maxsize=1)(compile)


def evaluate(
    *output_vars,
    output_path,
    input_var_to_scheme=None,
    reuse_buffers=True,
    fuse_kernels=True,
    num_threads=1,
    backend="x86",
    target="cpu",
    autotune=False,
    performance_model=None,
    fidelity_phases=4,
    precision="fp32",
    memory_limit_bytes=None,
    arena_sizes=(),
):
    """Run a native graph with current inputs. Use compile to freeze inputs."""
    scheme = pmap({var: tuple(levels) for var, levels in (input_var_to_scheme or {}).items()})
    if type(fidelity_phases) is not int:
        raise TypeError("fidelity_phases must be an integer")
    if performance_model is not None:
        from mosaic.backends.sonic.blackhole_performance import rates

        performance_model = pmap(rates(performance_model, fidelity_phases))
    if type(autotune) is not bool:
        raise TypeError("autotune must be a bool")
    run = _cached_compile(
        *output_vars,
        output_path=Path(output_path),
        input_var_to_scheme=scheme,
        reuse_buffers=reuse_buffers,
        fuse_kernels=fuse_kernels,
        num_threads=_thread_count(num_threads),
        backend=backend,
        target=target,
        autotune=autotune,
        performance_model=performance_model,
        fidelity_phases=fidelity_phases,
        precision=precision,
        memory_limit_bytes=memory_limit_bytes,
        arena_sizes=tuple(arena_sizes),
    )
    return run()
