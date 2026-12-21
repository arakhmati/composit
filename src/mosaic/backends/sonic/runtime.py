"""Bindings for the compiled Sonic entry point and its reusable arena."""

import ctypes as ct
from operator import index
import os
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np

from mosaic.aligned_array import create_aligned_array
from mosaic.backends.x86.passes.compile_to_mosaic_model import compose_outputs
from mosaic.backends.x86.passes.evaluate import _copy_input, _embedding_limits, _thread_count
from mosaic.backends.x86.passes.generate_and_compile import _compile
from composit.numpy.core import Input
from . import image, matmul, validate_graph
from .program import generate
from .blackhole_performance import rates, validate_fidelity


def _capacity(value):
    if isinstance(value, (bool, np.bool_)) or not 0 <= index(value) <= np.iinfo(np.intp).max:
        raise ValueError("Arena capacities must be nonnegative byte counts")
    return index(value)


def _pointers(arrays):
    return (ct.c_void_p * len(arrays))(*(array.ctypes.data for array in arrays))


def _binding(graph, node, limits):
    data = graph.nodes[node]
    shape = data["shapes"][0]
    storage = create_aligned_array(data.get("storage_shape", shape), data["dtypes"][0], alignment=64)
    return node.name, data["operation"], storage, limits.get(node)


def _freeze(graph, node, limits, library):
    binding = _binding(graph, node, limits)
    data = graph.nodes[node]
    if "initializer" in data:
        name, operation, storage, _ = binding
        array = np.ascontiguousarray(operation())
        if array.shape != data["shapes"][0] or array.dtype != storage.dtype:
            raise ValueError(f"Invalid weight for {name}")
        prepare = getattr(library, data["initializer"])
        prepare.argtypes = [ct.c_void_p, ct.c_void_p]
        prepare.restype = None
        prepare(array.ctypes.data, storage.ctypes.data)
    else:
        _copy_input(*binding)
    return binding[2]


class CompiledGraph:
    """Code and read-only weights can be shared by multiple independent bindings."""

    def __init__(self, library, graph, inputs, weights, outputs, order):
        self.library = library
        self.threaded = bool(library.sonic_workers())
        library.sonic_plan.restype = ct.POINTER(ct.c_char_p)
        methods = library.sonic_plan()
        self.plan = {node: methods[i].decode("ascii") for i, node in enumerate(order)}
        for name in ("arena_bytes", "required_bytes", "arena_attempts"):
            getter = getattr(library, "sonic_" + name)
            getter.restype = ct.c_size_t
            setattr(self, name, getter())
        library.run_model.argtypes = [ct.c_void_p] * 5
        library.run_model.restype = None
        library.sonic_allocate.restype = ct.c_void_p
        library.sonic_release.argtypes = [ct.c_void_p]
        library.sonic_release.restype = None
        if self.threaded:
            library.sonic_start.argtypes = []
            library.sonic_start.restype = ct.c_void_p
            library.mosaic_destroy_pool.argtypes = [ct.c_void_p]
            library.mosaic_destroy_pool.restype = None
        self._limits = _embedding_limits(graph)
        self._weights = [_freeze(graph, n, self._limits, library) for n in weights]
        self._inputs = inputs
        self._graph = graph
        self._outputs = [(v.shape, v.dtype) for v in outputs]

    def bind(self, arena=None):
        """Attach private storage or a caller-owned, 64-byte aligned uint8 array."""
        return BoundGraph(self, arena)


def _destroy(pid, destroy, pool):
    if pid == os.getpid():
        destroy(pool)


class BoundGraph:
    """A reusable, serialized forward with its own native scratch and workers."""

    def __init__(self, graph, arena):
        self._compiled = graph
        self.plan = graph.plan
        self.library = graph.library
        self.arena_bytes = graph.arena_bytes
        self.required_bytes = graph.required_bytes
        self.arena_attempts = graph.arena_attempts
        self._owner = arena
        if arena is not None:
            if not isinstance(arena, np.ndarray) or arena.dtype != np.uint8:
                raise TypeError("Expected a uint8 arena")
            if arena.nbytes < self.arena_bytes:
                raise MemoryError(f"Sonic needs {self.arena_bytes} bytes, got {arena.nbytes}")
            if not arena.flags.c_contiguous or not arena.flags.writeable or (arena.nbytes and arena.ctypes.data % 64):
                raise ValueError("The arena must be writable, contiguous and 64-byte aligned")
            self._arena = arena.ctypes.data
        else:
            self._arena = self.library.sonic_allocate()
            if not self._arena:
                raise MemoryError(f"Could not allocate a {self.arena_bytes}-byte Sonic arena")
            # A daemon thread may still be running native code at interpreter shutdown.
            finalize(self, self.library.sonic_release, self._arena).atexit = False
        self._inputs = [_binding(graph._graph, n, graph._limits) for n in graph._inputs]
        self._input_ptrs = _pointers([binding[2] for binding in self._inputs])
        self._weight_ptrs = _pointers(graph._weights)
        self._locks = {os.getpid(): Lock()}
        self._pid, self._pool = None, None
        self._start()

    def _start(self):
        if self._compiled.threaded and self._pid != os.getpid():
            self._pool = self.library.sonic_start()
            if not self._pool:
                raise RuntimeError("Failed to create Sonic workers")
            self._pid = os.getpid()
            finalize(self, _destroy, self._pid, self.library.mosaic_destroy_pool, self._pool).atexit = False

    def _arguments(self, outputs):
        return self._arena, self._input_ptrs, self._weight_ptrs, _pointers(outputs), self._pool

    def __call__(self, *, out=None):
        specs = self._compiled._outputs
        if out is None:
            outputs = [create_aligned_array(shape, dtype, alignment=64) for shape, dtype in specs]
        else:
            outputs = [out] if isinstance(out, np.ndarray) else list(out)
            if len(outputs) != len(specs):
                raise ValueError("Wrong number of Sonic output buffers")
            for i, (value, (shape, dtype)) in enumerate(zip(outputs, specs, strict=True)):
                if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != dtype:
                    raise ValueError(f"Expected output {i} with {shape} {dtype}")
                if not value.flags.writeable or not value.flags.c_contiguous or not value.flags.aligned:
                    raise ValueError("Sonic outputs must be writable contiguous arrays")
                if any(np.shares_memory(value, other) for other in outputs[:i]) or (
                    self._owner is not None and np.shares_memory(value, self._owner)
                ):
                    raise ValueError("Output buffers must not overlap one another or the arena")
        pid = os.getpid()
        if pid not in self._locks:
            self._locks.setdefault(pid, Lock())
        with self._locks[pid]:
            self._start()
            for binding in self._inputs:
                _copy_input(*binding)
            self.library.run_model(*self._arguments(outputs))
        return outputs[0] if len(outputs) == 1 else outputs


def compile_graph(
    *output_vars,
    output_path,
    backend="sonic",
    target="cpu",
    autotune=False,
    performance_model=None,
    fidelity_phases=4,
    precision="fp32",
    constants=(),
    num_threads=1,
    reuse_buffers=True,
    fuse_kernels=True,
    memory_limit_bytes=None,
    arena_sizes=(),
    input_var_to_scheme=None,
):
    """Compile a Sonic graph without allocating its intermediate tensor storage."""
    if backend != "sonic":
        raise ValueError("Separate arena binding requires backend='sonic'")
    if target not in ("cpu", "blackhole", "quietbox", "galaxy"):
        raise ValueError(f"Unknown Sonic target {target!r}")
    if not output_vars:
        raise ValueError("Expected at least one output")
    threads = _thread_count(num_threads)
    limit = np.iinfo(np.intp).max if memory_limit_bytes is None else _capacity(memory_limit_bytes)
    options = (limit, *map(_capacity, arena_sizes))
    if type(autotune) is not bool:
        raise TypeError("autotune must be a bool")
    validate_fidelity(fidelity_phases)
    if precision not in ("fp32", "bfp8_b_weights", "bfp8_b", "bfp8_b_folded"):
        raise ValueError("precision must be 'fp32', 'bfp8_b_weights', 'bfp8_b' or 'bfp8_b_folded'")
    if precision != "fp32" and (target != "blackhole" or not autotune or not fuse_kernels):
        raise ValueError("Reduced precision requires a fused, autotuned single Blackhole graph")
    if precision == "bfp8_b_folded" and (fidelity_phases != 2 or not constants):
        raise ValueError("Folded inference requires frozen parameters and fidelity_phases=2")
    if target == "cpu" and fidelity_phases != 4:
        raise ValueError("fidelity_phases requires a Sonic Blackhole target")
    if target == "cpu" and (autotune or performance_model is not None):
        raise ValueError("Performance tuning requires a Sonic Blackhole target")
    if target != "cpu":
        from model_zoo.deepseek_v4 import DecoderLayer

        performance_model = rates(performance_model, fidelity_phases)

        if threads != 1 or len(options) != 1:
            raise ValueError("Blackhole selects cores automatically. Only memory_limit_bytes applies")
        if any(isinstance(var, DecoderLayer) for var in output_vars):
            if precision != "fp32":
                raise ValueError("Reduced precision requires a convolution graph")
            if len(output_vars) != 1 or constants or input_var_to_scheme or not reuse_buffers or not fuse_kernels:
                raise ValueError("V4 requires a standalone fused decoder. Bind its weights with session()")
            from .blackhole_v4 import DecoderBlock

            return DecoderBlock(
                output_path,
                target=target,
                memory_limit_bytes=limit,
                autotune=autotune,
                performance_model=performance_model,
                fidelity_phases=fidelity_phases,
            )
    frozen = set()
    for var in constants:
        if not isinstance(var.graph.nodes[var.node]["operation"], Input):
            raise ValueError(f"Expected an input tensor for constant {var.node.name}")
        frozen.add(var.node)
    graph = compose_outputs(output_vars)
    validate_graph(graph, input_var_to_scheme, blackhole=target != "cpu")
    outputs = [var.node for var in output_vars]
    if target != "cpu":
        from .blackhole_program import compile_program

        return compile_program(
            graph,
            outputs,
            frozen,
            Path(output_path),
            limit,
            reuse_buffers,
            fuse_kernels,
            target,
            autotune=autotune,
            performance_model=performance_model,
            fidelity_phases=fidelity_phases,
            precision=precision,
        )
    requested = set(outputs)
    graph = matmul.mark_frozen_panels(graph, frozen, requested)
    graph = image.mark_frozen_filters(graph, frozen, requested)
    source, inputs, weights, order = generate(graph, outputs, frozen, threads, reuse_buffers, fuse_kernels, options)
    path = Path(output_path)
    path.mkdir(parents=True, exist_ok=True)
    library = _compile(source, path, threads > 1, backend="sonic")
    return CompiledGraph(library, graph, inputs, weights, output_vars, order)
