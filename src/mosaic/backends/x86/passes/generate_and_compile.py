from ctypes import POINTER, c_int, c_void_p, cdll
from functools import lru_cache
import os
from pathlib import Path
from uuid import uuid4
from weakref import finalize

import numpy as np
from pyrsistent import pmap
from toolz import first

import codegen as c
from composit.introspection import class_name
from composit.multidigraph import topological_traversal
from composit.numpy.core import get_operands
from mosaic.backends.x86.compile import compile_shared_library
from mosaic.ctypes import get_ctype_string_from_numpy_dtype
from mosaic.tilelab.tile import AtomicTileConfig
from mosaic.backends.x86.kernels import (
    image,
    matrix_multiplication,
    unary_operation,
    binary_operation,
    reduce,
    transpose,
    embedding,
    tilize,
    untilize,
)


def get_kernel_name_and_module(
    operation, input_tile_configs, output_tile_config, input_dtypes, output_dtype, *, parallel=False
):
    operation_class_name = class_name(operation)

    if operation_class_name == "embedding":
        if input_dtypes != [np.dtype("int64"), np.dtype("float32")] or output_dtype != np.float32:
            raise NotImplementedError("Native embeddings require int64 indices and float32 weights")
    elif operation_class_name not in {"Input", "Tilize", "Untilize", "reshape"}:
        if any(dtype != np.float32 for dtype in (*input_dtypes, output_dtype)):
            raise NotImplementedError(f"Native {operation_class_name} requires float32 tensors")

    kernel_name = None
    kernel_module = None
    if operation_class_name in {"Input"}:
        pass
    elif operation_class_name == "Tilize":
        kernel_name, kernel_module = tilize.generate_module(
            input_tile_configs,
            output_tile_config,
            input_dtypes,
            output_dtype,
        )
    elif operation_class_name == "Untilize":
        kernel_name, kernel_module = untilize.generate_module(
            input_tile_configs,
            output_tile_config,
            input_dtypes,
            output_dtype,
        )
    elif operation_class_name in {"convolution", "pool", "interpolate"}:
        return image.generate_module(
            input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation, parallel=parallel
        )
    elif operation_class_name == "matmul":
        kernel_name, kernel_module = matrix_multiplication.generate_module(
            input_tile_configs,
            output_tile_config,
            input_dtypes,
            output_dtype,
            use_avx_manually=True,
            parallel=parallel,
        )
    elif operation_class_name in {"exp", "sqrt", "gelu", "relu", "silu"}:
        kernel_name, kernel_module = unary_operation.generate_module(
            input_tile_configs,
            output_tile_config,
            input_dtypes,
            output_dtype,
            operation_class_name,
        )
    elif operation_class_name in {"add", "subtract", "divide", "multiply"}:
        kernel_name, kernel_module = binary_operation.generate_module(
            input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation_class_name
        )
    elif operation_class_name in {"reshape"}:
        pass
    elif operation_class_name in {"sum", "mean", "max"}:
        if len(output_tile_config.shape) != len(input_tile_configs[0].shape):
            # The reduction loops need one output stride per input axis. Dropped
            # axes occupy a single element and do not change the flat storage.
            if not isinstance(output_tile_config, AtomicTileConfig) or not isinstance(
                input_tile_configs[0], AtomicTileConfig
            ):
                raise NotImplementedError("Dropping reduction axes requires contiguous tiles")
            expanded = list(input_tile_configs[0].shape)
            axes = range(len(expanded)) if operation.axis is None else np.atleast_1d(operation.axis)
            for axis in axes:
                expanded[axis] = 1
            output_tile_config = output_tile_config.set(shape=tuple(expanded))
        kernel_name, kernel_module = reduce.generate_module(
            input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation_class_name
        )
    elif operation_class_name in {"embedding"}:
        kernel_name, kernel_module = embedding.generate_module(
            input_tile_configs, output_tile_config, input_dtypes, output_dtype
        )
    elif operation_class_name in {"transpose"}:
        kernel_name, kernel_module = transpose.generate_module(
            input_tile_configs, output_tile_config, input_dtypes, output_dtype, operation.axes
        )
    else:
        raise NotImplementedError(f"There is no kernel implementation for {operation_class_name}")
    return kernel_name, kernel_module


def _x86_kernel(attributes, inputs, num_threads):
    configs = [data["tile_configs"][i] for data, i in inputs]
    output = first(attributes["tile_configs"])
    kind = class_name(attributes["operation"])
    parallel = False
    scratch_bytes = 0
    if num_threads > 1:
        if kind == "matmul":
            parallel = matrix_multiplication.should_parallelize(configs, output)
        elif kind == "convolution" and image.should_parallelize_convolution(configs, output):
            parallel = True
            scratch_bytes = image.convolution_scratch_bytes(configs, output)
    name, module = get_kernel_name_and_module(
        attributes["operation"],
        configs,
        output,
        [data["dtypes"][i] for data, i in inputs],
        first(attributes["dtypes"]),
        parallel=parallel,
    )
    return name, module, parallel, scratch_bytes


def _generate_kernels(graph, num_threads, backend):
    if backend == "sonic":
        from mosaic.backends.sonic import generate_kernel
    else:
        generate_kernel = _x86_kernel
    parallel_nodes = set()
    scratch_bytes = 1
    names = {}
    modules = {}
    for node, attributes in graph.nodes(data=True):
        inputs = [(graph.nodes[pred], index) for pred, index in get_operands(graph, node)]
        name, module, parallel, scratch = generate_kernel(attributes, inputs, num_threads)
        if parallel:
            parallel_nodes.add(node)
            scratch_bytes = max(scratch_bytes, scratch)
        names[node] = name
        if module is not None:
            modules[name] = module
    module = c.Module(includes=[], members=[])
    if parallel_nodes:
        runtime = Path(__file__).parents[1] / "thread_pool.hpp"
        module.members.append(c.Text(f"struct alignas(64) MosaicScratch {{ unsigned char data[{scratch_bytes}]; }};"))
        module.members.append(c.Text(runtime.read_text()))
    for kernel in modules.values():
        module += kernel
    return names, module, parallel_nodes


@lru_cache(maxsize=16)
def _compile(source, output_path, threaded=False, backend="x86"):
    include_paths = []
    if backend == "sonic":
        from extensions.sonic import INCLUDE_DIR

        include_paths.append(INCLUDE_DIR)
    # Concurrent cache misses and still-loaded libraries must never share files.
    path = output_path / f"mosaic_{uuid4().hex}.cpp"
    path.write_text(source)
    return cdll.LoadLibrary(compile_shared_library(path, threaded=threaded, include_paths=include_paths))


class _WorkerPool:
    """Own a native pool independently of the shared-library cache."""

    def __init__(self, library, num_threads):
        self.create = library.mosaic_create_pool
        self.create.argtypes = [c_int]
        self.create.restype = c_void_p
        self.destroy = library.mosaic_destroy_pool
        self.destroy.argtypes = [c_void_p]
        self.destroy.restype = None
        self.num_threads = num_threads
        self.pid = None

    def get_handle(self):
        # This runs under the compiled model's lock.
        # Native threads do not survive fork. Start a fresh team in a child.
        pid = os.getpid()
        if self.pid != pid:
            handle = self.create(self.num_threads)
            if not handle:
                raise RuntimeError(f"Could not start a Mosaic pool with {self.num_threads} threads")
            self.handle = c_void_p(handle)
            self.pid = pid
            cleanup = finalize(self, _destroy_pool, pid, self.destroy, self.handle)
            # A daemon thread may still be inside native code at shutdown.
            cleanup.atexit = False
        return self.handle


def _destroy_pool(pid, destroy, handle):
    if os.getpid() == pid:
        destroy(handle)


def _bind_pool(kernel, pool):
    def call(*args):
        kernel(*args, pool.get_handle())

    return call


def generate_and_compile_kernels(graph, test_output_path, *, num_threads=1, backend="x86"):
    names, module, parallel_nodes = _generate_kernels(graph, num_threads, backend)
    library = _compile(str(module), test_output_path, threaded=bool(parallel_nodes), backend=backend)
    pool = _WorkerPool(library, num_threads) if parallel_nodes else None
    kernels = {}
    for node, name in names.items():
        if name is not None:
            kernel = getattr(library, name)
            kernel.restype = None
            kernels[node] = _bind_pool(kernel, pool) if node in parallel_nodes else kernel
    return pmap(kernels)


def generate_and_compile_run_model(
    graph, test_output_path, buffer_descriptor_to_buffer, *, num_threads=1, backend="x86"
):
    names, module, parallel_nodes = _generate_kernels(graph, num_threads, backend)
    pool = c.variable(c.Type("MosaicPool").pointer(), "pool")

    # A single pointer table also works for graphs with more buffers than
    # ctypes can pass as individual arguments. Token IDs and activations have
    # different element types.
    buffers = c.variable(c.Type("void*").pointer(), "buffers")
    indices = {descriptor: i for i, descriptor in enumerate(sorted(buffer_descriptor_to_buffer))}

    def pointer(node):
        data = graph.nodes[node]
        index = indices[first(data["buffer_descriptors"])]
        element = get_ctype_string_from_numpy_dtype(first(data["dtypes"]))
        return c.literal(f"static_cast<{element}*>(buffers[{index}])")

    statements = []
    for node in topological_traversal(graph):
        if names[node] is not None:
            inputs = [pointer(pred) for pred, _ in get_operands(graph, node)]
            arguments = [*inputs, pointer(node)]
            if node in parallel_nodes:
                arguments.append(pool)
            statements.append(c.Statement(c.invoke(names[node], *arguments)))
    model_name = "run_model"
    module.members.append(
        c.Function(
            return_type=c.Type("void"),
            name=c.Identifier(model_name),
            arguments=[buffers, pool] if parallel_nodes else [buffers],
            body=c.block(*statements),
        ).extern_c()
    )
    library = _compile(str(module), test_output_path, threaded=bool(parallel_nodes), backend=backend)
    run_model = library.run_model
    run_model.restype = None
    if parallel_nodes:
        run_model.argtypes = [POINTER(c_void_p), c_void_p]
        return _bind_pool(run_model, _WorkerPool(library, num_threads))
    run_model.argtypes = [POINTER(c_void_p)]
    return run_model
