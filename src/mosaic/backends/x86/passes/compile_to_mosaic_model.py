from composit.multidigraph import compose_all
from composit.numpy.core import Input
from mosaic.backends.x86.passes.create_buffers import create_buffers
from mosaic.backends.x86.passes.generate_and_compile import generate_and_compile_run_model, generate_and_compile_kernels
from mosaic.backends.x86.passes.insert_tilize_and_untilize_operations import insert_tilize_and_untilize_operations
from mosaic.backends.x86.types import (
    ModelWithKernelFusion,
    ModelWithoutKernelFusion,
)
from mosaic.tilelab.tile import create_tile_config
from mosaic.tilelab.tile_view import propagate_tile_views


def propagate_tile_config(graph, input_var_to_scheme):
    tile_views = propagate_tile_views(graph, inputs=input_var_to_scheme)
    for (node, output_index), tile_view in tile_views:
        shape = graph.nodes[node]["shapes"][output_index]
        if any(dim == 0 for dim in shape):
            raise NotImplementedError("Native kernels require non-empty tensors")
        if tile_view.shape != shape:
            raise NotImplementedError(f"Native layout for {node.name} has shape {tile_view.shape}, expected {shape}")
        graph = graph.add_node(node, tile_configs=(create_tile_config(tile_view),))
    return graph


def compile_to_mosaic_model(
    *output_vars,
    input_var_to_scheme,
    output_path,
    reuse_buffers: bool,
    fuse_kernels: bool,
    num_threads: int = 1,
    backend: str = "x86",
):
    if backend not in ("x86", "sonic"):
        raise ValueError(f"Unknown Mosaic backend {backend!r}. Expected 'x86' or 'sonic'.")
    graph = output_vars[0].graph
    if len(output_vars) > 1:
        # Composit identifies nodes by name. Reject conflicting input bindings
        # before composition can silently replace an earlier output's input.
        inputs = {}
        for var in output_vars:
            for node, data in var.graph.nodes(data=True):
                operation = data["operation"]
                if not isinstance(operation, Input):
                    continue
                # Numeric literals are named by value and dtype across graphs.
                if data["shapes"][0] == () and node.name.startswith("scalar_"):
                    continue
                if inputs.setdefault(node, operation) is not operation:
                    raise ValueError(f"Multiple input bindings for {node.name}. Use unique input names.")
        graph = compose_all(*(var.graph for var in output_vars))
    if any(len(data["shapes"]) != 1 for _, data in graph.nodes(data=True)):
        raise NotImplementedError("Native kernels currently require one output per operation")
    outputs = {var.node for var in output_vars}
    if backend == "sonic":
        from mosaic.backends.sonic import validate_graph
        from mosaic.backends.sonic.fusion import fuse

        validate_graph(graph, input_var_to_scheme)
        if fuse_kernels:
            graph = fuse(graph, outputs)
    else:
        graph = propagate_tile_config(graph, input_var_to_scheme)
    outputs = {output.node for output in output_vars}
    # Default atomic tiles are already contiguous. Their input and output
    # layout conversions would copy the entire model for no change of order.
    if input_var_to_scheme:
        graph = insert_tilize_and_untilize_operations(graph, outputs)
    output_path.mkdir(parents=True, exist_ok=True)
    graph, buffer_descriptor_to_buffer = create_buffers(
        graph, reuse_buffers, outputs=outputs if not input_var_to_scheme else ()
    )

    if fuse_kernels:
        run_model = generate_and_compile_run_model(
            graph, output_path, buffer_descriptor_to_buffer, num_threads=num_threads, backend=backend
        )
        return ModelWithKernelFusion(
            graph=graph,
            run_model=run_model,
            buffer_descriptor_to_buffer=buffer_descriptor_to_buffer,
        )

    node_to_run_kernel = generate_and_compile_kernels(graph, output_path, num_threads=num_threads, backend=backend)
    return ModelWithoutKernelFusion(
        graph=graph,
        node_to_run_kernel=node_to_run_kernel,
        buffer_descriptor_to_buffer=buffer_descriptor_to_buffer,
    )
