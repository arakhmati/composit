from collections import Counter, defaultdict
import math

from loguru import logger
from pyrsistent import pmap, pvector
from toolz import first

from composit.introspection import class_name
from composit.multidigraph import topological_traversal
from composit.numpy.core import Input, get_operands

from mosaic.aligned_array import create_aligned_array
from mosaic.backends.x86.types import (
    BufferDescriptor,
    Buffer,
)
from mosaic.passes.inspect import format_bytes


def buffer_descriptor_factory():
    buffer_id = 0

    def create_buffer_descriptor(dtype):
        nonlocal buffer_id
        buffer_descriptor = BufferDescriptor(name=f"intermediate_buffer_descriptor_{buffer_id}_{dtype}")
        buffer_id += 1
        return buffer_descriptor

    return create_buffer_descriptor


def populate_buffer_descriptors(graph, reuse_buffers=False, *, outputs=()):
    """Reuse storage only after the last read, including reads from reshape aliases."""
    create_descriptor = buffer_descriptor_factory()
    free = defaultdict(list)
    users = Counter()
    buffer_dtypes = {}
    capacities = defaultdict(int)
    for node in topological_traversal(graph):
        attributes = graph.nodes[node]
        dtype = first(attributes["dtypes"])
        operation = attributes["operation"]
        volume = math.prod(first(attributes["shapes"]))
        inputs = [first(graph.nodes[source]["buffer_descriptors"]) for source, _ in get_operands(graph, node)]
        if class_name(operation) == "reshape":
            descriptor = inputs[0]
        elif reuse_buffers and not isinstance(operation, Input) and free[dtype]:
            # Reuse the smallest slot that fits. If all are too small, grow
            # the largest one so the plan needs the least additional space.
            descriptor = min(free[dtype], key=lambda slot: (capacities[slot] < volume, abs(capacities[slot] - volume)))
            free[dtype].remove(descriptor)
        else:
            descriptor = create_descriptor(dtype)
        graph = graph.add_node(node, buffer_descriptors=(descriptor,))
        # Keep supplied inputs and requested outputs alive, even for a
        # requested intermediate that also has downstream consumers.
        users[descriptor] += max(1, graph.out_degree(node))
        if node in outputs or isinstance(operation, Input):
            users[descriptor] += 1
        for source in inputs:
            users[source] -= 1
            if users[source] == 0 and reuse_buffers:
                free[buffer_dtypes[source]].append(source)
        buffer_dtypes[descriptor] = dtype
        capacities[descriptor] = max(capacities[descriptor], volume)
    return graph


def iterate_buffer_descriptors_to_nodes(graph):
    buffer_descriptor_to_nodes = {}
    for node, attributes in graph.nodes(data=True):
        buffer_descriptor = first(attributes["buffer_descriptors"])
        nodes = buffer_descriptor_to_nodes.setdefault(buffer_descriptor, [])
        nodes.append(node)
    buffer_descriptor_to_nodes = pmap(
        {buffer_descriptor: pvector(nodes) for buffer_descriptor, nodes in buffer_descriptor_to_nodes.items()}
    )
    return buffer_descriptor_to_nodes


def size_buffers(graph):
    buffer_descriptor_to_size = {}
    for buffer_descriptor, nodes in iterate_buffer_descriptors_to_nodes(graph).items():
        for node in nodes:
            attributes = graph.nodes[node]
            shapes = attributes["shapes"]
            assert len(shapes) == 1
            shape = shapes[0]

            dtypes = attributes["dtypes"]
            assert len(dtypes) == 1
            dtype = dtypes[0]

            num_bytes = math.prod(shape)
            current_num_bytes, current_dtype = buffer_descriptor_to_size.setdefault(buffer_descriptor, (0, None))
            if current_dtype is not None:
                assert current_dtype == dtype

            if num_bytes > current_num_bytes:
                buffer_descriptor_to_size[buffer_descriptor] = (num_bytes, dtype)

    buffer_descriptor_to_size = pmap(buffer_descriptor_to_size)
    logger.info(
        "Total Memory Used: "
        f"{format_bytes(sum(size * dtype.itemsize for size, dtype in buffer_descriptor_to_size.values()))}"
    )
    return buffer_descriptor_to_size


def allocate_buffers(graph):
    buffer_descriptor_to_size = size_buffers(graph)
    buffer_descriptor_to_buffer = {}
    for buffer_descriptor, (size, dtype) in buffer_descriptor_to_size.items():
        array = create_aligned_array((size,), dtype=dtype, alignment=64)
        array[:] = 0
        buffer_descriptor_to_buffer[buffer_descriptor] = Buffer(array=array)
    buffer_descriptor_to_buffer = pmap(buffer_descriptor_to_buffer)
    return buffer_descriptor_to_buffer


def create_buffers(graph, reuse_buffers, *, outputs=()):
    graph = populate_buffer_descriptors(graph, reuse_buffers=reuse_buffers, outputs=outputs)
    buffer_descriptor_to_buffer = allocate_buffers(graph)
    return graph, buffer_descriptor_to_buffer
