import codegen as c
from composit.introspection import class_name
from composit.numpy.core import get_operands

PANEL_WIDTH = 32


def mark_frozen_panels(graph, frozen, outputs):
    """A single physical layout must serve every use of each frozen weight."""

    def projection_only(weight, consumer):
        operation = graph.nodes[consumer]["operation"]
        if class_name(operation) != "matmul":
            return False
        operands = tuple(n for n, _ in get_operands(graph, consumer))
        return operands[1] == weight and operands.count(weight) == 1

    for node in frozen - outputs:
        if node not in graph:
            continue
        shape = graph.nodes[node]["shapes"][0]
        if len(shape) != 2 or shape[0] < 192 or shape[1] < 256 or shape[1] % PANEL_WIDTH:
            continue
        consumers = graph.succ[node]
        if consumers and all(projection_only(node, consumer) for consumer in consumers):
            k, n = shape
            graph = graph.add_node(
                node, packing="projection", packed_columns=PANEL_WIDTH, initializer=f"sonic_pack_{k}_{n}"
            )
    return graph


def initializer(attributes):
    k, n = attributes["shapes"][0]
    name = attributes["initializer"]
    columns = attributes["packed_columns"]
    code = f"""
extern "C" void {name}(const float* input, float* output) {{
    sonic::projection::prepare<{k}, {n}, {columns}>(input, output);
}}"""
    return c.Module(includes=[c.Include("sonic/projection.hpp")], members=[c.Text(code)])


def validate(left, right, output):
    if len(left) < 2 or len(right) < 2 or left[-1] != right[-2]:
        raise ValueError(f"Incompatible matrix dimensions: {left} @ {right}")
    if output != left[:-1] + right[-1:] or len(right) > len(left):
        raise ValueError("Sonic matmul requires the output batch dimensions to match the left operand")
    # Each right batch axis must either select the matching left axis or broadcast.
    for a, b in zip(reversed(left[:-2]), reversed(right[:-2])):
        if b != 1 and b != a:
            raise ValueError(f"Incompatible matmul batch dimensions: {left[:-2]} and {right[:-2]}")
