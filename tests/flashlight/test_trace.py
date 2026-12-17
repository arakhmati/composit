import numpy as np
import pytest
import torch
from torch import nn

import composit as cnp
from composit.numpy.core import create_input
from composit.types import LazyTensor
import flashlight


def test_trace_is_lazy_and_uses_only_composit_operations():
    calls = []

    def read_input():
        calls.append(1)
        return np.array([[1.0, 2.0]], dtype=np.float32)

    inputs = create_input("features", read_input, (1, 2), np.float32)
    model = nn.Sequential(nn.Linear(2, 2), nn.ReLU()).eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1.0, -2.0], [3.0, 4.0]]))
        model[0].bias.fill_(1.0)

    output = flashlight.trace(model, inputs)
    assert not calls
    assert inputs.node in output.graph
    assert {type(data["operation"]).__name__ for _, data in output.graph.nodes(data=True)} == {
        "Input",
        "transpose",
        "matmul",
        "add",
        "relu",
    }
    with torch.no_grad():
        model[0].weight.zero_()
    np.testing.assert_array_equal(cnp.evaluate(output), [[0.0, 12.0]])
    assert len(calls) == 1


def test_trace_preserves_shared_branches_and_nested_outputs():
    def function(x, y, *, scale):
        z = (x + y) * scale
        return {"rows": z.sum(dim=1), "columns": z.sum(dim=0), "pair": (z, z)}

    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    y = torch.tensor([1.0, 3.0, 5.0])
    expected = function(x, y, scale=0.5)
    result = flashlight.trace(function, x, y, scale=0.5)
    assert result["pair"][0] is result["pair"][1]
    x.zero_()
    rows, columns = cnp.evaluate(result["rows"], result["columns"])
    np.testing.assert_array_equal(rows, expected["rows"])
    np.testing.assert_array_equal(columns, expected["columns"])


def test_separate_traces_do_not_alias_inputs_or_parameters():
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(2)
        first = flashlight.trace(model, torch.tensor([[3.0]]))
        model.weight.fill_(4)
        second = flashlight.trace(model, torch.tensor([[5.0]]))
    np.testing.assert_array_equal(cnp.evaluate(first + second), [[26.0]])


def test_registered_buffers_and_tensor_constants():
    class Shift(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("offset", torch.tensor([1.0, 2.0]), persistent=False)

        def forward(self, x):
            return x + self.offset - torch.tensor([0.5, 1.0])

    output = flashlight.trace(Shift(), torch.tensor([0.0, 1.0]))
    np.testing.assert_array_equal(cnp.evaluate(output), [0.5, 2.0])


def test_parameter_and_argument_with_the_same_name():
    class Offset(nn.Module):
        def __init__(self):
            super().__init__()
            self.x = nn.Parameter(torch.tensor([5.0, 7.0]))

        def forward(self, x):
            return x + self.x

    output = flashlight.trace(Offset(), torch.tensor([1.0, 2.0]))
    np.testing.assert_array_equal(cnp.evaluate(output), [6.0, 9.0])


def test_mixed_precision_and_complex_inputs():
    x = torch.tensor([1.0, 2.0])
    y = x.double()
    z = torch.tensor([3 + 4j])
    outputs = flashlight.trace(lambda x, y, z: (-x, -y, z.abs()), x, y, z)
    for actual, expected in zip(cnp.evaluate(*outputs), (-x, -y, z.abs()), strict=True):
        np.testing.assert_array_equal(actual, expected.numpy(), strict=True)


def test_tensor_operations():
    def function(x):
        return (
            x.sin() + x.cos() - x.tanh(),
            x.log().exp().sqrt().reciprocal(),
            (-x).abs().square() + x**3,
            1.5 - x,
            x @ x.T,
            x.var(0, unbiased=False),
            x.mean((0, 1), keepdim=True),
            x.amax(-1),
            x.max(dim=0).values,
            torch.softmax(x, dim=1),
        )

    x = torch.linspace(0.2, 1.5, 12).reshape(3, 4)
    actual = flashlight.trace(function, x)
    assert all(isinstance(t, LazyTensor) for t in actual)
    for result, expected in zip(cnp.evaluate(*actual), function(x), strict=True):
        np.testing.assert_allclose(result, expected.numpy(), atol=1e-6, rtol=1e-5, strict=True)


def test_indexing_split_and_concatenation():
    def function(x):
        left, right = x.split([2, 3], dim=-1)
        return torch.cat((right, left), dim=1), x[:, 0], x[:, 1], x[1:, ::2], x[0].expand(2, -1)

    x = torch.arange(15).reshape(3, 5)
    actual = flashlight.trace(function, x)
    for result, expected in zip(cnp.evaluate(*actual), function(x), strict=True):
        np.testing.assert_array_equal(result, expected.numpy(), strict=True)


def test_embedding_and_type_promotion():
    model = nn.Embedding.from_pretrained(torch.arange(18, dtype=torch.float32).reshape(6, 3))
    ids = torch.tensor([[2, 1, 2], [3, 5, 0]])
    np.testing.assert_array_equal(cnp.evaluate(flashlight.trace(model, ids)), model(ids).numpy())

    def function(x):
        return x / 2, x + 0.25, x.double(), x.sum(dtype=torch.int32), torch.cat((x, x.float()))

    result = flashlight.trace(function, ids)
    for actual, expected in zip(cnp.evaluate(*result), function(ids), strict=True):
        np.testing.assert_array_equal(actual, expected.numpy(), strict=True)


@pytest.mark.parametrize(
    "model, operation",
    [
        (torch.floor, "aten.floor"),
        (lambda x: x.max(dim=0).indices, "aten.max"),
        (nn.GELU(approximate="tanh"), "aten.gelu"),
        (nn.Conv2d(2, 4, 3, groups=2), "aten.conv2d"),
        (lambda x: torch.nn.functional.scaled_dot_product_attention(x, x, x, is_causal=True), "attention"),
    ],
)
def test_unsupported_operations_fail_during_trace(model, operation):
    with pytest.raises(flashlight.UnsupportedOperation, match=operation):
        flashlight.trace(model, torch.ones(1, 2, 4, 4))


def test_input_mutation_is_rejected():
    x = torch.tensor([-1.0, 2.0])
    with pytest.raises(flashlight.UnsupportedOperation, match="USER_INPUT_MUTATION"):
        flashlight.trace(nn.ReLU(inplace=True), x)
    torch.testing.assert_close(x, torch.tensor([-1.0, 2.0]))


def test_unsupported_input_dtype():
    with pytest.raises(flashlight.UnsupportedOperation, match="bfloat16"):
        flashlight.trace(torch.relu, torch.ones(2, dtype=torch.bfloat16))
