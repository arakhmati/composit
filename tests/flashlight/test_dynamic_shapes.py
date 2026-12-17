import numpy as np
import pytest
import torch
from torch import nn
from torch.export import Dim

import composit as cnp
from composit.numpy.core import create_input
import flashlight
from flashlight import tracer


def test_reuse_export_and_snapshot_weights(monkeypatch):
    model = nn.Linear(4, 3).eval()
    example = torch.randn(2, 5, 4)
    batch, length = Dim("batch", min=1, max=8), Dim("length", min=2, max=16)
    run = flashlight.trace(model, example, dynamic_shapes={"input": {0: batch, 1: length}})

    xs = [torch.randn(1, 3, 4), torch.randn(4, 7, 4), torch.randn(1, 3, 4)]
    with torch.no_grad():
        expected = [model(x).numpy() for x in xs]
        model.weight.zero_()
        model.bias.zero_()

    def unexpected_call(*args, **kwargs):
        pytest.fail("Reusing a trace must not rerun PyTorch or export again")

    monkeypatch.setattr(torch.export, "export", unexpected_call)
    monkeypatch.setattr(model, "forward", unexpected_call)
    outputs = [run(x) for x in xs]
    xs[0].zero_()
    for result, reference in zip(cnp.evaluate(*outputs), expected, strict=True):
        np.testing.assert_allclose(result, reference, atol=1e-6, rtol=1e-5, strict=True)


def test_output_mutation_cannot_change_shared_weights_or_cloned_inputs():
    class Scale(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor([3.0]))
            self.register_buffer("bias", torch.tensor([2.0]))

        def forward(self, x):
            return x * self.weight + self.bias, self.weight.clone(), self.bias, x.clone()

    run = flashlight.trace(Scale(), torch.ones(8, 1), dynamic_shapes=({0: Dim("batch", min=1)},))
    x = torch.ones(2, 1)
    _, weight, bias, cloned = run.forward(x)
    for output in (weight, bias, cloned):
        output.fill(0)
    torch.testing.assert_close(x, torch.ones_like(x))
    _, lazy_weight, lazy_bias, _ = run(x)
    cnp.evaluate(lazy_weight).fill(0)
    assert not cnp.evaluate(lazy_bias).flags.writeable
    np.testing.assert_array_equal(run.forward(x, exact_shape=True)[0], np.full((2, 1), 5.0))


def test_dimension_arithmetic_reshape_and_broadcast():
    def function(x):
        batch, length, width = x.shape
        return {
            "flat": x.view(batch * length, width),
            "expanded": x[:, :1, :].expand(-1, length, -1),
            "average": x.sum(dim=1) / length,
            "length": length,
        }

    shapes = ({0: Dim("batch", min=1), 1: Dim("length", min=2)},)
    run = flashlight.trace(function, torch.randn(2, 4, 3), dynamic_shapes=shapes)
    for shape in ((1, 5, 3), (3, 7, 3)):
        x = torch.randn(shape)
        actual = run(x)
        expected = function(x)
        assert actual["length"] == expected["length"]
        for key in ("flat", "expanded", "average"):
            assert actual[key].shape == tuple(expected[key].shape)
            np.testing.assert_allclose(cnp.evaluate(actual[key]), expected[key].numpy(), atol=1e-6, strict=True)


def test_shared_dimensions_and_keyword_arguments():
    def difference(x, *, y):
        return x - y

    batch = Dim("batch", min=1, max=5)
    example = torch.randn(2, 4)
    # Reusing an example must not cause export to alias the two placeholders.
    run = flashlight.trace(difference, example, y=example, dynamic_shapes={"x": {0: batch}, "y": {0: batch}})
    left, right = torch.randn(3, 4), torch.randn(3, 4)
    np.testing.assert_array_equal(cnp.evaluate(run(left, y=right)), (left - right).numpy())
    with pytest.raises(ValueError, match="shape constraints"):
        run(left, y=right[:1])


def test_shape_collection_and_nested_inputs():
    def function(inputs):
        x = inputs["x"].unsqueeze(1).squeeze(1)
        return x.split([x.shape[0] - 1, 1])

    example = torch.rand(3, 4)
    shapes = torch.export.ShapesCollection()
    shapes[example] = {0: Dim("batch", min=3)}
    run = flashlight.trace(function, {"x": example}, dynamic_shapes=shapes)
    inputs = {"x": torch.rand(6, 4)}
    for actual, expected in zip(run(inputs), function(inputs), strict=True):
        np.testing.assert_array_equal(cnp.evaluate(actual), expected.numpy())


def test_check_input_contract():
    run = flashlight.trace(torch.sin, torch.rand(3, 4), dynamic_shapes=({0: Dim("batch", min=2, max=6)},))
    for shape in ((1, 4), (7, 4), (3, 5), (3, 4, 1)):
        with pytest.raises(ValueError):
            run(torch.rand(shape))
    with pytest.raises(ValueError, match="dtype"):
        run(torch.rand(3, 4, dtype=torch.float64))


def test_shape_dependent_branch_is_guarded():
    def function(x):
        return x + 1 if x.shape[0] % 2 == 0 else x - 1

    run = flashlight.trace(function, torch.ones(6, 4), dynamic_shapes=({0: Dim.AUTO},))
    np.testing.assert_array_equal(cnp.evaluate(run(torch.ones(4, 4))), np.full((4, 4), 2))
    with pytest.raises(ValueError, match="shape constraints"):
        run(torch.ones(3, 4))
    with pytest.raises(ValueError, match="shape constraints"):
        run.forward(torch.ones(3, 4))


def test_branch_on_singleton_batch_is_guarded():
    def function(x):
        return x + 1 if x.shape[0] > 1 else x - 1

    run = flashlight.trace(function, torch.ones(4, 4), dynamic_shapes=({0: Dim("batch", min=1, max=7)},))
    with pytest.raises(ValueError, match="shape constraints"):
        run(torch.ones(1, 4))


def test_derived_dimension_without_a_reshape():
    groups = Dim("groups", min=2, max=6)
    run = flashlight.trace(torch.sin, torch.ones(6, 4), dynamic_shapes=({0: 2 * groups},))
    assert run(torch.ones(8, 4)).shape == (8, 4)
    with pytest.raises(ValueError, match="shape constraints"):
        run(torch.ones(7, 4))


def test_derived_dimension_and_reshape():
    def pairs(x):
        return x.reshape(x.shape[0] // 2, 2, -1)

    groups = Dim("groups", min=2, max=6)
    run = flashlight.trace(pairs, torch.randn(6, 4), dynamic_shapes=({0: 2 * groups},))
    x = torch.randn(8, 4)
    np.testing.assert_array_equal(cnp.evaluate(run(x)), pairs(x).numpy())
    with pytest.raises(ValueError):
        run(torch.randn(7, 4))


def test_dynamic_image_sizes():
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
    shapes = ({0: Dim("batch", min=1), 2: Dim("height", min=3), 3: Dim("width", min=3)},)
    run = flashlight.trace(model, torch.randn(2, 3, 5, 7), dynamic_shapes=shapes)
    x = torch.randn(1, 3, 7, 8)
    np.testing.assert_allclose(cnp.evaluate(run(x)), model(x).detach().numpy(), atol=1e-6, strict=True)


def test_dynamic_lazy_input_is_not_evaluated_during_binding():
    run = flashlight.trace(nn.Flatten(), torch.ones(2, 3, 4), dynamic_shapes=({0: Dim("batch")},))
    calls = []

    def load():
        calls.append(1)
        return np.arange(60, dtype=np.float32).reshape(5, 3, 4)

    flat = run(create_input("features", load, (5, 3, 4), np.float32))
    assert not calls
    assert flat.shape == (5, 12)
    np.testing.assert_array_equal(cnp.evaluate(flat), np.arange(60).reshape(5, 12))
    assert calls == [1]


def test_unsupported_operation_fails_at_export():
    with pytest.raises(flashlight.UnsupportedOperation, match="aten.floor"):
        flashlight.trace(torch.floor, torch.ones(2, 4), dynamic_shapes=({0: Dim("batch")},))


def test_forward_dispatch_and_shared_weights(monkeypatch):
    model = nn.Linear(4, 3).eval()
    shapes = ({0: Dim("batch", min=1, max=16), 1: Dim("length", min=2, max=12)},)
    inputs = [torch.randn(b, n, 4) for b, n in [(2, 5), (6, 7), (1, 7), (10, 5), (6, 7)]]
    with torch.no_grad():
        expected = [model(x).numpy() for x in inputs]

    lowered = []
    original = tracer._lower_graph

    def record_graph(graph, values, spec):
        lowered.append(tuple(values.values()))
        return original(graph, values, spec)

    monkeypatch.setattr(tracer, "_lower_graph", record_graph)
    run = flashlight.trace(model, torch.randn(8, 5, 4), dynamic_shapes=shapes)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()

    for x, reference in zip(inputs, expected, strict=True):
        result = run.forward(x)
        np.testing.assert_allclose(result, reference, atol=1e-6, strict=True)
    exact = run.forward(inputs[0], exact_shape=True)
    np.testing.assert_allclose(exact, expected[0], atol=1e-6, strict=True)
    assert [x.shape for weight, bias, x in lowered] == [(8, 5, 4), (6, 7, 4), (10, 5, 4), (2, 5, 4)]
    lazy = run(inputs[0])
    np.testing.assert_allclose(cnp.evaluate(lazy), expected[0], atol=1e-6, strict=True)
    assert all(weight is lowered[0][0] and bias is lowered[0][1] for weight, bias, x in lowered)


def test_smaller_forward_uses_only_real_rows(monkeypatch):
    def function(x):
        return {"centered": x - x.mean(0), "probabilities": x.softmax(0), "transpose": x.T}

    run = flashlight.trace(function, torch.rand(8, 4), dynamic_shapes=({0: Dim("batch", min=1, max=8)},))

    def unexpected_lowering(*args):
        pytest.fail("Smaller batches should reuse the original graph")

    monkeypatch.setattr(tracer, "_lower_graph", unexpected_lowering)
    for batch in (3, 8, 1, 5):
        x = torch.randn(batch, 4)
        actual = run.forward(x)
        for key, expected in function(x).items():
            np.testing.assert_allclose(actual[key], expected.numpy(), atol=1e-6, strict=True)
    with pytest.raises(ValueError):
        run.forward(torch.rand(9, 4))


def test_forward_recomputes_batch_dependent_constants():
    def function(x):
        return x / x.shape[0], x.shape[0]

    run = flashlight.trace(function, torch.ones(8, 4), dynamic_shapes=({0: Dim("batch", min=1)},))
    output, size = run.forward(torch.ones(2, 4))
    assert size == 2
    np.testing.assert_array_equal(output, np.full((2, 4), 0.5))


def test_smaller_forward_reads_shared_lazy_input_once():
    batch = Dim("batch", min=1, max=8)
    example = torch.ones(8, 4)
    run = flashlight.trace(lambda x, y: x - y, example, example, dynamic_shapes=({0: batch}, {0: batch}))
    calls = []

    def load():
        calls.append(1)
        return np.full((3, 4), len(calls), dtype=np.float32)

    inputs = create_input("features", load, (3, 4), np.float32)
    np.testing.assert_array_equal(run.forward(inputs, inputs), np.zeros((3, 4)))
    assert calls == [1]
    assert len(run._graphs) == 1


@pytest.mark.parametrize("shape,options", [((8, 3, 5, 7), {}), ((8, 5, 7), {"exact_shape": True})])
def test_forward_uses_exact_graph_for_images(shape, options):
    run = flashlight.trace(torch.sin, torch.rand(shape), dynamic_shapes=({0: Dim("batch", min=1)},))
    for _ in range(2):
        x = torch.rand(2, *shape[1:])
        np.testing.assert_allclose(run.forward(x, **options), x.sin().numpy(), atol=1e-6)
    assert len(run._graphs) == 2


def test_exact_shape_builds_once_then_serves_smaller_batches(monkeypatch):
    run = flashlight.trace(torch.sin, torch.rand(8, 4), dynamic_shapes=({0: Dim("batch", min=1)},))
    used = []
    evaluate = tracer._ForwardGraph.__call__

    def record_graph(graph, flat):
        used.append(graph)
        return evaluate(graph, flat)

    monkeypatch.setattr(tracer._ForwardGraph, "__call__", record_graph)
    x = torch.rand(3, 4)
    run.forward(x)
    run.forward(x, exact_shape=True)
    run.forward(x, exact_shape=True)
    run.forward(x)
    run.forward(x[:2])
    assert [graph.tensors[0].shape[0] for graph in used] == [8, 3, 3, 3, 3]
    assert all(graph is used[1] for graph in used[2:])
