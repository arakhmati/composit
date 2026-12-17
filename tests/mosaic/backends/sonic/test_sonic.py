import numpy as np
import pytest
import torch

import composit as cnp
from composit.numpy.core import Input
import flashlight
import mosaic


def test_query_projection(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 5, 16), dtype=np.float32)
    w = rng.standard_normal((16, 16), dtype=np.float32)
    b = rng.standard_normal(16, dtype=np.float32)
    weight, bias = cnp.asarray(w), cnp.asarray(b)
    product = cnp.asarray(x) @ weight
    query = cnp.transpose(cnp.reshape(product + bias, (2, 5, 2, 8)), (0, 2, 1, 3))

    def unexpected_python_operation(operation, *args):
        pytest.fail(f"Sonic fell back to the Python operation {type(operation).__name__}")

    operations = {type(data["operation"]) for _, data in query.graph.nodes(data=True)}
    for operation in operations - {Input}:
        monkeypatch.setattr(operation, "__call__", unexpected_python_operation)

    run = mosaic.compile(product, query, output_path=tmp_path, backend="sonic", constants=[weight, bias])
    expected_product, frozen_bias = x @ w, b.copy()
    first = run()
    # Frozen weights survive mutation. The second call must clear its accumulators
    # and leave the first call's returned arrays intact.
    x *= -1
    w.fill(0)
    b.fill(0)
    second = run()
    for (raw, projected), expected in [(first, expected_product), (second, -expected_product)]:
        expected_query = (expected + frozen_bias).reshape(2, 5, 2, 8).transpose(0, 2, 1, 3)
        np.testing.assert_allclose(raw, expected, rtol=1e-5, atol=1e-6, strict=True)
        np.testing.assert_allclose(projected, expected_query, rtol=1e-5, atol=1e-6, strict=True)


def test_flashlight_linear(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = torch.nn.Linear(7, 8).eval()
        inputs = torch.randn(3, 7)
    actual = mosaic.evaluate(flashlight.trace(model, inputs), backend="sonic", output_path=tmp_path)
    np.testing.assert_allclose(actual, model(inputs).detach().numpy(), rtol=1e-5, atol=1e-6, strict=True)


def test_elementwise_odd_width(tmp_path):
    a, b = np.random.default_rng(13).random((2, 3, 5), dtype=np.float32)
    x, y = cnp.asarray(a), cnp.asarray(b)
    result = cnp.sqrt(cnp.exp(x + y)) + x
    actual = mosaic.evaluate(result, backend="sonic", output_path=tmp_path)
    np.testing.assert_allclose(actual, np.sqrt(np.exp(a + b)) + a, rtol=1e-6, strict=True)


@pytest.mark.parametrize("batch, width, fused", [((3,), 5, False), ((2, 3), 8, True)])
def test_batched_matmul(tmp_path, batch, width, fused):
    rng = np.random.default_rng(11)
    left = rng.standard_normal((*batch, 3, 7), dtype=np.float32)
    right = rng.standard_normal((*batch, 7, width), dtype=np.float32)
    product = cnp.asarray(left) @ cnp.asarray(right)
    actual = mosaic.evaluate(product, backend="sonic", output_path=tmp_path, fuse_kernels=fused)
    np.testing.assert_allclose(actual, left @ right, rtol=1e-5, atol=1e-6, strict=True)


def test_unknown_backend(tmp_path):
    x = cnp.asarray(np.ones(3, dtype=np.float32))
    for build in (mosaic.compile, mosaic.evaluate):
        with pytest.raises(ValueError, match="backend"):
            build(x + x, backend="unknown", output_path=tmp_path)


def test_unsupported_graph_stops_before_compilation(tmp_path, monkeypatch):
    from mosaic.backends.x86.passes import generate_and_compile

    def unexpected_compiler(*args, **kwargs):
        pytest.fail("An unsupported graph reached the native compiler")

    monkeypatch.setattr(generate_and_compile, "compile_shared_library", unexpected_compiler)
    x = cnp.asarray(np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="input tensor"):
        mosaic.compile(cnp.sqrt(x + x), constants=[x + x], backend="sonic", output_path=tmp_path)
    for expr in (cnp.reshape(x, (3, 2), order="F"), cnp.max(x, initial=100), cnp.sum(x, where=False)):
        with pytest.raises(NotImplementedError, match="Sonic"):
            mosaic.compile(expr, backend="sonic", output_path=tmp_path)
    for build in (mosaic.compile, mosaic.evaluate):
        with pytest.raises(NotImplementedError, match="Sonic.*sin"):
            build(cnp.sqrt(x) + cnp.sin(x), backend="sonic", output_path=tmp_path)
        with pytest.raises(NotImplementedError, match="float32"):
            build(cnp.exp(cnp.asarray(np.ones(3, dtype=np.float64))), backend="sonic", output_path=tmp_path)
        with pytest.raises(NotImplementedError, match="tile"):
            build(x + x, backend="sonic", input_var_to_scheme={x: ()}, output_path=tmp_path)


@pytest.mark.parametrize("fuse_kernels", [True, False])
def test_threaded_broadcast_product(tmp_path, monkeypatch, fuse_kernels):
    from mosaic.backends.x86.passes import generate_and_compile

    rng = np.random.default_rng(14)
    a = rng.standard_normal((2, 3, 64, 128), dtype=np.float32)
    b = rng.standard_normal((2, 1, 128, 64), dtype=np.float32)
    output = cnp.asarray(a) @ cnp.asarray(b)

    def unexpected_kernel(*args, **kwargs):
        pytest.fail("Sonic must handle the entire graph")

    monkeypatch.setattr(generate_and_compile, "_x86_kernel", unexpected_kernel)
    run = mosaic.compile(output, output_path=tmp_path, backend="sonic", fuse_kernels=fuse_kernels, num_threads=3)
    for _ in range(3):
        np.testing.assert_allclose(run(), a @ b, atol=2e-5, rtol=1e-5, strict=True)
        a *= -1
