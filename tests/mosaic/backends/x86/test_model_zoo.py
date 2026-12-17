"""Check native execution independently of Composit's Python operators."""

import numpy as np
import pytest
import torch

import composit as cnp
from composit.numpy.core import Input
from model_zoo import bert
import mosaic
from mosaic.backends.x86.passes import generate_and_compile
from .benchmark_model_zoo import MODELS, as_numpy, as_parameters, build_case


def test_generated_bert_parameters(tmp_path):
    arrays = bert.create_parameters(num_encoders=1, hidden_size=16, vocab_size=32, num_question_answering_labels=2)
    parameters = as_parameters(arrays)
    ids = cnp.asarray(np.array([[1, 3, 5]], dtype=np.int64))
    types = cnp.asarray(np.zeros((1, 3), dtype=np.int64))
    output = bert.bert_for_question_answering(ids, types, None, parameters, num_encoders=1, head_size=8)
    run = mosaic.compile(output, output_path=tmp_path, constants=parameters.values())
    np.testing.assert_allclose(run(), cnp.nn.evaluate(output), atol=1e-5, rtol=1e-5, strict=True)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("backend", ["x86", "sonic"])
def test_native_matches_pytorch(name, backend, tmp_path, monkeypatch, benchmark):
    with torch.no_grad():
        model, parameters, reference = build_case(name, small=True)
        expected = as_numpy(reference())

    def unexpected_python_operation(operation, *args):
        pytest.fail(f"Mosaic fell back to the Python operation {type(operation).__name__}")

    # Input callbacks supply the arrays. Every computation must run in native code.
    operations = {type(data["operation"]) for _, data in model.graph.nodes(data=True)}
    for operation in operations - {Input}:
        monkeypatch.setattr(operation, "__call__", unexpected_python_operation)

    if backend == "sonic":

        def unexpected_x86_kernel(*args, **kwargs):
            pytest.fail("Sonic fell back to a Mosaic x86 kernel")

        monkeypatch.setattr(generate_and_compile, "_x86_kernel", unexpected_x86_kernel)
    run = mosaic.compile(model, output_path=tmp_path, constants=parameters.values(), backend=backend)
    output = benchmark.pedantic(run, rounds=17, warmup_rounds=3)
    np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-4, equal_nan=False, strict=True)
