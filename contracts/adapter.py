"""Run one trusted PromptC observation against this checkout."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import composit as cnp  # noqa: E402


def tensor(given, key):
    return cnp.asarray(np.asarray(given[key], dtype=np.float32), name=key)


def shared_projection(given):
    product = tensor(given, "x") @ tensor(given, "weight")
    raw, output = cnp.evaluate(product, product + tensor(given, "bias"))
    return dict(product=raw.tolist(), output=output.tolist(), shape=output.shape, dtype=str(output.dtype))


def matmul_gradients(given):
    x, weight = tensor(given, "x"), tensor(given, "weight")
    gradients = cnp.nn.chain_rule({x @ weight: tensor(given, "incoming")}, [x, weight])
    dx, dw = cnp.evaluate(*gradients)
    return dict(dx=dx.tolist(), dw=dw.tolist())


def shared_gradient(given):
    x = tensor(given, "x")
    (dx,) = cnp.nn.chain_rule({x * x: tensor(given, "incoming")}, [x])
    return dict(dx=cnp.evaluate(dx).tolist())


def stable_softmax(given):
    output = cnp.evaluate(cnp.nn.softmax(tensor(given, "logits"), axis=given["axis"]))
    return dict(probabilities=output.tolist(), dtype=str(output.dtype))


def compiled_projection(given):
    import mosaic

    x = np.asarray(given["x"], dtype=np.float32)
    weight = np.asarray(given["weight"], dtype=np.float32)
    frozen = cnp.asarray(weight, name="weight")
    product = cnp.asarray(x, name="x") @ frozen
    with TemporaryDirectory() as folder:
        run = mosaic.compile(product, backend=given["backend"], constants=[frozen], output_path=Path(folder))
        first = run()
        x *= -1
        weight.fill(0)
        second = run()
        return dict(first=first.tolist(), second=second.tolist(), dtype=str(second.dtype))


def evaluate_matmul(given):
    x = cnp.asarray(np.ones((given["rows"], given["inner"]), dtype=np.float32), name="x")
    weight = cnp.asarray(np.ones((given["inner"], given["columns"]), dtype=np.float32), name="weight")
    product = x @ weight
    for _ in range(given["warmup"]):
        cnp.evaluate(product)
    samples = []
    for _ in range(given["repeats"]):
        start = perf_counter_ns()
        output = cnp.evaluate(product)
        samples.append((perf_counter_ns() - start) / 1_000_000)
    return dict(
        rows=x.shape[0],
        inner=x.shape[1],
        columns=weight.shape[1],
        shape=output.shape,
        sum=float(output.sum()),
        samples_ms=samples,
    )


CASES = {
    ("scenario", "shared_projection"): shared_projection,
    ("scenario", "matmul_gradients"): matmul_gradients,
    ("scenario", "shared_gradient"): shared_gradient,
    ("scenario", "stable_softmax"): stable_softmax,
    ("scenario", "compiled_projection"): compiled_projection,
    ("performance", "evaluate_matmul"): evaluate_matmul,
}


if __name__ == "__main__":
    request = json.load(sys.stdin)
    observe = CASES[request["kind"], request["name"]]
    json.dump(observe(request["given"]), sys.stdout, allow_nan=False)
