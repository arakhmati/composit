"""Compare warmed LibTorch and Sonic CPU forwards using native steady clocks."""

import argparse
import ctypes
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.cpp_extension import include_paths, library_paths

from .benchmark_model_zoo import MODELS, as_numpy, build_case


def build_library(directory):
    source = Path(__file__).with_suffix(".cpp")
    library = directory / "benchmark_runtime.so"
    paths = library_paths()
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++26",
            "-O2",
            "-fPIC",
            "-shared",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            *(f"-I{path}" for path in include_paths()),
            str(source),
            *(f"-L{path}" for path in paths),
            *(f"-Wl,-rpath,{path}" for path in paths),
            "-ltorch",
            "-ltorch_cpu",
            "-lc10",
            "-o",
            str(library),
        ],
        check=True,
    )
    torch.ops.load_library(str(library))
    return ctypes.CDLL(str(library))


class _BertOutputs(torch.nn.Module):
    """Keep TorchScript outputs as tuples. Stack QA logits after timing in C++."""

    def __init__(self, model, qa):
        super().__init__()
        self.model = model
        self.qa = qa

    def forward(self, ids, attention_mask, token_type_ids):
        result = self.model(ids, attention_mask=attention_mask, token_type_ids=token_type_ids, return_dict=False)
        return (result[0], result[1]) if self.qa else (result[0],)


def freeze_model(name, reference, path):
    model, inputs = reference.func, reference.args
    if name in ("bert", "qa"):
        model = _BertOutputs(model, qa=name == "qa")
        inputs = (*inputs, reference.keywords["attention_mask"], reference.keywords["token_type_ids"])
    # Every measured output is checked against eager PyTorch below.
    traced = torch.jit.trace(model.eval(), inputs, check_trace=False)
    torch.jit.save(torch.jit.freeze(traced), str(path))
    return inputs


def measure_torch(path, inputs, warmups, repeats):
    outputs, times = torch.ops.mosaic_benchmark.measure_torch(str(path), inputs, warmups, repeats)
    return [tensor.numpy() for tensor in outputs], times


@torch.inference_mode()
def compare(library, name, small, threads, directory):
    from . import sonic_runtime

    torch.set_num_threads(1)
    graph, parameters, reference = build_case(name, small=small)
    torch.set_num_threads(min(threads))
    path = directory / f"{name}.pt"
    inputs = freeze_model(name, reference, path)
    warmups, repeats = (1, 3) if name == "vae" and not small else (3, 17)
    for count in sorted(set(threads)):
        torch.set_num_threads(count)
        expected = as_numpy(reference())
        libtorch, torch_times = measure_torch(path, inputs, warmups, repeats)
        sonic, sonic_times, arena_bytes = sonic_runtime.measure(
            library, graph, parameters, directory, count, warmups, repeats
        )
        error = 0.0
        for i, (torch_out, sonic_out) in enumerate(zip(libtorch, sonic, strict=True)):
            for actual, target in ((torch_out, expected), (sonic_out, expected), (sonic_out, torch_out)):
                np.testing.assert_allclose(
                    actual, target, rtol=1e-5, atol=1e-4, strict=True, equal_nan=False, err_msg=f"{name} run {i + 1}"
                )
                error = max(error, np.max(np.abs(actual - target)))
        torch_ms, sonic_ms = median(torch_times), median(sonic_times)
        print(
            f"model={name} threads={count} runs={repeats} libtorch_ms={torch_ms:.4f} sonic_ms={sonic_ms:.4f} "
            f"sonic_speedup={torch_ms / sonic_ms:.3f} max_error={error:.3g} arena_bytes={arena_bytes}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", type=int, nargs="+", default=[3], help="CPU thread counts for both runtimes")
    parser.add_argument("--small", action="store_true", help="Use the small, offline integration-test shapes")
    args = parser.parse_args()
    if min(args.threads) < 1:
        parser.error("Thread counts must be positive")
    torch.set_num_interop_threads(1)
    print(f"LibTorch {torch.__version__} (frozen TorchScript) and Sonic, FP32 CPU median latency", flush=True)
    with TemporaryDirectory() as directory:
        library = build_library(Path(directory))
        for name in args.models:
            with TemporaryDirectory(dir=directory) as model_dir:
                compare(library, name, args.small, args.threads, Path(model_dir))


if __name__ == "__main__":
    main()
