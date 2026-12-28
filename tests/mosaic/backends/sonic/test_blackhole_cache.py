"""Verify sliding and compressed attention without running 257 full V4-Pro blocks."""

import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from extensions.sonic import INCLUDE_DIR
from model_zoo.deepseek_v4 import rope_frequencies

CXX = shutil.which(os.environ.get("CXX", "g++"))


def _rms(x):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)


def _softmax(x, axis):
    weights = np.exp(x - x.max(axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


def _rotate(x, phase):
    tail = x[..., -64::2] + 1j * x[..., -63::2]
    tail = tail * phase
    rotated = x.copy()
    rotated[..., -64::2], rotated[..., -63::2] = tail.real, tail.imag
    return rotated


@pytest.mark.skipif(not CXX, reason="requires a C++26 compiler")
def test_blackhole_window_and_compression(tmp_path):
    version = subprocess.run([CXX, "-dumpfullversion"], capture_output=True, text=True)
    if version.returncode or int(version.stdout.split(".")[0]) < 14:
        pytest.skip("BRISC constant evaluation requires GNU C++ 14 or newer")
    binary = tmp_path / ("cache.exe" if os.name == "nt" else "cache")
    source = Path(__file__).with_name("blackhole_cache.cpp")
    subprocess.run([CXX, "-std=c++26", "-O2", "-I", INCLUDE_DIR, source, "-o", binary], check=True)

    rng = np.random.default_rng(42)
    bias = rng.standard_normal((128, 512), dtype=np.float32)
    gain = rng.uniform(0.5, 1.5, 512).astype(np.float32)
    sinks = np.array([-1, 5], dtype=np.float32)
    tokens = rng.standard_normal((257, 5, 512), dtype=np.float32)
    kv, values, gates, queries = tokens[:, 0], tokens[:, 1], tokens[:, 2], tokens[:, 3:]
    # A stale key would dominate the first head immediately after eviction.
    queries[128, 0] = kv[0]
    queries[256, 0] = kv[128]

    with (tmp_path / "in").open("wb") as stream:
        for array in (bias, gain, sinks, tokens):
            array.tofile(stream)
    subprocess.run([binary, tmp_path / "in", tmp_path / "out"], check=True)
    results = np.fromfile(tmp_path / "out", dtype=np.float32).reshape(-1, 2, 512)
    actual, compressed = results[:-1], results[-1]

    # Direct softmax over complete groups, independently of the online pool.
    phase = np.exp(1j * np.arange(257, dtype=np.float32)[:, None] * rope_frequencies())
    weights = _softmax(gates[:256].reshape(2, 128, 512) + bias, axis=1)
    pooled = (weights * values[:256].reshape(2, 128, 512)).sum(axis=1)
    summaries = _rotate(_rms(pooled) * gain, phase[[0, 128]])
    np.testing.assert_allclose(compressed, summaries, atol=5e-6)

    # Recompute each context in chronological order, including the sink logit.
    keys = _rotate(_rms(kv), phase)
    q = _rotate(_rms(queries), phase[:, None])
    for count in (1, 2, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257):
        context = np.concatenate((keys[max(0, count - 128) : count], summaries[: count // 128]))
        scores = q[count - 1] @ context.T / np.sqrt(512)
        probs = _softmax(np.column_stack((scores, sinks)), axis=1)
        expected = _rotate(probs[:, :-1] @ context, phase[count - 1].conj())
        np.testing.assert_allclose(actual[count - 1], expected, atol=5e-6, err_msg=f"token count {count}")


@pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_flash_attention_compressed_history(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim

    # The ring contains 128 rows and the final compressed tile has just one
    # valid key. Both regions must contribute to a single softmax per head.
    rng = np.random.default_rng(42)
    query = rng.standard_normal((8, 512), dtype=np.float32)
    sinks = np.linspace(-3, 5, 8, dtype=np.float32)
    context = rng.standard_normal((128 + 17, 512), dtype=np.float32)
    source = Path(__file__).with_name("blackhole_cache_device.cpp")
    firmware, plan = blackhole_compiler.build(tmp_path / "attention.S", source, kernels=("blackhole_tile.inc",))
    output = ttsim.run(
        firmware,
        {0x10000: query.tobytes(), 0x20000: sinks.tobytes(), 0x30000: context.tobytes()},
        output_address=0x10000,
        output_size=query.nbytes,
        done_address=plan["done"],
        max_cycles=5_000_000,
    )
    actual = np.frombuffer(output, dtype="<f4").reshape(query.shape)
    phase = np.exp(1j * (17 * 128 - 1) * rope_frequencies())
    scores = _rotate(_rms(query), phase) @ context.T / np.sqrt(512)
    weights = _softmax(np.column_stack((scores, sinks)), axis=1)
    expected = _rotate(weights[:, :-1] @ context, phase.conj())
    relative = np.linalg.norm(actual - expected, axis=1) / np.linalg.norm(expected, axis=1)
    assert np.all(relative < 0.005), relative
