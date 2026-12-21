"""Reduced precision is explicit, and the declared upload layout must be executable."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm


def test_precision_validation(tmp_path):
    x = cnp.asarray(np.zeros((8, 16), dtype=np.float32))
    target = dict(backend="sonic", target="blackhole", autotune=True, output_path=tmp_path)
    for override in (
        {"backend": "x86"},
        {"target": "cpu"},
        {"target": "galaxy"},
        {"autotune": False},
        {"fuse_kernels": False},
    ):
        with pytest.raises(ValueError, match="Blackhole"):
            mosaic.compile(x, precision="bfp8_b", **(target | override))
    with pytest.raises(ValueError, match="precision"):
        mosaic.compile(x, precision="int8", **target)
    with pytest.raises(NotImplementedError, match="convolution"):
        mosaic.compile(x, precision="bfp8_b", **target)


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
@pytest.mark.parametrize("precision, freeze", [("bfp8_b_weights", False), ("bfp8_b", True)])
def test_streamed_precision(tmp_path, precision, freeze):
    # Each 64-channel tap occupies half a 128-element math slice. Give
    # the taps different values to catch a misplaced exponent header.
    rng = np.random.default_rng(231)
    x = rng.integers(-1, 2, size=(1, 56, 56, 64)).astype(np.float32)
    kernel = rng.integers(-1, 2, size=(64, 3, 3, 64)).astype(np.float32)
    source = kernel.copy()
    weight = cnp.asarray(source)
    conv = cnp.nn.convolution(cnp.asarray(x), weight, padding=(1, 1), channels_last=True)
    zeros = cnp.asarray(np.zeros(64, dtype=np.float32))
    ones = cnp.asarray(np.ones(64, dtype=np.float32))
    result = cnp.nn.relu(batch_norm(conv, zeros, ones, ones, zeros, epsilon=0.0))
    select = cnp.asarray(np.eye(16, 64, dtype=np.float32).reshape(16, 1, 1, 64))
    result = cnp.nn.convolution(result, select, channels_last=True)
    run = mosaic.compile(
        result,
        backend="sonic",
        target="blackhole",
        autotune=True,
        output_path=tmp_path,
        constants=[weight] if freeze else [],
        fidelity_phases=2,
        precision=precision,
    )
    (packed,) = run.plan["precision_inputs"]
    assert packed["format"] == "bfp8_b" and packed["storage_bytes"] == kernel.size // 16 * 17
    assert packed["depth"] == 64
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    expected = np.einsum("bhwcij,oijc->bhwo", patches, kernel[:16])
    # The same layout is also used for mutable filters. Check that the
    # call observes a mutation only when the operand was left dynamic.
    source *= -1
    if not freeze:
        expected *= -1
    profile = tmp_path / "profile.json"
    np.testing.assert_array_equal(run(profile_path=profile), np.maximum(0, expected))
    totals = json.loads(profile.read_text())["totals"]
    perf = run.plan["performance"]
    assert totals["mma"] == perf["mma"]
    assert totals["dram_read_bytes_per_bank"] == list(perf["dram_read_bytes_per_bank"])
