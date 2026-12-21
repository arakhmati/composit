"""Check Blackhole matrix fidelity against exactly representable partial products."""

import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

simulator = pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires Blackhole TTSim")
compiler = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)

# SrcB (left) keeps six fraction bits in its high part. SrcA (right)
# keeps four. Set one bit on either side of each split so swapping the
# operands or skipping the wrong cross term gives a different answer.
LEFT_HIGH, LEFT_LOW = 1 + 1 / 64, 1 / 128
RIGHT_HIGH, RIGHT_LOW = 1 + 1 / 16, 1 / 32
TERMS = LEFT_HIGH * RIGHT_HIGH, LEFT_HIGH * RIGHT_LOW, LEFT_LOW * RIGHT_HIGH, LEFT_LOW * RIGHT_LOW


def _tensor(shape, value):
    return cnp.asarray(np.full(shape, value, dtype=np.float32))


def _product():
    return _tensor((8, 32), LEFT_HIGH + LEFT_LOW) @ _tensor((32, 16), RIGHT_HIGH + RIGHT_LOW)


def test_fidelity_validation(tmp_path):
    product = _product()
    for invalid in (0, 5, True, 1.0, "2"):
        with pytest.raises((TypeError, ValueError), match="fidelity_phases"):
            mosaic.compile(product, output_path=tmp_path, backend="sonic", target="blackhole", fidelity_phases=invalid)
    for backend in ("sonic", "x86"):
        with pytest.raises(ValueError, match="Blackhole"):
            mosaic.compile(product, output_path=tmp_path, backend=backend, fidelity_phases=2)


@pytest.mark.parametrize("phases", [1, 2, 3, 4])
def test_fidelity_partial_products(tmp_path, phases):
    # K=32 forces the last MVMUL in every tile to reset the phase counter.
    run = mosaic.compile(_product(), output_path=tmp_path, backend="sonic", target="blackhole", fidelity_phases=phases)
    p = run.plan["performance"]
    assert p["fidelity_phases"] == phases
    assert p["rates"]["mma_cycles"] == 4 * phases
    assert p["mma"] == 2
    assert p["issue_roofline"]["placed_matrix_cycles"] == 2 * phases
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "gemm.json"
        expected = np.full((8, 16), 32 * sum(TERMS[:phases]), dtype=np.float32)
        np.testing.assert_array_equal(run(profile_path=profile), expected, strict=True)
        counters = json.loads(profile.read_text())["totals"]
        assert counters["mma"] == 2 and counters["mvmul"] == 2 * phases
        assert counters["dram_read_bytes"] == 32 * (8 + 16) * 4
        assert counters["dram_write_bytes"] == 8 * 16 * 4


@simulator
def test_evaluate_cache_distinguishes_fidelity(tmp_path):
    product = _product()
    options = dict(output_path=tmp_path, backend="sonic", target="blackhole")
    np.testing.assert_array_equal(mosaic.evaluate(product, **options, fidelity_phases=1), 32 * TERMS[0])
    # True hashes like 1 and compares equal. Validate before a cache hit.
    with pytest.raises((TypeError, ValueError), match="fidelity_phases"):
        mosaic.evaluate(product, **options, fidelity_phases=True)
    np.testing.assert_array_equal(mosaic.evaluate(product, **options), 32 * sum(TERMS))


@simulator
@compiler
def test_graph_replay_fidelity(tmp_path):
    # Reuse the same weight in the single-row and eight-row REPLAY paths.
    weight = _tensor((128, 64), RIGHT_HIGH + RIGHT_LOW)
    outputs = [_tensor((rows, 128), LEFT_HIGH + LEFT_LOW) @ weight for rows in (1, 8)]
    run = mosaic.compile(
        *outputs,
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        constants=[weight],
        fidelity_phases=3,
        performance_model={"mma_cycles": 23},
    )
    p = run.plan["performance"]
    assert p["fidelity_phases"] == 3 and p["rates"]["mma_cycles"] == 23
    assert all(op["row_input"] for op in p["operations"])
    assert sum(bool(op.get("broadcast_lhs")) for op in p["operations"]) == 1
    assert sorted(op["replay_words_per_mma"] for op in p["operations"]) == [6, 14]
    profile = tmp_path / "graph.json"
    for output, actual in zip(outputs, run(profile_path=profile), strict=True):
        np.testing.assert_array_equal(
            actual, np.full(output.shape, 128 * sum(TERMS[:3]), dtype=np.float32), strict=True
        )
    counters = json.loads(profile.read_text())["totals"]
    assert counters["mma"] == p["mma"] == 2 * 8 * 4
    assert counters["mvmul"] == 3 * counters["mma"]


@simulator
@compiler
@pytest.mark.parametrize("phases", [1, 2, 3, 4])
def test_interleaved_fidelity(tmp_path, phases):
    from mosaic.backends.sonic import blackhole_compiler, ttsim

    # TRISC1 issues one phase across all strips before advancing fidelity.
    # Test the full eight-strip panel and the transition to just one strip.
    firmware, plan = blackhole_compiler.build(
        tmp_path / "split.S",
        Path(__file__).with_name("blackhole_split_device.cpp"),
        kernels=("blackhole_split.inc",),
        fidelity_phases=phases,
    )
    left = np.full((64, 96), LEFT_HIGH + LEFT_LOW, dtype="<f4")
    right = np.full((8, 80, 16), RIGHT_HIGH + RIGHT_LOW, dtype="<f4")
    expected = np.repeat([64, 32], [64 * 112, 32 * 128 + 8 * 32]).astype(np.float32) * sum(TERMS[:phases])
    result = ttsim.run(
        firmware,
        {0x10000: left.tobytes(), 0x20000: right.tobytes()},
        output_address=0x30000,
        output_size=expected.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), expected, strict=True)


@simulator
def test_fidelity_input_bits(tmp_path):
    # The unpackers truncate 13 FP32 fraction bits. SrcB uses all ten
    # remaining bits, while SrcA's two five-bit slices include the hidden
    # leading one. Its last fraction bit never reaches the multiplier.
    values = np.array([1, 1 + 1 / 1024, 1 + 7 / 4096, 1 + 2 / 1024], dtype=np.float32)
    left = np.repeat(values[:, None], 16, axis=1)
    right = np.ascontiguousarray(left.T)
    run = mosaic.compile(
        cnp.asarray(left) @ cnp.asarray(right), output_path=tmp_path, backend="sonic", target="blackhole"
    )
    lhs = np.array([1, 1 + 1 / 1024, 1 + 1 / 1024, 1 + 2 / 1024], dtype=np.float32)
    rhs = np.array([1, 1, 1, 1 + 2 / 1024], dtype=np.float32)
    np.testing.assert_array_equal(run(), 16 * np.outer(lhs, rhs), strict=True)
