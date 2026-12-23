"""Check per-channel preparation for inference BatchNorm on Blackhole."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)


def _compile(path, *outputs, fuse=True):
    return mosaic.compile(
        *outputs,
        backend="sonic",
        target="blackhole",
        output_path=path,
        autotune=True,
        fuse_kernels=fuse,
        performance_model={"dram_bytes_per_cycle": 4096, "noc_bytes_per_cycle": 4096},
    )


def _normalize(rng, denom, rows=120):
    width = denom.shape[0]
    x = cnp.asarray(rng.standard_normal((rows, width), dtype=np.float32))
    mean, gain, bias = (cnp.asarray(rng.standard_normal(width, dtype=np.float32)) for _ in range(3))
    return (x - mean) / denom * gain + bias


def test_prepare_norm(tmp_path):
    rng = np.random.default_rng(551)
    variance = rng.random(512, dtype=np.float32)
    # Exercise both zero signs, subnormals, infinite denominators,
    # invalid roots and the largest finite FP32 argument.
    variance[:8] = [0.0, -0.0, 1e-40, np.inf, -np.inf, -1.0, np.nan, np.finfo(np.float32).max]
    epsilon = np.array(-0.0, dtype=np.float32)
    outputs = (
        _normalize(rng, cnp.sqrt(cnp.asarray(variance) + cnp.asarray(epsilon)), rows=196),
        cnp.nn.relu(_normalize(rng, cnp.sqrt(cnp.asarray(rng.random(128, dtype=np.float32)) + 1e-5))),
        _normalize(rng, cnp.sqrt(cnp.asarray(rng.random(80, dtype=np.float32)) + 1e-6)),
    )
    run = _compile(tmp_path / "fused", *outputs)
    separate = _compile(tmp_path / "separate", *outputs, fuse=False)
    p = run.plan["performance"]
    prep = [op for op in p["operations"] if op.get("prepare_norm")]
    channels = [op for op in p["operations"] if op.get("prepared_inverse")]
    assert len(p["operations"]) == 6 and len(prep) == len(channels) == 3
    assert sorted(op.get("sfpu", False) for op in channels) == [False, True, True]
    # For 196 rows the busiest worker has two rows whether the program
    # uses 98 or 120 workers. The smaller team loads fewer parameters.
    assert any(op["bias_columns"] == 512 and op["workers"] == 98 for op in channels)
    # All three independent arrays must be ready before the consumers.
    # Two arrival levels are followed by one full-grid multicast release.
    assert [op["sync_events"] for op in prep] == [0, 0, 3]
    first = 0
    for op in prep:
        assert op["first_worker"] == first
        first = (first + op["workers"]) % run.plan["cores_per_stage"][0]
    # The three short vectors fit on disjoint teams. The second can
    # overlap all its firmware work. The last still pays for the barrier.
    assert sum(op["workers"] for op in prep) < run.plan["cores_per_stage"][0]
    assert prep[0]["firmware_cycles"] > prep[-1]["firmware_cycles"] > prep[1]["firmware_cycles"] == 0
    assert sorted(op["dram_read_bytes"] - op["workers"] * 4 for op in prep) == [80 * 4, 128 * 4, 512 * 4]
    assert p["estimated_cycles"] < separate.plan["performance"]["estimated_cycles"]
    assert not any(op.get("prepare_norm") for op in separate.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "norm.json"
        for actual, expected in zip(run(profile_path=path), separate(), strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(path.read_text())["totals"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])
        # The prepared inverse is per forward, even for a reused graph.
        variance.fill(1.0)
        epsilon.fill(0.01)
        np.testing.assert_array_equal(run()[0].view(np.uint32), separate()[0].view(np.uint32))


def test_prepare_norm_guards(tmp_path):
    rng = np.random.default_rng(552)

    def tensor():
        return cnp.asarray(rng.random(64, dtype=np.float32))

    visible_sum, visible_root = tensor() + 1e-5, cnp.sqrt(tensor() + 1e-5)
    viewed, shared = cnp.sqrt(tensor() + 1e-5), cnp.sqrt(tensor() + 1e-5)
    outputs = (
        visible_sum,
        _normalize(rng, cnp.sqrt(visible_sum)),
        visible_root,
        _normalize(rng, visible_root),
        cnp.reshape(viewed, (1, 64)),
        _normalize(rng, viewed),
        _normalize(rng, shared),
        _normalize(rng, shared),
        _normalize(rng, cnp.sqrt(tensor() + tensor())),
        _normalize(rng, cnp.sqrt(cnp.square(tensor()) + 1e-5)),
    )
    p = _compile(tmp_path, *outputs).plan["performance"]
    assert any(op.get("channel_chain") for op in p["operations"])
    assert not any(op.get("prepare_norm") or op.get("prepared_inverse") for op in p["operations"])
