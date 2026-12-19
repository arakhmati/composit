"""Verify row-local LayerNorm against the separate Blackhole operators."""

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


def _normalize(x, axis=-1, epsilon=1e-5):
    mean = cnp.mean(x, axis=axis, keepdims=True)
    center = x - mean
    variance = cnp.mean(cnp.square(center), axis=axis, keepdims=True)
    return center / cnp.sqrt(variance + epsilon), center, mean


@pytest.mark.parametrize("rows,width", [(120, 768), (237, 521)])
def test_blackhole_row_layer_norm(tmp_path, rows, width):
    # The second shape has a partial final grid and unaligned rows. The
    # reciprocal of 521 also detects contraction changes in the two means.
    x = np.random.default_rng(21).standard_normal((1, rows, width), dtype=np.float32)
    x[:, 0] = 0
    x[:, 1] *= 0.001
    y, _, _ = _normalize(cnp.asarray(x))
    run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    p = run.plan["performance"]
    (op,) = p["operations"]
    assert op["method"] == "layer_norm" and op["workers"] == 120
    assert op["scalar_ops"] == ((rows + 119) // 120) * (5 * width + 4)
    assert op["dram_read_bytes"] == x.nbytes + 120 * 4
    assert op["dram_write_bytes"] == x.nbytes
    assert p["estimated_cycles"] < p["baseline_cycles"]

    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "norm.json"
        actual = run(profile_path=path)
        counts = json.loads(path.read_text())["totals"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert counts[key] == list(p[key])
        baseline = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="blackhole")
        np.testing.assert_array_equal(actual.view(np.uint32), baseline().view(np.uint32))


def test_blackhole_layer_norm_guards(tmp_path):
    def x(width):
        return cnp.asarray(np.ones((120, width), dtype=np.float32))

    result, center, _ = _normalize(x(17))
    second, _, mean = _normalize(x(18))
    outputs = [
        result,
        cnp.reshape(center, (120 * 17,)),
        second,
        mean,
        _normalize(x(19), axis=0)[0],
        _normalize(x(20), epsilon=cnp.asarray(np.ones(1, dtype=np.float32)))[0],
        _normalize(x(1025))[0],
    ]
    run = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    assert "layer_norm" not in run.plan["methods"]
    assert run.plan["methods"].count("reduction") == 10


def test_galaxy_bert_layer_norm(tmp_path):
    # The row kernel consumes the two statistics. Keep the independently
    # broadcast gain and bias outside the normalization.
    rng = np.random.default_rng(23)
    x = rng.standard_normal((1, 128, 768), dtype=np.float32)
    gain, bias = rng.standard_normal((2, 768), dtype=np.float32)
    y = cnp.nn.layer_norm(cnp.asarray(x), cnp.asarray(gain), cnp.asarray(bias), epsilon=1e-12)
    run = mosaic.compile(y, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)
    p = run.plan["performance"]
    norm, affine = p["operations"]
    assert norm["method"] == "layer_norm" and norm["workers"] == 128
    assert norm["chips"] == 1 and norm["dram_write_bytes"] == 0
    assert affine["channel_chain"] and affine["fused_ops"] == 2
    assert p["wire_bytes"] == 0
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        np.testing.assert_allclose(run(), cnp.evaluate(y), rtol=1e-5, atol=1e-5)


def test_pointwise_tuning_respects_disabled_fusion(tmp_path):
    rng = np.random.default_rng(24)
    x, gain, bias = (cnp.asarray(rng.standard_normal(shape, dtype=np.float32)) for shape in ((120, 128), 128, 128))
    out = cnp.nn.layer_norm(x, gain, bias, epsilon=1e-5)
    run = mosaic.compile(
        out, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True, fuse_kernels=False
    )
    p = run.plan["performance"]
    assert not any(candidate["name"].startswith("fused_") for candidate in p["candidates"])
    assert [op["method"] for op in p["operations"]].count("reduction") == 2
    assert not any(op.get("channel_chain") or op["method"] == "layer_norm" for op in p["operations"])
