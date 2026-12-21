"""Check the packed RGB stem, including the numerical boundary before pooling."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm
from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_bfp8_b, unpack_bf16, unpack_bfp8_b


def _pack_relu(values):
    # PACR rounds nonnegative magnitudes up at ties, saturating at 127.
    # Every pixel gets four independent shared exponents.
    groups = values.reshape(-1, 16)
    exponent = np.frexp(groups.max(axis=1, keepdims=True))[1]
    step = np.exp2(exponent - 7)
    codes = np.minimum(np.floor(groups / step + 0.5), 127)
    return (codes * step).astype(np.float32).reshape(values.shape)


def _pool(values):
    padded = np.pad(values, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows[:, ::2, ::2].max(axis=(-1, -2)).transpose(0, 3, 1, 2)


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_stem_pool_precision(tmp_path):
    # Three images give each worker at least two convolution rows and
    # exercise both horizontal padding and neighboring workers' halos.
    rng = np.random.default_rng(1231)
    image = rng.standard_normal((3, 3, 224, 224), dtype=np.float32)
    weights = rng.standard_normal((64, 7, 7, 3), dtype=np.float32)
    mean, gain, bias = (cnp.asarray(rng.standard_normal(64, dtype=np.float32)) for _ in range(3))
    variance = cnp.asarray(rng.random(64, dtype=np.float32))

    def compile_stem(data, filter_values, precision):
        source = cnp.transpose(cnp.asarray(data), (0, 2, 3, 1))
        weight = cnp.asarray(filter_values)
        conv = cnp.nn.convolution(source, weight, strides=(2, 2), padding=(3, 3), channels_last=True)
        relu = cnp.nn.relu(batch_norm(conv, mean, variance, gain, bias))
        pool = cnp.nn.max_pool(relu, channels_last=True, kernel_size=(3, 3), strides=(2, 2), padding=(1, 1))
        result = cnp.transpose(pool, (0, 3, 1, 2))
        # Expose the unfused FP32 activation for an independent pooling reference.
        outputs = (relu, result) if precision == "fp32" else (result,)
        return mosaic.compile(
            *outputs,
            constants=[weight],
            backend="sonic",
            target="blackhole",
            output_path=tmp_path / precision,
            autotune=True,
            precision=precision,
        )

    packed = pack_bfp8_b(weights, group_tiles=40)
    reference = compile_stem(
        unpack_bf16(pack_bf16(image)), unpack_bfp8_b(packed, weights.shape, group_tiles=40), "fp32"
    )
    relu, pooled = reference()
    rounded = _pool(_pack_relu(relu))
    assert np.any(rounded != pooled)
    for precision, expected in (("bfp8_b_weights", pooled), ("bfp8_b", rounded)):
        run = compile_stem(image, weights, precision)
        perf = run.plan["performance"]
        (stem,) = (op for op in perf["operations"] if op.get("rgb_stem"))
        assert "fused_interleave_index" in stem and "fused_pool_index" in stem
        assert stem["resident_filter_bytes"] == packed.nbytes == 10880
        assert stem["stem_multicast_bytes"] == 10880 + 4 * 64 * 4
        assert {op["format"]: op["storage_bytes"] for op in run.plan["precision_inputs"]} == {
            "bf16": image.size * 2,
            "bfp8_b": packed.nbytes,
        }
        profile = tmp_path / f"{precision}.json"
        actual = run(profile_path=profile)
        np.testing.assert_array_equal(actual, expected)
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == perf[key]
        assert totals["dram_read_bytes_per_bank"] == list(perf["dram_read_bytes_per_bank"])
