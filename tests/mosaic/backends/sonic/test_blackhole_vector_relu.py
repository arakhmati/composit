"""Compare fused vector ReLU with the original BRISC comparison on stock Blackhole."""

import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

pytestmark = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires stock Blackhole TTSim and a RISC-V C++26 compiler",
)


def test_fused_relu_preserves_float_bits(tmp_path):
    # Exercise the sign and magnitude boundaries of the integer predicate.
    # A negative zero bias keeps x = -0 negative through the final add.
    values = np.array(
        [0, 1, 0x007FFFFF, 0x00800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC12345], dtype=np.uint32
    )
    edges = np.concatenate((values, values | np.uint32(0x80000000))).view(np.float32)
    rng = np.random.default_rng(252)
    data = rng.standard_normal((120, 256), dtype=np.float32)
    data[::2] = np.resize(edges, data.shape[1])
    x = cnp.asarray(data)
    bias = cnp.asarray(np.full(256, -0.0, dtype=np.float32))
    gain = cnp.asarray(np.ones(256, dtype=np.float32))
    mean = cnp.asarray(np.zeros(256, dtype=np.float32))
    denom = cnp.asarray(np.ones(256, dtype=np.float32))
    outputs = tuple(cnp.nn.relu(y + bias) for y in (x, x * gain, (x - mean) / denom * gain))

    def compile_graph(tune):
        return mosaic.compile(
            *outputs,
            output_path=tmp_path,
            backend="sonic",
            target="blackhole",
            autotune=tune,
            performance_model={"dram_bytes_per_cycle": 4096, "noc_bytes_per_cycle": 4096},
        )

    tuned = compile_graph(True)
    ops = tuned.plan["performance"]["operations"]
    assert sorted(op["fused_ops"] for op in ops) == [2, 3, 5]
    assert all(op["sfpu"] and op["channel_chain"] for op in ops)
    for result, expected in zip(tuned(), compile_graph(False)(), strict=True):
        np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
