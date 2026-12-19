"""Check full-tensor residual fusion on Blackhole."""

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
        performance_model={"scalar_cycles": 8},
    )


def test_dense_residual_tails_and_alias(tmp_path):
    # 984 groups on 120 workers. The busiest worker processes a 512-word
    # strip followed by 64 words. The second sum reads its operand once.
    rng = np.random.default_rng(417)
    left, right = (rng.standard_normal((123, 512), dtype=np.float32) for _ in range(2))
    left[0, :5] = [0.0, -0.0, -np.inf, np.inf, -np.nan]
    right[0, :5] = -0.0
    x, y = cnp.asarray(left), cnp.asarray(right)
    outputs = cnp.nn.relu(x + y), cnp.nn.relu(x + x)
    run = _compile(tmp_path / "fused", *outputs)
    separate = _compile(tmp_path / "separate", *outputs, fuse=False)
    p = run.plan["performance"]
    assert len(p["operations"]) == 2
    for op in p["operations"]:
        assert op["residual_relu"] and op["sfpu"] and op["fused_ops"] == 2
        assert op["scalar_ops"] == 2 * 74 + 9 * 20
    assert p["estimated_cycles"] < separate.plan["performance"]["estimated_cycles"]
    assert len(separate.plan["performance"]["operations"]) == 4
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "residual.json"
        for actual, expected in zip(run(profile_path=path), separate(), strict=True):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(path.read_text())["totals"]
        assert totals["dram_read_bytes"] == p["dram_read_bytes"] == 3 * left.nbytes
        assert totals["dram_write_bytes"] == p["dram_write_bytes"] == 2 * left.nbytes


def test_residual_guards(tmp_path):
    rng = np.random.default_rng(418)

    def tensor(cols=256):
        return cnp.asarray(rng.standard_normal((121, cols), dtype=np.float32))

    x = tensor()
    returned, shared = x + tensor(), x + tensor()
    outputs = (
        returned,
        cnp.nn.relu(returned),
        cnp.reshape(shared, (1, 121, 256)),
        cnp.nn.relu(shared),
        cnp.nn.relu(x + tensor(1)),
        cnp.nn.relu(tensor(255) + tensor(255)),
    )
    run = _compile(tmp_path, *outputs)
    assert not any(op.get("residual_relu") for op in run.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        for actual, expected in zip(run(), cnp.evaluate(*outputs), strict=True):
            np.testing.assert_array_equal(actual, expected)
