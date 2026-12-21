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
        assert op["scalar_ops"] == 2 * 74 + 9 * 16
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


def test_local_residual_page_tail(tmp_path):
    # Two complete rounds of 4 KiB pages on 120 cores, followed by
    # a 192-value tail on worker zero. All operands are intermediates.
    rng = np.random.default_rng(419)
    left, right = (rng.standard_normal((3843, 64), dtype=np.float32) for _ in range(2))
    left[:, :4] = [0.0, -0.0, -np.inf, np.inf]
    right[:, :4] = -0.0
    x, y = cnp.asarray(left), cnp.asarray(right)
    hidden = cnp.nn.relu((x + x) + (y + y))
    run = _compile(tmp_path, hidden + hidden)
    ops = run.plan["performance"]["operations"]
    (op,) = (op for op in ops if op.get("residual_relu"))
    assert op["local_residual"] and op["sfpu"]
    assert op["reuse_operand"] in (0, 1)
    # The next operation has no preload barrier to release this output.
    assert op["sync_events"] == 3
    assert op["workers"] == op["grid_workers"] == 120
    assert op["dram_read_bytes"] == op["dram_write_bytes"] == op["noc_bytes"] == 0
    assert ".equ SONIC_RESIDUAL_LOCAL, 1" in run.assembly_path.read_text()
    if os.getenv("TT_METAL_SIMULATOR"):
        summed = (left + left) + (right + right)
        relu = np.where(summed < 0, np.float32(0), summed)
        expected = relu + relu
        np.testing.assert_array_equal(run().view(np.uint32), expected.view(np.uint32))


def test_local_residual_before_spilling(tmp_path):
    # Eight 4 KiB stripes per core. Three live arrays exceed that budget,
    # but two fit even after reserving a full stripe of alignment per array.
    rng = np.random.default_rng(420)
    left, right = (rng.standard_normal((5376, 64), dtype=np.float32) for _ in range(2))
    x, y = cnp.asarray(left), cnp.asarray(right)
    hidden = cnp.nn.relu((x + x) + (y + y))
    run = mosaic.compile(
        hidden + hidden,
        backend="sonic",
        target="blackhole",
        output_path=tmp_path,
        autotune=True,
        memory_limit_bytes=524288 + 8 * 4096,
        performance_model={"scalar_cycles": 8},
    )
    p = run.plan["performance"]
    (add,) = (op for op in p["operations"] if op.get("residual_relu"))
    assert add["local_residual"] and add["reuse_operand"] in (0, 1)
    assert p["dram_write_bytes"] == left.nbytes
    assert run.plan["l1_arena_bytes"] <= 8 * 4096
    if os.getenv("TT_METAL_SIMULATOR"):
        result = np.maximum((left + left) + (right + right), 0)
        np.testing.assert_array_equal(run(), result + result)
