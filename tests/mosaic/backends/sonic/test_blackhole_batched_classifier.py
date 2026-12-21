"""Padded classifier panels shared by full and partial row strips."""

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


def test_shared_batched_classifier(tmp_path):
    # ResNet-50 uses a single strip at all four batches. Only the upload
    # is padded to 1008 columns, and all four projections reuse it.
    rng = np.random.default_rng(214)
    inputs = [rng.integers(-2, 3, (rows, 2048)).astype(np.float32) for rows in (2, 3, 4, 8)]
    matrix = rng.integers(-2, 3, (2048, 1000)).astype(np.float32)
    weight = cnp.asarray(matrix)
    outputs = [cnp.asarray(x) @ weight for x in inputs]
    run = mosaic.compile(
        *outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True, constants=[weight]
    )
    p = run.plan["performance"]
    padding = 2048 * 8 * 4
    assert len(run.plan["packed_inputs"]) == 1
    for op in p["operations"]:
        assert op["packed_rhs"] and op["row_input"] and not op.get("broadcast_lhs")
        assert op["rhs_padding_bytes"] == padding
        assert op["workers"] == 63 and op["mma"] == 63 * 128
    assert p["dram_read_bytes"] == sum(x.nbytes for x in inputs) + matrix.nbytes + padding
    assert p["dram_write_bytes"] == sum(len(x) for x in inputs) * 1000 * 4
    assert sum(p["dram_read_bytes_port1_per_bank"]) > 0
    if os.getenv("TT_METAL_SIMULATOR"):
        path = tmp_path / "profile.json"
        for x, actual in zip(inputs, run(profile_path=path), strict=True):
            np.testing.assert_array_equal(actual, x @ matrix, strict=True)
        measured = json.loads(path.read_text())["totals"]
        assert measured["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert measured[key] == list(p[key])


def test_batched_classifier_depth_and_column_tails(tmp_path):
    # A partial second K slice and a partial final column panel. The
    # adjacent products have either too few panels or multiple heads.
    rng = np.random.default_rng(215)
    x, matrix, narrow, heads, separate = (
        rng.integers(-2, 3, shape).astype(np.float32)
        for shape in ((1, 3, 259), (259, 73), (259, 47), (2, 3, 259), (259, 73))
    )
    lhs = cnp.asarray(x)
    outputs = lhs @ cnp.asarray(matrix), lhs @ cnp.asarray(narrow), cnp.asarray(heads) @ cnp.asarray(separate)
    run = mosaic.compile(*outputs, output_path=tmp_path, backend="sonic", target="blackhole", autotune=True)
    ops = run.plan["performance"]["operations"]
    assert len(run.plan["packed_inputs"]) == 1
    (packed,) = (op for op in ops if op["packed_rhs"])
    assert packed["rhs_padding_bytes"] == 259 * 7 * 4
    assert packed["mma"] == 5 * 17
    if os.getenv("TT_METAL_SIMULATOR"):
        for actual, expected in zip(run(), (x @ matrix, x @ narrow, heads @ separate), strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
