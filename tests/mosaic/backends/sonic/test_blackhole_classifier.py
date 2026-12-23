"""Single-row graph projections on Blackhole."""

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


def _compile(path, *outputs, tune=True, **kwargs):
    return mosaic.compile(*outputs, output_path=path, backend="sonic", target="blackhole", autotune=tune, **kwargs)


@pytest.mark.parametrize("firmware", [0, 100])
def test_padded_classifier(tmp_path, firmware):
    # The final partial panel of the ResNet-50 classifier needs another
    # eight columns on upload. The logical output remains 1 x 1000.
    rng = np.random.default_rng(211)
    x = rng.integers(-2, 3, (1, 2048)).astype(np.float32)
    matrix = rng.integers(-2, 3, (2048, 1000)).astype(np.float32)
    bias = rng.integers(-2, 3, 1000).astype(np.float32)
    weight = cnp.asarray(matrix)
    output = cnp.asarray(x) @ weight + cnp.asarray(bias)
    run = _compile(tmp_path, output, constants=[weight], performance_model={"firmware_percent": firmware})
    p = run.plan["performance"]
    projection = next(op for op in p["operations"] if op["method"] == "projection")
    assert projection["packed_rhs"] and projection["broadcast_lhs"]
    assert projection["workers"] == 63
    assert projection["mma"] == 63 * 128
    assert projection["scalar_ops"] == 8 * 23
    assert projection["replay_words_per_mma"] == 7
    assert projection["rhs_padding_bytes"] == 2048 * 8 * 4
    # Streaming avoids the initial barriers but reads one copy of
    # the input row on each worker. Both layouts pad the same RHS.
    if firmware:
        assert p["selected"] == "streaming" and not projection.get("dram_read_bytes_port1")
        copies = projection["workers"]
    else:
        assert p["selected"] == "blocked" and projection["dram_read_bytes_port1"] > 0
        copies = 1
    assert p["dram_read_bytes"] == copies * x.nbytes + matrix.nbytes + projection["rhs_padding_bytes"] + bias.nbytes
    assert p["dram_write_bytes"] == bias.nbytes
    assert p["estimated_cycles"] < p["baseline_cycles"]
    source = run.assembly_path.read_text()
    assert ".equ SONIC_BROADCAST_LHS, 1" in source
    body = source.split("\nbh_tile_row:\n")[1].split(".size bh_tile_row,")[0]
    assert "bh_mma1" in body and "bh_pack1" in body and "bh_replay_row" in body
    if os.getenv("TT_METAL_SIMULATOR"):
        expected = x @ matrix + bias
        matrix.fill(0)
        profile = tmp_path / "profile.json"
        np.testing.assert_array_equal(run(profile_path=profile), expected, strict=True)
        counters = json.loads(profile.read_text())["totals"]
        assert counters["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert counters[key] == list(p[key])


def test_broadcast_depth_tail_and_restore(tmp_path):
    # K has a second slice just three elements deep. The next matrix
    # needs all eight rows, with the ordinary unpacker state restored.
    rng = np.random.default_rng(212)
    x = cnp.asarray(rng.standard_normal((1, 259), dtype=np.float32))
    matrix = rng.standard_normal((259, 146), dtype=np.float32)[:, ::2]
    weight = cnp.asarray(matrix)
    first = x @ weight
    second = cnp.reshape(first + cnp.asarray(np.zeros((8, 73), dtype=np.float32)), (8, 73))
    result = second @ cnp.asarray(rng.standard_normal((73, 16), dtype=np.float32))
    tuned = _compile(tmp_path / "tuned", first, result)
    a, b = (op for op in tuned.plan["performance"]["operations"] if op["method"] == "projection")
    assert a["broadcast_lhs"] and a["rhs_padding_bytes"] == 259 * 7 * 4
    assert a["scalar_ops"] == 2 * 23 + 13 * 17
    assert b["row_input"] and not b.get("broadcast_lhs")
    if os.getenv("TT_METAL_SIMULATOR"):
        reference = _compile(tmp_path / "reference", first, result, tune=False)
        for _ in range(2):
            for actual, expected in zip(tuned(), reference(), strict=True):
                np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
            matrix *= -1


def test_exposed_and_shared_partial_panels_remain_plain(tmp_path):
    rng = np.random.default_rng(213)

    def tensor(*shape):
        return cnp.asarray(rng.integers(-2, 3, shape).astype(np.float32))

    x, shared, returned = tensor(1, 32), tensor(32, 65), tensor(32, 65)
    # A ninth row needs a second strip, so the two consumers cannot
    # agree on padding. Exposing a weight also preserves its layout.
    outputs = x @ shared, tensor(9, 32) @ shared, x @ returned, returned
    run = _compile(tmp_path, *outputs)
    assert run.plan["packed_inputs"] == ()
    assert all("rhs_padding_bytes" not in op for op in run.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        for actual, expected in zip(run(), cnp.evaluate(*outputs), strict=True):
            np.testing.assert_array_equal(actual, expected, strict=True)
