"""Packed convolution filters can share one private L1 slot across layers."""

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


def _compile(path, y, **kwargs):
    return mosaic.compile(y, output_path=path, backend="sonic", target="blackhole", autotune=True, **kwargs)


def _weights(rng, n, k):
    return rng.integers(-1, 2, (n, 1, 1, k)).astype(np.float32)


def test_repeated_column_multicast(tmp_path):
    rng = np.random.default_rng(709)
    x = rng.integers(-1, 2, (1, 160, 160, 64)).astype(np.float32)
    a, b = _weights(rng, 128, 64), _weights(rng, 64, 128)
    y = cnp.nn.convolution(cnp.asarray(x), cnp.asarray(a), channels_last=True)
    y = cnp.nn.convolution(y, cnp.asarray(b), channels_last=True)
    graph = _compile(tmp_path, y)
    plan = graph.plan
    p = plan["performance"]
    assert [op["filter_replica_bytes"] for op in p["operations"]] == [a.nbytes, b.nbytes]
    assert all(op["filter_replica_group"] == 10 for op in p["operations"])
    # The two different filters occupy a single 32 KiB slot. The input
    # and output use DRAM once, with no spills or extra filter uploads.
    shared = next(c["sram_bytes_per_core"] for c in p["candidates"] if c["name"] == "baseline")
    assert plan["l1_arena_bytes"] == plan["sram_bytes_per_core"] == shared + max(a.nbytes, b.nbytes)
    assert p["dram_read_bytes"] == x.nbytes + a.nbytes + b.nbytes
    assert p["dram_write_bytes"] == x.nbytes
    tight = _compile(tmp_path / "tight", y, memory_limit_bytes=524288 + shared)
    assert all("filter_replica_bytes" not in op for op in tight.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = graph(profile_path=profile)
        np.testing.assert_array_equal(actual, x @ a[:, 0, 0, :].T @ b[:, 0, 0, :].T)
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == p[key]


@pytest.mark.parametrize("depth,columns,width", [(65, 64, 160), (640, 128, 80)])
def test_packed_filter_fallback(tmp_path, depth, columns, width):
    # A partial K tile needs zero fill. A 320 KiB filter would wrap the
    # low eight Z bits used by the unpacker for the later columns.
    rng = np.random.default_rng(710)
    x = cnp.asarray(rng.integers(-1, 2, (1, width, width, depth)).astype(np.float32))
    y = cnp.nn.convolution(x, cnp.asarray(_weights(rng, columns, depth)), channels_last=True)
    (op,) = _compile(tmp_path, y).plan["performance"]["operations"]
    assert op["packed_rhs"] and "filter_replica_bytes" not in op
