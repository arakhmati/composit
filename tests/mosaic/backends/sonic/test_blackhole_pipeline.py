"""End-to-end graph execution across actual links in the stock Blackhole simulators."""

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


def _check_pipeline(tmp_path, target, result, expected, transfers):
    # Each entry lists the tensor sizes carried through one stage boundary.
    chips = len(transfers) + 1
    run = mosaic.compile(result, backend="sonic", target=target, output_path=tmp_path)
    assert run.plan["chips"] == run.plan["stages"] == chips
    routes = run.plan["routes"]
    assert len(routes) == chips - 1
    assert {0, *(dst for _, _, dst, _ in routes)} == set(range(chips))

    path = tmp_path / "pipeline.json"
    np.testing.assert_array_equal(run(profile_path=path), expected, strict=True)
    report = json.loads(path.read_text())
    assert report["host_relays"] == []
    (phase,) = report["phases"]
    assert phase["name"] == "graph"
    links = {}
    for (src, tx, dst, rx), sizes in zip(routes, transfers, strict=True):
        # Each 8 KiB packet carries a 16-byte trailer. Each independent
        # transfer drains the window before reusing its Ethernet slots.
        chunks = sum((n + 8191) // 8192 for n in sizes)
        acks = sum((n + 262143) // 262144 for n in sizes)
        links[src, tx, dst, rx] = (chunks, sum(sizes), sum(sizes) + chunks * 16, 0)
        links[dst, rx, src, tx] = (acks, 0, acks * 16, acks)
    assert {
        (e["source_chip"], e["source_port"], e["destination_chip"], e["destination_port"]): (
            e["commands"],
            e["payload_bytes"],
            e["bytes"],
            e["acknowledgments"],
        )
        for e in phase["links"]
    } == links
    totals = report["totals"]
    assert totals["ethernet_tx_commands"] == sum(commands for commands, _, _, _ in links.values())
    assert totals["ethernet_ack_commands"] == sum(acks for _, _, _, acks in links.values())
    assert totals["ethernet_payload_bytes"] == sum(payload for _, payload, _, _ in links.values())
    assert totals["ethernet_tx_bytes"] == totals["ethernet_rx_bytes"] == sum(size for _, _, size, _ in links.values())
    return phase["chips"]


@pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X4_SIMULATOR"), reason="requires libttsim_bh_x4.so")
@pytest.mark.parametrize("rows", [129, 4096, 8193])
def test_quietbox_forwards_residual_across_three_hops(tmp_path, rows):
    # The first intermediate must stay live through two more stages.
    # Exercise a short tail, one full window, and reuse across windows.
    x = np.arange(rows * 16, dtype=np.float32).reshape(rows, 16) % 23
    bias = np.arange(16, dtype=np.float32)
    weight = np.eye(16, dtype=np.float32)[::-1].copy()
    b = cnp.asarray(bias)
    residual = cnp.asarray(x) + b
    result = (residual @ cnp.asarray(weight) - b) + residual
    expected = (x + bias) @ weight - bias + (x + bias)
    size = x.nbytes
    counters = _check_pipeline(tmp_path, "quietbox", result, expected, [(size,), (size, size), (size, size)])
    assert [c["mma"] for c in counters] == [0, (rows + 7) // 8, 0, 0]


@pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X4_SIMULATOR"), reason="requires libttsim_bh_x4.so")
def test_pipeline_moves_cut_before_wide_projection(tmp_path):
    rng = np.random.default_rng(43)
    x = rng.integers(-3, 4, (256, 64)).astype(np.float32)
    w = rng.integers(-3, 4, (64, 512)).astype(np.float32)
    result, expected = cnp.asarray(x), x
    for i in range(4):
        result = cnp.nn.relu(result + cnp.asarray(np.array([i], np.float32)))
        expected = np.maximum(0, expected + i)
    result, expected = result @ cnp.asarray(w), expected @ w
    for i in range(4):
        result = cnp.nn.relu(result - cnp.asarray(np.array([i], np.float32)))
        expected = np.maximum(0, expected - i)
    # The original midpoint would have sent the eightfold wider result
    # twice. The selected cut carries the narrow input on the middle hop.
    _check_pipeline(tmp_path, "quietbox", result, expected, [(x.nbytes,), (x.nbytes,), (expected.nbytes,)])


@pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires libttsim_bh_x32.so")
def test_galaxy_uses_every_chip(tmp_path):
    x = np.arange(128, dtype=np.float32).reshape(8, 16)
    # A three-cycle permutation keeps the 32nd product distinct from x
    # while every intermediate remains exactly representable in TF32.
    weight = np.eye(16, dtype=np.float32)
    weight[:3] = weight[[1, 2, 0]]
    result, w = cnp.asarray(x), cnp.asarray(weight)
    expected = x
    for _ in range(32):
        result = result @ w
        expected = expected @ weight
    counters = _check_pipeline(tmp_path, "galaxy", result, expected, [(x.nbytes,)] * 31)
    assert [c["mma"] for c in counters] == [1] * 32


@pytest.mark.parametrize(
    "target,rows,cores,library",
    [
        ("blackhole", 96, 120, "TT_METAL_SIMULATOR"),
        ("galaxy", 104, 130, "COMPOSIT_BLACKHOLE_X32_SIMULATOR"),
    ],
)
def test_full_grid_reads_each_operand_once(tmp_path, target, rows, cores, library):
    if not os.getenv(library):
        pytest.skip(f"requires {library}")
    rng = np.random.default_rng(34)
    a = rng.integers(-3, 4, (rows, 64)).astype(np.float32)
    b = rng.integers(-3, 4, (64, 160)).astype(np.float32)
    run = mosaic.compile(cnp.asarray(a) @ cnp.asarray(b), backend="sonic", target=target, output_path=tmp_path)
    assert run.plan["cores_per_stage"] == (cores,)
    path = tmp_path / "grid.json"
    np.testing.assert_array_equal(run(profile_path=path), a @ b)
    (phase,) = json.loads(path.read_text())["phases"]
    assert phase["available_cores"] == cores * run.plan["chips"]
    assert phase["scheduled_cores"] == cores
    scheduled = [c for c in phase["cores"] if c["scheduled"]]
    assert len({(c["x"], c["y"]) for c in scheduled}) == cores
    assert all(c["mma"] == 4 for c in scheduled)
    assert phase["totals"]["mma"] == 4 * cores
    assert phase["totals"]["dram_read_bytes"] == a.nbytes + b.nbytes
    assert phase["totals"]["dram_write_bytes"] == rows * 160 * 4


@pytest.mark.skipif(not os.getenv("TT_METAL_SIMULATOR"), reason="requires Blackhole TTSim")
def test_shared_sram_keeps_projection_and_residual_on_chip(tmp_path):
    rng = np.random.default_rng(17)
    x = rng.integers(-3, 4, (96, 64)).astype(np.float32)
    w = rng.integers(-3, 4, (64, 160)).astype(np.float32)
    projection = cnp.asarray(x) @ cnp.asarray(w)
    result = (projection + projection) - projection
    run = mosaic.compile(result, backend="sonic", target="blackhole", output_path=tmp_path)
    assert run.plan["cores_per_stage"] == (120,)
    path = tmp_path / "residual.json"
    actual = run(profile_path=path)
    np.testing.assert_array_equal(actual, x @ w)
    counters = json.loads(path.read_text())["totals"]
    assert counters["dram_read_bytes"] == x.nbytes + w.nbytes
    assert counters["dram_write_bytes"] == actual.nbytes


@pytest.mark.skipif(not os.getenv("TT_METAL_SIMULATOR"), reason="requires Blackhole TTSim")
def test_successive_projections_reuse_the_weight_cache(tmp_path):
    # Each 256-square matrix occupies 64 SRAM stripes. Keeping all six
    # operands at once would require several rounds across the 120 cores.
    rng = np.random.default_rng(7)
    x = rng.integers(-2, 3, (64, 256)).astype(np.float32)
    expected = x
    result = cnp.asarray(x)
    for _ in range(5):
        weight = np.eye(256, dtype=np.float32)[rng.permutation(256)]
        result = result @ cnp.asarray(weight)
        expected = expected @ weight
    run = mosaic.compile(result, backend="sonic", target="blackhole", output_path=tmp_path)
    assert run.plan["sram_bytes_per_core"] == 4096
    reads = x.nbytes + 5 * weight.nbytes
    assert run.plan["cached_input_bytes"] == reads
    path = tmp_path / "chain.json"
    np.testing.assert_array_equal(run(profile_path=path), expected)
    counters = json.loads(path.read_text())["totals"]
    assert counters["dram_read_bytes"] == reads
    assert counters["dram_write_bytes"] == expected.nbytes
