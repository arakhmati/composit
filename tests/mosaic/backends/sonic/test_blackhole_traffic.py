"""Reconcile the compile-time Ethernet model with packet counts and device counters."""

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


def _spill(output, target, path):
    # Leave space for firmware and scratch only. Transfer endpoints then
    # hit DRAM while forwarded packets can still stay in controller SRAM.
    run = mosaic.compile(output, backend="sonic", target=target, output_path=path, memory_limit_bytes=512 * 1024)
    assert run.plan["sram_bytes_per_core"] == 0
    return run


def _links(run):
    cost = run.plan["performance"]
    fields = ("payload_bytes", "wire_bytes", "commands", "acknowledgments")
    links = {(e["from_stage"], e["to_stage"]): tuple(e[k] for k in fields) for e in cost["links"]}
    assert len(links) == len(cost["links"])
    for key in fields:
        assert sum(e[key] for e in cost["links"]) == cost[key]
        assert sum(op[key] for op in cost["operations"]) == cost[key]
    assert max((v[1] for v in links.values()), default=0) == cost["busiest_link_bytes"]
    return links


def test_pipeline_packet_windows(tmp_path):
    x = cnp.asarray(np.ones(65537, dtype=np.float32))
    residual = cnp.nn.relu(x)
    result = cnp.nn.relu(residual + x) + residual
    run = _spill(result, "quietbox", tmp_path)
    links = _links(run)
    assert len(links) == 6
    assert run.plan["performance"]["serial_commands"] == 5 * (33 + 2)
    assert run.plan["performance"]["controller_copy_bytes"] == 0
    # The last element needs one more 64-byte line, a 33rd packet and a second ACK.
    # Each tensor drains its own window. The residual crosses all three cuts.
    size = 262144 + 64
    assert run.plan["performance"]["dram_write_bytes"] == 4 * 65537 * 4 + 5 * size
    assert run.plan["performance"]["dram_read_bytes"] == 6 * 65537 * 4 + 5 * size
    for edge, tensors in enumerate((1, 2, 2)):
        assert links[edge, edge + 1] == (tensors * size, tensors * (size + 33 * 16), tensors * 33, 0)
        assert links[edge + 1, edge] == (0, tensors * 32, tensors * 2, tensors * 2)


def test_pipeline_controllers_copy_local_pages(tmp_path):
    # Both endpoints own the first SRAM page. The controller copies the
    # entire aligned packet locally, including the padding after word 9.
    x = cnp.asarray(np.ones(9, dtype=np.float32))
    run = mosaic.compile(cnp.nn.relu(cnp.nn.relu(x)), backend="sonic", target="quietbox", output_path=tmp_path)
    cost = run.plan["performance"]
    assert cost["payload_bytes"] == 64
    assert cost["controller_copy_bytes"] == 2 * cost["payload_bytes"]
    assert cost["serial_commands"] == 2


def test_tuning_removes_slow_pipeline_links(tmp_path):
    x = cnp.asarray(np.ones(65537, dtype=np.float32))
    run = mosaic.compile(
        cnp.nn.relu(x) + x,
        backend="sonic",
        target="quietbox",
        output_path=tmp_path,
        autotune=True,
        performance_model={"ethernet_bytes_per_cycle": 1},
    )
    assert run.plan["stages"] == 1
    assert _links(run) == {}
    cost = run.plan["performance"]
    assert cost["ethernet_cycles"] == 0
    assert cost["estimated_cycles"] < cost["baseline_cycles"]


def test_galaxy_broadcast(tmp_path):
    # A weight computed on one stage must reach every rank before the sharded product.
    a = cnp.asarray(np.ones((256, 128), dtype=np.float32))
    w = cnp.asarray(np.ones((128, 2080), dtype=np.float32))
    run = _spill(a @ cnp.nn.relu(w), "galaxy", tmp_path)
    links = _links(run)
    assert len(links) == 62
    owner = run.plan["op_stages"][run.plan["methods"].index("pointwise")]
    size = 128 * 2080 * 4
    assert run.plan["performance"]["dram_write_bytes"] == 32 * size + 256 * 2080 * 4
    for edge in range(31):
        src, dst = (edge + 1, edge) if edge < owner else (edge, edge + 1)
        assert links[src, dst] == (size, size + 130 * 16, 130, 0)
        assert links[dst, src] == (0, 5 * 16, 5, 5)


def test_galaxy_halo_and_group_statistics(tmp_path):
    image = cnp.asarray(np.ones((1, 128, 68, 64), dtype=np.float32))
    grouped = cnp.reshape(image, (1, 128, 68, 16, 4))
    centered = grouped - cnp.mean(grouped, axis=(1, 2, 4), keepdims=True)
    variance = cnp.mean(cnp.square(centered), axis=(1, 2, 4), keepdims=True)
    normalized = cnp.reshape(centered / cnp.sqrt(variance + 1e-6), (1, 128, 68, 64))
    filters = cnp.asarray(np.ones((64, 3, 1, 64), dtype=np.float32))
    output = cnp.nn.convolution(normalized, filters, channels_last=True, padding=(1, 0))
    run = _spill(output, "galaxy", tmp_path)
    links = _links(run)
    # Three packets of halo rows, two one-packet reductions and three reverse ACKs per direction.
    payload = (68 * 64 + 2 * 16) * 4
    assert len(links) == 62
    assert set(links.values()) == {(payload, payload + 8 * 16, 8, 3)}
    # Two rounds of halo exchange, then two reductions over 16 hops
    # each way. Parallel links contribute traffic but overlap in time.
    assert run.plan["performance"]["serial_commands"] == 2 * 2 * (3 + 1) + 2 * 16 * 2 * (1 + 1)
    assert run.plan["performance"]["dram_write_bytes"] == (2 * 128 + 62) * 68 * 64 * 4


@pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires libttsim_bh_x32.so")
def test_galaxy_scatter_gather_counters(tmp_path):
    # The transposes force an input scatter and output gather. Both have a partial last band.
    x = cnp.asarray(np.ones((129, 257), dtype=np.float32))
    w = cnp.asarray(np.ones((129, 2065), dtype=np.float32))
    output = cnp.transpose(cnp.transpose(x, (1, 0)) @ w, (1, 0))
    run = _spill(output, "galaxy", tmp_path)
    links = _links(run)
    assert len(links) == 62
    path = tmp_path / "profile.json"
    np.testing.assert_array_equal(run(profile_path=path), np.full((2065, 257), 129, dtype=np.float32))
    (phase,) = json.loads(path.read_text())["phases"]
    # Transposing across more than 64 cache lines loses most line reuse.
    # The exact number of hits depends on the address-to-set mapping.
    assert phase["totals"]["dram_read_bytes"] == pytest.approx(run.plan["performance"]["dram_read_bytes"], rel=0.05)
    for field in ("dram_write_bytes", "dram_write_bytes_per_bank"):
        assert phase["totals"][field] == run.plan["performance"][field]
    expected = {}
    for stage, (a, p, b, q) in enumerate(run.plan["routes"]):
        expected[a, p, b, q] = links[stage, stage + 1]
        expected[b, q, a, p] = links[stage + 1, stage]
    assert {
        (e["source_chip"], e["source_port"], e["destination_chip"], e["destination_port"]): (
            e["payload_bytes"],
            e["bytes"],
            e["commands"],
            e["acknowledgments"],
        )
        for e in phase["links"]
    } == expected
