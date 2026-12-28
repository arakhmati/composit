import json
import os
import shutil
from struct import pack
from unittest.mock import Mock, call

import numpy as np
import pytest

import mosaic

from model_zoo import deepseek_v4
from mosaic.backends.sonic import blackhole_v4

IDS = (0, 95, 96, 192, 288, 383)
ROUTES = ((0, 8, 1, 3), (1, 4, 2, 4), (0, 2, 3, 5))
VECTOR_BYTES = 7168 * 4
# Attention shares the normalized query latent and KV vector. Expert
# dispatch carries the normalized activation and six scores.
ATTENTION_PAYLOAD = (1536 + 512) * 4
EXPERT_PAYLOAD = VECTOR_BYTES + 6 * 4
ATTENTION_DISPATCH_BYTES = ATTENTION_PAYLOAD + 16
EXPERT_DISPATCH_BYTES = EXPERT_PAYLOAD + 8
PARTIAL_BYTES = VECTOR_BYTES + 16
SIMULATOR = os.environ.get("COMPOSIT_BLACKHOLE_X4_SIMULATOR")


def test_v4_input_validation(tmp_path, monkeypatch):
    # Validate the real tensor shapes without a cross-compiler or 3 GB of storage.
    monkeypatch.setattr(blackhole_v4, "_build", lambda path, **kwargs: (b"", {"batch_size": 8, "l1_bytes": 16}))
    block = blackhole_v4.DecoderBlock(tmp_path)
    x = np.zeros((4, 7168), dtype=np.float32)
    for ids in (IDS[:-1], (*IDS[:-1], 0), (*IDS[:-1], 384), (-1, *IDS[1:])):
        with pytest.raises(ValueError, match="expert"):
            block(x, {}, ids, library="unused")
    with pytest.raises(ValueError, match="float32 x"):
        block(x[:1], {}, IDS, library="unused")
    with pytest.raises(ValueError, match="float32 q_a"):
        block(x, {"q_a": np.broadcast_to(0.0, (7168, 1536))}, IDS, library="unused")
    shapes = blackhole_v4._shapes(IDS)
    assert shapes["q_b"] == (1536, 65536)
    assert shapes["o_a"] == (16, 4096, 1024)
    assert shapes["router"] == (7168, 384)
    weights = {key: np.broadcast_to(np.float32(0), shape) for key, shape in shapes.items()}
    weights["expert_383_down"] = weights["expert_383_gate"]
    with pytest.raises(ValueError, match="expert_383_down"):
        block(x, weights, IDS, library="unused")


def test_v4_rejects_incompatible_topology_before_upload(monkeypatch):
    device = Mock(spec_set=["_clock", "write", "write_l1"])
    # The first endpoint matches, but its advertised peer is wired elsewhere.
    peer = Mock(side_effect=[(1, 3, False), (2, 8, False)])
    monkeypatch.setattr(blackhole_v4, "ethernet_peer", peer)
    with pytest.raises(RuntimeError, match="0:8 to 1:3"):
        blackhole_v4._install(device, {"routes": ROUTES}, {}, IDS)
    device.write.assert_not_called()
    device.write_l1.assert_not_called()


def test_v4_forward_only_reads_final_output():
    device = Mock(spec_set=["start", "start_cores", "wait", "write_l1", "read_l1"])
    plan = {"chips": 4, "cores": 120, "grid_address": 0x160000, "phase": 0x10000, "done": 0xFFFC, "residual": 0x20000}
    result = blackhole_v4._forward(device, b"firmware", plan)
    # No intermediate activations or expert outputs pass through the host.
    launches = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 4), (1, 5), (2, 6), (3, 7), (0, 8)]
    assert device.write_l1.call_args_list == [call(chip, plan["phase"], pack("<I", phase)) for chip, phase in launches]
    assert device.start_cores.call_args_list == [
        call(chip, b"firmware", plan["done"], plan["grid_address"], plan["cores"], leader_only=True)
        for chip, _ in launches[:-1]
    ]
    device.start.assert_called_once_with(0, b"firmware", plan["done"])
    device.read_l1.assert_called_once_with(0, plan["residual"], 4 * VECTOR_BYTES)
    assert result is device.read_l1.return_value


@pytest.mark.parametrize("rows", [2, 8])
def test_v4_batch_keeps_only_active_residuals_in_worker_l1(rows):
    device = Mock(spec_set=["start", "start_cores", "wait", "write_l1", "read_l1"])
    plan = {
        "chips": 4,
        "cores": 120,
        "grid_address": 0x160000,
        "phase": 0x10000,
        "done": 0xFFFC,
        "residual": 0x20000,
        "residual_first_core": 1,
    }
    states = [bytes([i]) * (4 * VECTOR_BYTES) for i in range(rows)]
    blackhole_v4._write_residuals(device, plan, b"".join(states), rows)
    assert device.write_l1.call_args_list == [
        call(0, plan["residual"], state, core=i + 1) for i, state in enumerate(states)
    ]
    device.read_l1.side_effect = states
    result = blackhole_v4._forward(device, b"firmware", plan, range(rows))
    assert device.start_cores.call_count == 8  # Four attention shards and four expert shards.
    device.start.assert_called_once_with(0, b"firmware", plan["done"])
    assert device.read_l1.call_args_list == [
        call(0, plan["residual"], 4 * VECTOR_BYTES, core=i + 1) for i in range(rows)
    ]
    assert result == b"".join(states)


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_v4_device_layout(tmp_path):
    block = mosaic.compile(deepseek_v4.DecoderLayer(), backend="sonic", target="blackhole", output_path=tmp_path)
    plan = block.plan
    assert 0 < len(block.firmware) <= plan["done"] < plan["phase"]
    assert plan["routes"] == ROUTES
    assert plan["cores"] == 120
    assert plan["grid_address"] % 64 == 0
    assert plan["scratch"] < plan["grid_address"] < plan["l1_bytes"]
    assert all(plan[name] % 16 == 0 for name in ("dispatch", "partial", "scratch"))
    assert plan["batch_size"] == 8
    partial_bytes = plan["batch_size"] * VECTOR_BYTES + 16
    assert plan["dispatch"] + plan["batch_size"] * EXPERT_PAYLOAD + 16 <= plan["partial"]
    assert plan["partial"] + partial_bytes <= plan["scratch"]
    assert plan["scratch"] + partial_bytes <= plan["l1_bytes"] <= 1536 * 1024
    assert (plan["chips"], plan["per_chip"], plan["banks"]) == (4, 96, 8)
    assert (plan["heads_per_chip"], plan["groups_per_chip"]) == (32, 4)
    assert plan["expert_bytes"] == 3 * 7168 * 3072 * 4

    # Reserve all local experts first. Each dense projection uses the
    # same non-overlapping byte interval in every bank on its chip.
    assert plan["expert_stride"] * plan["banks"] == plan["expert_bytes"]
    end = plan["expert_base"] + plan["per_chip"] * plan["expert_stride"]
    shapes = blackhole_v4._shapes(IDS) | blackhole_v4._COMPRESSOR
    for key in (
        "q_a",
        "q_b",
        "kv",
        "o_a",
        "o_b",
        "router",
        "shared",
        "attn_fn",
        "ffn_fn",
        "compress_kv",
        "compress_gate",
    ):
        offset, stripe = plan[key + "_offset"], plan[key + "_stripe"]
        copies = {"o_a": plan["groups_per_chip"], "shared": 3}.get(key, 1)
        if key == "shared":
            size = plan["expert_bytes"]
        elif key.endswith("_fn"):
            size = 4 * 7168 * 32 * 4
        elif key in ("q_b", "o_a", "o_b"):
            size = np.prod(shapes[key]) * 4 // plan["chips"]
        else:
            size = np.prod(shapes[key]) * 4
        assert end <= offset and offset % 16384 == 0
        assert stripe % 16384 == 0 and stripe * plan["banks"] * copies == size
        end = offset + copies * stripe
    assert plan["max_requests"] == 32
    assert plan["max_length"] == 1 << 20
    assert plan["window"] == deepseek_v4.WINDOW
    assert plan["slot_bytes"] == (128 + (1 << 20) // 128 + 3) * 512 * 4
    assert plan["compress_bias"] == plan["cache_bank"] == 2
    assert end <= plan["compress_bias_offset"]
    assert plan["compress_bias_offset"] + np.prod(shapes["compress_bias"]) * 4 <= plan["cache_base"]
    assert plan["cache_base"] + plan["max_requests"] * plan["slot_bytes"] <= 0xFF000000
    assert plan["residual_first_core"] > 0
    assert plan["residual_first_core"] + plan["batch_size"] <= plan["cores"]


@pytest.mark.skipif(not SIMULATOR, reason="set COMPOSIT_BLACKHOLE_X4_SIMULATOR to libttsim_bh_x4.so")
def test_v4_first_token(tmp_path):
    block = blackhole_v4.DecoderBlock(tmp_path)
    x, weights, ids = deepseek_v4.sample(seed=11)
    assert {i // block.plan["per_chip"] for i in ids} == set(range(4))
    expected = deepseek_v4.reference(x, weights, ids)
    path = tmp_path / "decoder.json"
    actual = block(x, weights, ids, library=SIMULATOR, profile_path=path)
    assert actual.shape == expected.shape == (4, 7168)
    assert actual.dtype == expected.dtype == np.float32
    for stream, (result, target) in enumerate(zip(actual, expected, strict=True)):
        relative_error = np.linalg.norm(result - target) / np.linalg.norm(target)
        correlation = np.corrcoef(result, target)[0, 1]
        assert relative_error < 0.01, (stream, relative_error)
        assert correlation > 0.9999, (stream, correlation)
    report = json.loads(path.read_text())
    totals = report["totals"]
    assert [phase["name"] for phase in report["phases"]] == ["attention_and_router", "experts", "residual"]
    # Each 16x16 weight tile contributes four broadcast MVMUL phases.
    assert totals["mma"] * 4 == totals["mvmul"] == totals["dram_read_bytes"] // 256
    assert totals["dram_read_bytes"] == 3_067_609_088
    assert totals["dram_write_bytes"] == totals["host_relay_bytes"] == 0
    assert report["host_relays"] == []
    attention, experts, residual = report["phases"]
    _check_projection_workers(attention, block.plan)
    _check_projection_workers(experts, block.plan)
    # Each chip projects 32 heads, four output groups and its 4,096 rows
    # of the final output matrix. Only chip 0 reads the shared projections.
    shard = {"q_b": 1536 * 16384, "o_a": 4 * 4096 * 1024, "o_b": 4096 * 7168}
    root = {"q_a": 7168 * 1536, "kv": 7168 * 512, "router": 7168 * 384, "attn_fn": 28672 * 32, "ffn_fn": 28672 * 32}
    for chip, counters in enumerate(attention["chips"]):
        size = sum((shard | root if chip == 0 else shard).values()) * 4
        banks = [size // block.plan["banks"]] * block.plan["banks"]
        assert counters["dram_read_bytes_per_bank"] == banks
        assert counters["dram_read_bytes"] == sum(banks)
        assert counters["dram_reads"] == sum(banks) // 16384
        assert counters["mma"] == sum(banks) // (16 * 16 * 4)
        assert counters["mvmul"] == 4 * counters["mma"]
    assert [c["dram_read_bytes"] for c in experts["chips"]] == [n * block.plan["expert_bytes"] for n in (3, 1, 1, 2)]
    _check_transfers(attention, ATTENTION_PAYLOAD, ATTENTION_DISPATCH_BYTES)
    _check_transfers(experts, EXPERT_PAYLOAD, EXPERT_DISPATCH_BYTES)
    assert residual["links"] == []
    assert totals["ethernet_tx_commands"] == 12
    per_edge = ATTENTION_DISPATCH_BYTES + EXPERT_DISPATCH_BYTES + 2 * PARTIAL_BYTES
    assert totals["ethernet_tx_bytes"] == totals["ethernet_rx_bytes"] == 3 * per_edge
    assert totals["ethernet_off_board_tx_bytes"] == 2 * per_edge
    assert totals["ethernet_payload_bytes"] == 3 * (ATTENTION_PAYLOAD + EXPERT_PAYLOAD + 2 * VECTOR_BYTES)


def _check_projection_workers(phase, plan):
    # Every chip in the sample owns active experts, and every local core
    # owns at least one whole strip of each wide projection.
    assert phase["scheduled_cores"] == plan["chips"] * plan["cores"]
    for chip in range(plan["chips"]):
        cores = [core for core in phase["cores"] if core["chip"] == chip]
        assert len(cores) == plan["cores"]
        assert all(core["scheduled"] and core["mma"] > 0 for core in cores)
        for metric in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert sum(core[metric] for core in cores) == phase["chips"][chip][metric]
        # Every weight matrix is evenly striped. Additional history or
        # compression reads in cached attention use only the KV bank.
        reads = phase["chips"][chip]["dram_read_bytes_per_bank"].copy()
        if phase["name"] == "attention_and_router" and "batch" in phase:
            # Short compressed sessions read one bias row per token and
            # three pool rows per noninitial token on chip 0. All chips
            # scan the current history, except for the position-zero shortcut.
            positions = [row["position"] for row in phase["batch"]]
            history = [pos for pos in positions if pos]
            rows = sum(pos + 1 for pos in history)
            if chip == 0:
                rows += len(positions) + 3 * len(history)
            reads[plan["cache_bank"]] -= rows * deepseek_v4.HEAD_DIM * 4
        assert min(reads) > 0 and len(set(reads)) == 1
        writes = phase["chips"][chip]["dram_write_bytes_per_bank"]
        assert sum(writes) == writes[plan["cache_bank"]]
        # Remote cores return output strips by NoC. Only the controller
        # may transfer KV and compressor state to DRAM.
        assert all(core["dram_write_bytes"] == 0 for core in cores if core["core"])


def _check_transfers(phase, payload, dispatch):
    # Chip 1 forwards dispatch to chip 2 and reduces its return locally.
    totals = phase["totals"]
    chips = phase["chips"]
    expected_links = {}
    for parent, tx, child, rx in ROUTES:
        off_board = (parent, child) != (0, 1)
        expected_links[parent, tx, child, rx] = (payload, dispatch, off_board)
        expected_links[child, rx, parent, tx] = (VECTOR_BYTES, PARTIAL_BYTES, off_board)
    assert len(phase["links"]) == totals["ethernet_tx_commands"] == 6
    assert {
        (link["source_chip"], link["source_port"], link["destination_chip"], link["destination_port"]): (
            link["payload_bytes"],
            link["bytes"],
            link["off_board"],
        )
        for link in phase["links"]
    } == expected_links
    partial = PARTIAL_BYTES
    assert [c["ethernet_tx_bytes"] for c in chips] == [2 * dispatch, dispatch + partial, partial, partial]
    assert [c["ethernet_rx_bytes"] for c in chips] == [2 * partial, dispatch + partial, dispatch, dispatch]
    assert [c["ethernet_off_board_tx_bytes"] for c in chips] == [dispatch, dispatch, partial, partial]
    assert totals["ethernet_tx_bytes"] == totals["ethernet_rx_bytes"] == 3 * (dispatch + partial)
    assert totals["ethernet_off_board_tx_bytes"] == 2 * (dispatch + partial)
    assert totals["ethernet_payload_bytes"] == 3 * (payload + VECTOR_BYTES)


@pytest.mark.skipif(not SIMULATOR, reason="set COMPOSIT_BLACKHOLE_X4_SIMULATOR to libttsim_bh_x4.so")
def test_v4_ragged_prefill_decode(tmp_path):
    block = blackhole_v4.DecoderBlock(tmp_path)
    _, weights, ids = deepseek_v4.sample(seed=11, compression=True)
    # Two distinct hash rows. Reuse one expert's synthetic weights for
    # expert 97, which runs on a different chip than expert 383.
    for projection in ("gate", "up", "down"):
        weights[f"expert_97_{projection}"] = weights[f"expert_383_{projection}"]
    routes = {11: ids, 22: (95, 96, 192, 288, 383, 97)}
    rng = np.random.default_rng(27)
    a = rng.standard_normal((3, 4, 7168), dtype=np.float32)
    b = rng.standard_normal((4, 4, 7168), dtype=np.float32)
    expected_a = deepseek_v4.reference_sequence(a, weights, [routes[i] for i in (11, 22, 22)])
    expected_b = deepseek_v4.reference_sequence(b, weights, [routes[i] for i in (22, 11, 22, 22)])
    profile = tmp_path / "requests.json"
    with block.session(weights, routes, library=SIMULATOR, profile_path=profile) as session:
        prompt = session.prefill({"A": a[:1]}, token_ids={"A": [11]})

        def next_step(outputs):
            assert outputs["A"].shape == a[1].shape
            assert outputs["B"].shape == b[:3].shape
            assert session.lengths == {"A": 2, "B": 3}
            # The caller supplies the next states in a different batch order.
            return {"B": b[3], "A": a[2]}, {"A": 22, "B": 22}

        mixed, decoded = session.decode_loop(
            {"A": a[1], "B": b[:3]},
            token_ids={"A": 22, "B": [22, 11, 22]},
            max_steps=2,
            next_step=next_step,
        )
        assert session.lengths == {"A": 3, "B": 4}
        session.release("A")
        fresh = session.prefill({"C": a[:1]}, token_ids={"C": [11]})
        np.testing.assert_array_equal(fresh["C"], prompt["A"])

    actual_a = np.stack((prompt["A"][0], mixed["A"], decoded["A"]))
    actual_b = np.concatenate((mixed["B"], decoded["B"][None]))
    for actual, expected in ((actual_a, expected_a), (actual_b, expected_b)):
        relative = np.linalg.norm(actual - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
        assert np.all(relative < 0.01), relative

    # Eight tokens in four physical launches. The mixed launch shares the
    # attention projections and seven distinct routed experts across four rows.
    batches = [
        [(0, 0, False)],
        [(0, 1, True), (1, 0, False), (1, 1, False), (1, 2, False)],
        [(1, 3, True), (0, 2, True)],
        [(0, 0, False)],
    ]
    report = json.loads(profile.read_text())
    assert report["totals"]["host_relay_bytes"] == 0
    phases = report["phases"]
    assert len(phases) == len(batches) * 3
    for index, batch in enumerate(batches):
        attention, experts, residual = phases[3 * index : 3 * index + 3]
        assert [p["name"] for p in (attention, experts, residual)] == ["attention_and_router", "experts", "residual"]
        for phase in (attention, experts, residual):
            assert phase["generation"] == index + 1
            if len(batch) == 1:
                assert (phase["slot"], phase["position"]) == batch[0][:2]
            assert [(row["slot"], row["position"], row["decode"]) for row in phase["batch"]] == batch
        _check_projection_workers(attention, block.plan)
        _check_projection_workers(experts, block.plan)
        # Reading and updating residuals uses local NoC only, including
        # for mixed batches. Only KV and compressor updates write DRAM.
        assert residual["totals"]["dram_read_bytes"] == residual["totals"]["dram_write_bytes"] == 0
        assert attention["totals"]["dram_write_bytes"] == len(batch) * (4 + 3) * 512 * 4
        # The short contexts here each fit a single KV tile. Position zero
        # uses the analytic sink fast path. Later positions have two matrix
        # products for each block of eight heads, with depth 512 / 16.
        cached = sum(position > 0 for _, position, _ in batch)
        flash_per_chip = cached * (32 // 8) * (512 // 16) * 2
        assert attention["totals"]["mma"] == 1_218_048 + 4 * flash_per_chip
        assert [chip["mma"] for chip in attention["chips"]] == [
            base + flash_per_chip for base in (382_464, 278_528, 278_528, 278_528)
        ]
        assert attention["totals"]["ethernet_tx_bytes"] == 3 * (len(batch) * (ATTENTION_PAYLOAD + VECTOR_BYTES) + 32)
        # The shared expert also runs on chip 0. Each chip reads each
        # distinct expert's weights once, even for repeated routes.
        per_chip = [(3, 1, 1, 2), (3, 2, 1, 2), (2, 2, 1, 2), (3, 1, 1, 2)][index]
        assert experts["totals"]["mma"] == sum(per_chip) * 258_048
        assert [c["dram_read_bytes"] for c in experts["chips"]] == [n * block.plan["expert_bytes"] for n in per_chip]


@pytest.mark.skipif(not os.environ.get("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires a stock Galaxy")
def test_v4_on_galaxy_submesh(tmp_path):
    block = mosaic.compile(deepseek_v4.DecoderLayer(), backend="sonic", target="galaxy", output_path=tmp_path)
    assert block.plan["chips"] == 4
    assert block.plan["cores"] == 130
    assert block.plan["routes"] == ((0, 4, 1, 2), (1, 4, 2, 2), (2, 4, 3, 2))
    state, weights, ids = deepseek_v4.sample(seed=11)
    expected = deepseek_v4.reference(state, weights, ids)
    path = tmp_path / "layer0-galaxy.json"
    actual = block(state, weights, ids, profile_path=path)
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.01
    report = json.loads(path.read_text())
    assert report["totals"]["host_relay_bytes"] == 0
    assert report["totals"]["ethernet_tx_commands"] == 12
    for phase in report["phases"][:2]:
        _check_projection_workers(phase, block.plan)
