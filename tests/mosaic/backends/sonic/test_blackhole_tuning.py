"""Check that Sonic's compile-time scores determine the emitted Blackhole firmware."""

import json
from math import ceil
import os
import re
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic

compiler = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
simulator = pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires stock Blackhole TTSim")


def _compile(path, *outputs, **kwargs):
    return mosaic.compile(*outputs, output_path=path, backend="sonic", target="blackhole", **kwargs)


def test_performance_inputs(tmp_path):
    x = cnp.nn.relu(cnp.asarray(np.ones(2, dtype=np.float32)))
    for backend in ("sonic", "x86"):
        with pytest.raises(ValueError, match="Blackhole target"):
            mosaic.compile(x, output_path=tmp_path, backend=backend, autotune=True)
    with pytest.raises(TypeError, match="autotune"):
        _compile(tmp_path, x, autotune=1)
    with pytest.raises(TypeError, match="mapping"):
        _compile(tmp_path, x, performance_model=42)
    with pytest.raises(ValueError, match="Unknown Blackhole rate"):
        _compile(tmp_path, x, performance_model={"not_a_rate": 1})
    for rate in (False, 1.5, -1, 2**32):
        with pytest.raises(ValueError, match="firmware_percent"):
            _compile(tmp_path, x, performance_model={"firmware_percent": rate})
    for rate in (False, 1.5, -1, 0, 2**32, "1"):
        with pytest.raises(ValueError, match="mma_cycles"):
            _compile(tmp_path, x, performance_model={"mma_cycles": rate})


def _check_cost(run):
    p = run.plan["performance"]
    assert p["scope"] == "graph"
    assert p["estimated_cycles"] <= p["baseline_cycles"]
    feasible = [c for c in p["candidates"] if c["feasible"]]
    best = min(feasible, key=lambda c: c["estimated_cycles"])
    assert best["name"] == p["selected"]
    assert best["stages"] == run.plan["stages"]
    for key in ("dram_bytes", "sram_bytes_per_core"):
        assert best[key] == run.plan[key]
    for key in ("estimated_cycles", "firmware_cycles", "mma", "dram_read_bytes", "dram_write_bytes", "wire_bytes"):
        assert best[key] == p[key] == sum(op[key] for op in p["operations"])
    for key in ("dram_read_bytes", "dram_write_bytes"):
        assert sum(p[key + "_per_bank"]) == p[key]
    for op in p["operations"]:
        i = op["index"]
        assert (op["method"], op["workers"], op["chips"], op["stage"]) == tuple(
            run.plan[key][i] for key in ("methods", "op_cores", "op_chips", "op_stages")
        )
        local = max(op["compute_cycles"], op["noc_cycles"], op["dram_cycles"])
        assert op["estimated_cycles"] == local + op["sync_cycles"] + op["ethernet_cycles"] + op["firmware_cycles"]
    r, rates = p["roofline"], p["rates"]
    assert best["roofline"] == r
    assert r["tile_flops"] == p["mma"] * 4096

    def ideal(work, chips, workers, bandwidth=rates["dram_bytes_per_cycle"]):
        compute = ceil(work["mma"] * rates["mma_cycles"] / (chips * workers))
        dram = ceil((work["dram_read_bytes"] + work["dram_write_bytes"]) / (8 * chips * bandwidth))
        return max(compute, dram)

    chips = run.plan["chips"]
    cores = 130 if chips == 32 else 120
    issue = p["issue_roofline"]
    assert issue == best["issue_roofline"] == p["forward_issue_roofline"]
    active = run.plan["stages"]
    assert issue["cores"] == active * cores
    assert issue["matrix_cycles"] == ceil(p["mma"] * p["fidelity_phases"] / issue["cores"])
    assert issue["placed_matrix_cycles"] == sum(
        ceil(op["mma"] * p["fidelity_phases"] / (op["chips"] * op["workers"])) for op in p["operations"]
    )
    assert issue["busiest_matrix_cycles"] == sum(
        op["max_mma_per_core"] * p["fidelity_phases"] for op in p["operations"]
    )
    assert issue["dram_cycles"] == ceil(
        (p["dram_read_bytes"] + p["dram_write_bytes"]) / (active * 8 * rates["dram_bytes_per_cycle"])
    )
    assert issue["noc_cycles"] == ceil(p["noc_bytes"] / (issue["cores"] * rates["noc_bytes_per_cycle"]))
    assert issue["cycles"] == max(issue["matrix_cycles"], issue["dram_cycles"])
    assert issue["with_noc_cycles"] == max(issue["cycles"], issue["noc_cycles"])
    assert r["system_cycles"] == ideal(p, chips, cores)
    port1 = sum(p["dram_read_bytes_port1_per_bank"])
    assert port1 == sum(op.get("dram_read_bytes_port1", 0) for op in p["operations"])
    port0 = p["dram_read_bytes"] + p["dram_write_bytes"] - port1
    endpoint = ceil(max(port0, port1) / (8 * chips * rates["noc_bytes_per_cycle"]))
    assert r["system_noc_fed_cycles"] == max(r["system_cycles"], endpoint)
    assert r["active_cycles"] == ideal(p, run.plan["stages"], cores)
    assert r["placed_cycles"] == sum(ideal(op, op["chips"], op["workers"]) for op in p["operations"])
    assert r["system_cycles"] <= r["active_cycles"] <= r["placed_cycles"] <= r["with_hotspots_cycles"]
    assert r["with_hotspots_cycles"] <= r["with_scalar_cycles"] <= r["with_noc_cycles"]
    assert (
        r["with_noc_cycles"] + p["ethernet_cycles"] + p["sync_cycles"] + p["firmware_cycles"] == p["estimated_cycles"]
    )
    return p


@compiler
def test_firmware_cost_is_separate_from_the_roofline(tmp_path):
    # Hold placement and firmware fixed while scaling the extra costs.
    x, y = (cnp.asarray(np.full((64, 128), v, dtype=np.float32)) for v in (2, 3))
    output = cnp.nn.gelu(cnp.transpose((x + y) / y, (1, 0)))
    plans = []
    for percent in (0, 100, 150):
        run = _compile(tmp_path, output, performance_model={"firmware_percent": percent})
        plans.append(_check_cost(run))
        assert plans[-1]["rates"]["firmware_percent"] == percent
        assert "firmware_cycles" not in run.assembly_path.read_text()

    legacy, default, high = plans
    assert legacy["roofline"] == default["roofline"] == high["roofline"]
    assert legacy["firmware_cycles"] == 0
    assert default["estimated_cycles"] == legacy["estimated_cycles"] + default["firmware_cycles"]
    for old, base, scaled in zip(*(p["operations"] for p in plans), strict=True):
        assert old["firmware_cycles"] == 0 < base["firmware_cycles"]
        assert scaled["firmware_cycles"] == ceil(base["firmware_cycles"] * 1.5)
        assert scaled["estimated_cycles"] == old["estimated_cycles"] + scaled["firmware_cycles"]
    add, divide, transpose, gelu = (op["firmware_cycles"] for op in default["operations"])
    assert add < divide < gelu and transpose > add


@compiler
@simulator
def test_autotune_changes_emitted_products(tmp_path):
    rng = np.random.default_rng(99)
    a, b = (rng.integers(-4, 5, size=shape).astype(np.float32) for shape in ((256, 32), (32, 480)))
    gemm = cnp.asarray(a) @ cnp.asarray(b)
    image = cnp.asarray(a.reshape(1, 16, 16, 32))
    conv = cnp.nn.convolution(image, cnp.asarray(b.T[:, None, None, :].copy()), channels_last=True)

    # Leave no space for shared preloads so the firmware exposes tile reuse in DRAM counters.
    def execute(tune):
        run = _compile(tmp_path, gemm, conv, memory_limit_bytes=524288, autotune=tune)
        p = _check_cost(run)
        assert run.required_bytes <= 524288 and not run.plan["cached_input_bytes"]
        path = tmp_path / f"products-{tune}.json"
        for result in run(profile_path=path):
            np.testing.assert_array_equal(result.reshape(256, 480), a @ b)
        measured = json.loads(path.read_text())["totals"]
        assert measured["mma"] == p["mma"] == 3840
        assert measured["dram_write_bytes"] == p["dram_write_bytes"] == 2 * 256 * 480 * 4
        assert measured["dram_read_bytes"] == p["dram_read_bytes"]
        return p, measured["dram_read_bytes"]

    base, before = execute(False)
    tuned, after = execute(True)
    assert before > after
    assert tuned["estimated_cycles"] < tuned["baseline_cycles"] == base["estimated_cycles"]
    assert tuned["selected"] == "blocked"
    assert len(base["candidates"]) == 1
    assert all(op["alternatives"] > 1 for op in tuned["operations"])
    # Input order determines which tensors share a bank. Depending on
    # the layout, changing the block, worker count or both can win.
    assert any(
        (a["workers"], a["block"]) != (b["workers"], b["block"])
        for a, b in zip(base["operations"], tuned["operations"], strict=True)
    )


@compiler
def test_independent_models_and_ties(tmp_path):
    # Load two shared libraries with identical template options in one process.
    # Their selected plans must stay local to each expression table.
    x = cnp.asarray(np.ones((128, 64), dtype=np.float32))
    y = cnp.asarray(np.ones((64, 128), dtype=np.float32))
    relu = _compile(tmp_path, cnp.nn.relu(x), autotune=True)
    dense = _compile(tmp_path, x @ y, autotune=True)
    first, second = _check_cost(relu), _check_cost(dense)
    assert first["mma"] == 0 and first["selected"] == "baseline"
    assert second["mma"] == 16 * 8 * 4
    assert second["dram_read_bytes"] == (128 * 64 + 64 * 128) * 4
    assert any(c["name"] == "streaming" for c in second["candidates"])


@compiler
@simulator
def test_cached_evaluate_with_rates(tmp_path):
    a = np.arange(-32, 32, dtype=np.float32)
    y = cnp.nn.relu(cnp.asarray(a))
    for _ in range(2):
        out = mosaic.evaluate(
            y,
            output_path=tmp_path,
            backend="sonic",
            target="blackhole",
            autotune=True,
            performance_model={"sync_cycles": 0},
        )
        np.testing.assert_array_equal(out, np.maximum(a, 0))
        a += 1


@compiler
def test_partial_galaxy_grids(tmp_path):
    # One output strip per rank, 128 columns of tiles per strip. This falls
    # short of the original 130-tile threshold by two tiles on each chip.
    a = cnp.asarray(np.ones((256, 128), dtype=np.float32))
    b = cnp.asarray(np.ones((128, 2048), dtype=np.float32))
    run = mosaic.compile_graph(
        a @ b,
        backend="sonic",
        target="galaxy",
        output_path=tmp_path,
        autotune=True,
        performance_model={"mma_cycles": 4096},
    ).bind()
    p = _check_cost(run)
    assert p["selected"] == "wider_shards"
    assert p["mma"] == 32 * 128 * 8
    assert p["max_mma_per_core"] == 8
    assert p["idle_mma_slots"] == 32 * 2 * 8
    assert p["operations"][0]["chips"] == 32 and p["payload_bytes"] == 0
    assert p["estimated_cycles"] < p["baseline_cycles"]
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        path = tmp_path / "shards.json"
        np.testing.assert_array_equal(run(profile_path=path), np.full((256, 2048), 128, dtype=np.float32))
        counters = json.loads(path.read_text())["phases"][0]
        assert counters["totals"]["mma"] == p["mma"]
        assert max(core["mma"] for core in counters["cores"]) == p["max_mma_per_core"]


@compiler
def test_causal_flash_peak_includes_the_last_query_strip(tmp_path):
    q, k, v = (cnp.asarray(np.full((1, 1, 512, 64), i, dtype=np.float32)) for i in range(1, 4))
    y = cnp.nn.scaled_dot_product_attention(q, k, v, is_causal=True)
    run = _compile(tmp_path, y, autotune=True)
    p = _check_cost(run)
    assert p["operations"][0]["method"] == "flash_attention"
    assert p["mma"] == 2 * sum(range(1, 33)) * 8
    assert p["max_mma_per_core"] == 32 * 8


@compiler
def test_linker_can_reject_winning_schedule(tmp_path, monkeypatch):
    from mosaic.backends.sonic import blackhole_program

    original_build = blackhole_program.build
    attempts = 0

    def limited_link(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise MemoryError("image does not fit")
        return original_build(*args, **kwargs)

    monkeypatch.setattr(blackhole_program, "build", limited_link)
    x = cnp.asarray(np.ones(1024, dtype=np.float32))
    run = mosaic.compile(cnp.nn.relu(x) + x, backend="sonic", target="quietbox", output_path=tmp_path, autotune=True)
    p = _check_cost(run)
    assert attempts == 2
    assert p["selected"] == "blocked"
    assert p["operations"][-1]["sfpu"] and p["estimated_cycles"] < p["baseline_cycles"]
    assert run.plan["stages"] == 2
    (rejected,) = [c for c in p["candidates"] if not c["feasible"]]
    assert rejected["name"] == "single_stage" and rejected["rejected"] == "l1_bytes"


@compiler
def test_compact_bands_include_both_convolution_halos(tmp_path):
    # One complete image row per chip. Both neighbors exchange a halo
    # equal to the full local band, including the first and last chip.
    rng = np.random.default_rng(15)
    x = rng.integers(-2, 3, (1, 32, 8, 64)).astype(np.float32)
    left = rng.integers(-1, 2, (128, 1, 1, 64)).astype(np.float32)
    right = rng.integers(-1, 2, (128, 3, 1, 128)).astype(np.float32)
    hidden = cnp.nn.convolution(cnp.asarray(x), cnp.asarray(left), channels_last=True)
    y = cnp.nn.convolution(hidden, cnp.asarray(right), channels_last=True, padding=(1, 0))
    run = mosaic.compile(
        y,
        output_path=tmp_path,
        backend="sonic",
        target="galaxy",
        autotune=True,
        performance_model={"mma_cycles": 65536},
        memory_limit_bytes=524288 + 4096,
    )
    perf = _check_cost(run)
    first, last = perf["operations"]
    assert first["chips"] == last["chips"] == 32
    assert first["band_bytes"] == 8 * 128 * 4
    assert last["band_bytes"] == 0
    assert perf["payload_bytes"] == 2 * 31 * first["band_bytes"]
    assert run.plan["sram_bytes_per_core"] == 4096
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        padded = np.pad(x @ left[:, 0, 0].T, ((0, 0), (1, 1), (0, 0), (0, 0)))
        expected = sum(padded[:, j : j + 32] @ right[:, j, 0].T for j in range(3))
        path = tmp_path / "halo.json"
        np.testing.assert_array_equal(run(profile_path=path), expected)
        measured = json.loads(path.read_text())["totals"]
        assert measured["dram_write_bytes"] == perf["dram_write_bytes"] == expected.nbytes
        assert measured["ethernet_payload_bytes"] == perf["payload_bytes"]


@compiler
def test_distributed_intermediate_requires_representable_band_end(tmp_path):
    # Each rank could store its 128 MiB slice in SRAM, but the final
    # global byte offset of this 4 GiB intermediate would wrap to zero.
    x = cnp.asarray(np.zeros((2097152, 1), dtype=np.float32))
    first = cnp.asarray(np.zeros((1, 512), dtype=np.float32))
    second = cnp.asarray(np.zeros((512, 1), dtype=np.float32))
    with pytest.raises(MemoryError):
        mosaic.compile(x @ first @ second, output_path=tmp_path, backend="sonic", target="galaxy", autotune=True)


@compiler
@simulator
def test_weight_preload_ports_and_partial_k(tmp_path):
    # The last slice is just three words deep. Keep the physical upload
    # compact and synthesize the 13 missing rows in L1. The RHS spans
    # all eight DRAM banks, with partial stripes at its ends.
    rng = np.random.default_rng(161)
    x = rng.integers(-2, 3, size=(128, 259)).astype(np.float32)
    w = rng.integers(-2, 3, size=(259, 512)).astype(np.float32)
    y = cnp.asarray(x) @ cnp.asarray(w)
    tuned = _compile(tmp_path, y, autotune=True)
    p = _check_cost(tuned)
    (op,) = p["operations"]
    assert op["packed_rhs"] and op["row_input"] and op["replay_words_per_mma"] == 15
    assert p["dram_read_bytes"] == x.nbytes + w.nbytes
    # Independently walk the emitted load in cache lines. The final
    # partial pair of pages need not be split equally between ports.
    source = tuned.assembly_path.with_suffix(".cpp").read_text()
    (preload,) = re.findall(r"io\.preload\((\d+)u,(\d+)u,(\d+),true\)", source)
    dest, src, length = map(int, preload)
    assert length == w.nbytes
    port1 = [0] * 8
    for offset in range(0, length, 64):
        if (dest + offset) // 4096 % 2:
            port1[(src + offset) // 65536 % 8] += 64
    assert min(port1) >= 32768
    assert port1 == list(p["dram_read_bytes_port1_per_bank"])
    assert op["dram_read_bytes_port1"] == sum(port1)
    path = tmp_path / "ports.json"
    np.testing.assert_array_equal(tuned(profile_path=path), x @ w)
    counters = json.loads(path.read_text())["totals"]
    assert counters["dram_read_bytes_per_bank"] == list(p["dram_read_bytes_per_bank"])
    assert counters["dram_write_bytes"] == 128 * 512 * 4
    assert counters["mma"] == p["mma"] == 16 * 17 * 32


@compiler
def test_convolution_charges_the_worker_with_the_short_strip(tmp_path):
    # Both grids run seven strips by sixteen panels, one tile per worker.
    # The extra row fills on the last worker outweigh the avoided gathers.
    ops = []
    for width in (7, 8):
        x = cnp.asarray(np.ones((1, 7, width, 256), dtype=np.float32))
        w = cnp.asarray(np.ones((256, 1, 1, 256), dtype=np.float32))
        output = cnp.nn.convolution(x, w, channels_last=True)
        run = _compile(tmp_path, output, autotune=True)
        (op,) = _check_cost(run)["operations"]
        assert op["row_input"] and op["packed_rhs"]
        assert op["workers"] == 112
        ops.append(op)
    short, full = ops
    assert short["mma"] == full["mma"]
    assert short["firmware_cycles"] > full["firmware_cycles"]
