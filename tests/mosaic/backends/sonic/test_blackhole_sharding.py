"""Galaxy row sharding and the single-chip operations surrounding it."""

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
galaxy = pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires libttsim_bh_x32.so")


@pytest.mark.parametrize(
    "rows,depth,columns,sharded",
    [
        (8, 64, 16, False),
        (248, 64, 2176, False),  # 4,216 tiles, but only 31 strips of eight rows.
        (256, 64, 2064, False),  # 32 strips with only 129 tiles each.
        (256, 63, 2080, False),  # Too little work to gather an intermediate.
        (256, 64, 2080, True),  # Exactly 32 x 130 output tiles.
    ],
)
def test_galaxy_sharding_cutoff(tmp_path, rows, depth, columns, sharded):
    x = cnp.asarray(np.ones((rows, depth), dtype=np.float32))
    w = cnp.asarray(np.ones((depth, columns), dtype=np.float32))
    run = mosaic.compile(cnp.nn.relu(x @ w), backend="sonic", target="galaxy", output_path=tmp_path)
    plan = run.plan
    projection = plan["methods"].index("projection")
    relu = plan["methods"].index("pointwise")
    assert plan["op_chips"][relu] == plan["op_chips"][projection]
    if sharded:
        assert plan["op_chips"][projection] == 32
        assert plan["cores_per_stage"] == (130,) * 32
    else:
        assert plan["op_chips"][projection] == 1
        assert plan["stages"] == 2
        assert (plan["op_stages"][projection], plan["op_stages"][relu]) == (0, 1)


def test_galaxy_two_sided_transfers_keep_shallow_product_local(tmp_path):
    a = cnp.asarray(np.ones((256, 64), dtype=np.float32))
    b = cnp.asarray(np.ones((64, 2080), dtype=np.float32))
    result = cnp.nn.relu(cnp.nn.relu(a) @ b)
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert run.plan["stages"] == 3
    assert all(chips == 1 for chips in run.plan["op_chips"])


def _check_sharded(tmp_path, result, expected, depth, placement):
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    plan = run.plan
    assert plan["stages"] == plan["chips"] == 32
    assert plan["cores_per_stage"] == (130,) * 32
    ops = [
        (method, chips) for method, chips in zip(plan["methods"], plan["op_chips"], strict=True) if method != "input"
    ]
    assert ops == placement
    assert all(cores == 130 for chips, cores in zip(plan["op_chips"], plan["op_cores"], strict=True) if chips == 32)

    path = tmp_path / "shards.json"
    np.testing.assert_array_equal(run(profile_path=path), expected, strict=True)
    report = json.loads(path.read_text())
    assert report["host_relays"] == []
    (phase,) = report["phases"]
    assert phase["scheduled_cores"] == 32 * 130
    # Even the smallest shard in these cases contains at least 130 tiles.
    assert all(core["mma"] > 0 for core in phase["cores"])
    # Round up once for each axis of the whole product. A chip boundary
    # must neither repeat a partial tile nor drop the final strip.
    columns = expected.shape[-1]
    rows = expected.size // columns
    tiles = ((rows + 7) // 8) * ((columns + 15) // 16) * ((depth + 15) // 16)
    work = [chip["mma"] for chip in phase["chips"]]
    assert len(work) == 32 and min(work) > 0
    assert sum(work) == phase["totals"]["mma"] == tiles
    assert phase["totals"]["mvmul"] == 4 * tiles
    return phase["totals"]


@galaxy
def test_galaxy_uneven_matmul(tmp_path):
    # 33 output strips on 32 chips. The extra strip has just one valid row.
    rng = np.random.default_rng(41)
    a = rng.integers(-3, 4, (257, 17)).astype(np.float32)
    b = rng.integers(-3, 4, (17, 2080)).astype(np.float32)
    result = cnp.asarray(a) @ cnp.asarray(b)
    _check_sharded(tmp_path, result, a @ b, 17, [("projection", 32)])


@galaxy
def test_galaxy_batched_matmul_with_partial_heads(tmp_path):
    # Some ranks own one strip of one matrix and six of the next.
    rng = np.random.default_rng(46)
    a = rng.integers(-3, 4, (31, 64, 17)).astype(np.float32)
    b = rng.integers(-3, 4, (17, 320)).astype(np.float32)
    result = cnp.asarray(a) @ cnp.asarray(b)
    _check_sharded(tmp_path, result, a @ b, 17, [("projection", 32)])


@galaxy
def test_galaxy_strided_convolution(tmp_path):
    # 129 x 129 output pixels cross image rows at shard boundaries. Both
    # the flattened patch depth (27) and the output channels (17) have tails.
    rng = np.random.default_rng(42)
    image = rng.integers(-2, 3, (1, 257, 257, 3)).astype(np.float32)
    filters = rng.integers(-2, 3, (17, 3, 3, 3)).astype(np.float32)
    result = cnp.nn.convolution(
        cnp.asarray(image), cnp.asarray(filters), channels_last=True, padding=(1, 1), strides=(2, 2)
    )
    _check_sharded(tmp_path, result, cnp.evaluate(result), 27, [("convolution", 32)])


@galaxy
def test_galaxy_scatter_convolution_halos(tmp_path):
    # The shard containing the batch boundary needs rows from both images.
    # Neighbouring shards within each image need overlapping input rows.
    rng = np.random.default_rng(47)
    image = rng.integers(-2, 3, (2, 67, 65, 16)).astype(np.float32)
    filters = rng.integers(-2, 3, (64, 3, 3, 16)).astype(np.float32)
    result = cnp.nn.convolution(
        cnp.nn.relu(cnp.asarray(image)), cnp.asarray(filters), channels_last=True, padding=(1, 1)
    )
    result = cnp.nn.relu(result)
    placement = [("pointwise", 1), ("convolution", 32), ("pointwise", 32)]
    counters = _check_sharded(tmp_path, result, cnp.evaluate(result), 144, placement)
    assert counters["ethernet_payload_bytes"] > 0


@galaxy
def test_galaxy_pointwise_shards(tmp_path):
    # Carry the same row bands backward to ReLU and forward to bias.
    rng = np.random.default_rng(43)
    x = rng.integers(-3, 4, (256, 128)).astype(np.float32)
    w = rng.integers(-3, 4, (128, 2065)).astype(np.float32)
    bias = rng.integers(-3, 4, (2065,)).astype(np.float32)
    result = cnp.nn.relu(cnp.asarray(x)) @ cnp.asarray(w) + cnp.asarray(bias)
    expected = np.maximum(x, 0) @ w + bias
    placement = [("pointwise", 32), ("projection", 32), ("pointwise", 32)]
    counters = _check_sharded(tmp_path, result, expected, 128, placement)
    assert counters["ethernet_tx_bytes"] == 0
    assert counters["dram_read_bytes"] == x.nbytes + 32 * (w.nbytes + bias.nbytes)
    assert counters["dram_write_bytes"] == expected.nbytes


@galaxy
def test_galaxy_scatter_and_gather(tmp_path):
    # Transposes change the row bands, forcing exchanges on both sides.
    # The partial last column tile leaves a short transfer on every chip.
    rng = np.random.default_rng(48)
    x = rng.integers(-3, 4, (128, 2, 128)).astype(np.float32)
    w = rng.integers(-3, 4, (128, 2065)).astype(np.float32)
    axes = (1, 0, 2)
    result = cnp.transpose(cnp.transpose(cnp.asarray(x), axes) @ cnp.asarray(w), axes)
    expected = (x.transpose(axes) @ w).transpose(axes)
    placement = [("kernel", 1), ("projection", 32), ("kernel", 1)]
    counters = _check_sharded(tmp_path, result, expected, 128, placement)
    # Each link may carry both data and ACKs in the same direction.
    # Count complete 8-row bands beyond each hop from the two owners.
    transfers = []
    for owner, size in [(14, x.nbytes), (16, expected.nbytes)]:
        for cut in range(31):
            bands = cut + 1 if cut < owner else 31 - cut
            transfers.append(bands * (size // 32))
    acks = sum((size + 262143) // 262144 for size in transfers)
    assert counters["ethernet_payload_bytes"] == sum(transfers)
    assert counters["ethernet_ack_commands"] == acks
    assert counters["ethernet_tx_commands"] == acks + sum((size + 8191) // 8192 for size in transfers)


@galaxy
def test_galaxy_residual_with_local_reader(tmp_path):
    # A transpose needs the complete product. Both ReLU and the residual
    # add still need only one band per chip, including the add's RHS.
    rng = np.random.default_rng(51)
    x = rng.integers(-2, 3, (256, 64)).astype(np.float32)
    w = rng.integers(-2, 3, (64, 2080)).astype(np.float32)
    product = cnp.asarray(x) @ cnp.asarray(w)
    result = cnp.nn.relu(product) + product
    run = mosaic.compile(result, cnp.transpose(product, (1, 0)), backend="sonic", target="galaxy", output_path=tmp_path)
    assert run.plan["op_chips"].count(32) == 3
    profile = tmp_path / "residual.json"
    output, transposed = run(profile_path=profile)
    expected = x @ w
    np.testing.assert_array_equal(transposed, expected.T, strict=True)
    np.testing.assert_array_equal(output, np.maximum(expected, 0) + expected, strict=True)
    totals = json.loads(profile.read_text())["phases"][0]["totals"]
    # Gather, scatter twice, and forward the product across three cuts.
    owners = [
        stage
        for method, stage in zip(run.plan["methods"], run.plan["op_stages"], strict=True)
        if method in ("projection", "pointwise")
    ]
    hops = sum(abs(owner - rank) for owner in owners for rank in range(32))
    assert totals["ethernet_payload_bytes"] == expected.nbytes * 3 + hops * (expected.nbytes // 32)


def test_galaxy_pointwise_stops_at_reshape_and_requested_output(tmp_path):
    x = cnp.nn.relu(cnp.asarray(np.ones((128, 256), dtype=np.float32)))
    w = cnp.asarray(np.ones((128, 2080), dtype=np.float32))
    product = cnp.reshape(x, (256, 128)) @ w
    result = cnp.nn.relu(product)
    run = mosaic.compile(result, product, backend="sonic", target="galaxy", output_path=tmp_path)
    assert run.plan["op_chips"].count(32) == 1
    assert run.plan["op_chips"][run.plan["methods"].index("projection")] == 32


@pytest.mark.parametrize(
    "target,library", [("blackhole", "TT_METAL_SIMULATOR"), ("quietbox", "COMPOSIT_BLACKHOLE_X4_SIMULATOR")]
)
def test_large_matmul_stays_local_on_smaller_systems(tmp_path, target, library):
    if not os.getenv(library):
        pytest.skip(f"requires {library}")
    rng = np.random.default_rng(44)
    a = rng.integers(-3, 4, (256, 5)).astype(np.float32)
    b = rng.integers(-3, 4, (5, 2080)).astype(np.float32)
    run = mosaic.compile(cnp.asarray(a) @ cnp.asarray(b), backend="sonic", target=target, output_path=tmp_path)
    assert run.plan["op_chips"][run.plan["methods"].index("projection")] == 1
    assert run.plan["cores_per_stage"] == (120,)
    np.testing.assert_array_equal(run(), a @ b, strict=True)


@galaxy
@pytest.mark.parametrize("reuse", [False, True])
def test_galaxy_keeps_compatible_shards_and_shared_weight(tmp_path, reuse):
    # 1,040 row strips divide into shards of 32 or 33 strips. The second
    # product needs exactly the rows already present on each chip.
    rng = np.random.default_rng(45)
    x = rng.integers(-2, 3, (8320, 64)).astype(np.float32)
    w = np.eye(64, dtype=np.float32)[rng.permutation(64)]
    a, weight = cnp.asarray(x), cnp.asarray(w)
    bias = rng.integers(-2, 3, (64,)).astype(np.float32)
    result = (cnp.asarray(bias) - (a @ weight)) @ weight
    run = mosaic.compile(
        result,
        a,
        backend="sonic",
        target="galaxy",
        constants=[weight],
        reuse_buffers=reuse,
        output_path=tmp_path,
    )
    assert run.plan["op_chips"].count(32) == 3
    path = tmp_path / "chain.json"
    out = [np.empty_like(x), np.empty_like(x)]
    actual, original = run(out=out, profile_path=path)
    assert actual is out[0] and original is out[1]
    np.testing.assert_array_equal(actual, (bias - (x @ w)) @ w, strict=True)
    np.testing.assert_array_equal(original, x, strict=True)
    counters = json.loads(path.read_text())["totals"]
    assert counters["mma"] == 2 * 4160 * 4
    assert counters["dram_write_bytes"] == actual.nbytes
    assert counters["ethernet_tx_bytes"] == counters["host_relay_bytes"] == 0


def test_galaxy_column_workers_contend_for_one_strip(tmp_path):
    # One 4 KiB strip per rank, consumed by all 130 column workers.
    x = cnp.asarray(np.ones((256, 128), dtype=np.float32))
    w = cnp.asarray(np.ones((128, 2080), dtype=np.float32))
    y = cnp.nn.relu(x @ w)

    def compile_plan(name, **kwargs):
        run = mosaic.compile(y, backend="sonic", target="galaxy", output_path=tmp_path / name, **kwargs)
        return run.plan["performance"]

    regular = compile_plan("regular")
    slow = compile_plan("slow", performance_model={"noc_bytes_per_cycle": 16})
    op, slower = (plan["operations"][0] for plan in (regular, slow))
    assert op["workers"] == 130 and op["chips"] == 32
    # The resource floor already covers one endpoint. Only the excess
    # traffic to the shared page contributes an additional wait.
    excess = 129 * 4096 - op["busiest_noc_bytes"]
    assert excess > 0
    assert slower["firmware_cycles"] - op["firmware_cycles"] == (excess + 15) // 16 - (excess + 31) // 32

    tuned = compile_plan("tuned", autotune=True)
    assert tuned["selected"] == "streaming"
    assert tuned["estimated_cycles"] < regular["estimated_cycles"]
    assert tuned["mma"] == regular["mma"] and tuned["wire_bytes"] == 0
