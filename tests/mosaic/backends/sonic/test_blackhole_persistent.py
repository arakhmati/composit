"""Stream jobs keep their four helper processors until BRISC needs the Tensix queues."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)


def test_stream_worker_lifetime(tmp_path):
    rng = np.random.default_rng(737)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    def layer(x, channels, kernel):
        weights = tensor(channels, kernel, kernel, x.shape[-1])
        projected = cnp.nn.convolution(x, weights, padding=(kernel // 2,) * 2, channels_last=True)
        variance = cnp.asarray(rng.random(channels, dtype=np.float32))
        return batch_norm(projected, tensor(channels), variance, tensor(channels), tensor(channels))

    # Two consecutive jobs change both the gather and the pack geometry.
    # The pool reuses their scratch before a second stream launch.
    x = cnp.nn.relu(layer(tensor(1, 33, 33, 320), 64, 1))
    x = layer(x, 128, 3)
    x = cnp.nn.max_pool(x, channels_last=True, kernel_size=(3, 3), strides=(1, 1), padding=(1, 1))
    x = layer(x, 256, 1)
    y = cnp.nn.convolution(x, tensor(16, 1, 1, 256), channels_last=True)

    def compile_graph(name, tune):
        return mosaic.compile(y, output_path=tmp_path / name, backend="sonic", target="blackhole", autotune=tune)

    run = compile_graph("stream", True)
    source = run.assembly_path.with_suffix(".cpp").read_text()
    before, after = source.split("work.image.pool")
    for region, jobs in [(before, 2), (after, 1)]:
        assert region.count("work.stream.launch();") == region.count("harts::stop();") == 1
        start = region.index("work.stream.launch();")
        assert region.index("bh_split_init();") < start
        assert region[start : region.index("harts::stop();")].count("work.stream.run(") == jobs
    if os.getenv("TT_METAL_SIMULATOR"):
        expected = compile_graph("reference", False)()
        profile = tmp_path / "profile.json"
        for actual in (run(), run(profile_path=profile)):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        assert json.loads(profile.read_text())["totals"]["mma"] == run.plan["performance"]["mma"]


def test_local_residual_preload_barrier(tmp_path):
    rng = np.random.default_rng(738)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    def layer(x):
        projected = cnp.nn.convolution(x, tensor(64, 1, 1, 64), channels_last=True)
        variance = cnp.asarray(rng.random(64, dtype=np.float32))
        return batch_norm(projected, tensor(64), variance, tensor(64), tensor(64))

    # Two complete rounds of pages plus 192 words on the first worker.
    x = cnp.nn.relu(layer(tensor(1, 63, 61, 64)))
    hidden = cnp.nn.relu(x + layer(x))
    z = layer(hidden)
    options = dict(backend="sonic", target="blackhole")
    run = mosaic.compile(z + z, output_path=tmp_path / "persistent", autotune=True, **options)
    source = run.assembly_path.with_suffix(".cpp").read_text()
    (residual,) = (op for op in run.plan["performance"]["operations"] if op.get("local_residual"))
    assert residual["sync_events"] == 0
    before, after = source.split("work.element.residual_local(")
    assert "io.invalidate();" not in before[before.index("work.stream.launch();") :]
    release = after[: after.index("work.stream.run(")]
    assert "io.preload(" in release or "io.wait_preload(" in release
    assert release.count("state.grid.barrier();") == 1
    assert "io.invalidate();" not in release
    if os.getenv("TT_METAL_SIMULATOR"):
        reference = mosaic.compile(z + z, output_path=tmp_path / "plain", autotune=False, **options)
        expected = reference()
        profile = tmp_path / "persistent.json"
        for actual in (run(), run(profile_path=profile)):
            np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        assert json.loads(profile.read_text())["totals"]["mma"] == run.plan["performance"]["mma"]


def test_residual_prefetches_pinned_filter(tmp_path):
    rng = np.random.default_rng(34)
    frozen = []

    def constant(data):
        weight = cnp.asarray(data)
        frozen.append(weight)
        return weight

    def project(x, width, channels):
        def vector(value):
            return constant(np.full(channels, value, dtype=np.float32))

        weight = rng.integers(-1, 2, (channels, 1, 1, width)).astype(np.float32)
        y = cnp.nn.convolution(x, constant(weight), channels_last=True)
        return batch_norm(y, vector(0), vector(1 - 1e-5), vector(1), vector(0))

    # Both branches end on a whole round of 120 SRAM pages. The
    # projection consumes the residual immediately after its barrier.
    data = rng.integers(-1, 2, (8, 12, 20, 256)).astype(np.float32)
    x = cnp.asarray(data)
    hidden = cnp.nn.relu(project(x, 256, 1024) + project(x, 256, 1024))
    y = project(hidden, 1024, 256)
    run = mosaic.compile(
        y + y, backend="sonic", target="blackhole", output_path=tmp_path, autotune=True, constants=frozen
    )
    assert not any("prefetch_filter_for" in op for op in run.plan["performance"]["operations"])
    resident = run._resident
    operations = resident.plan["performance"]["operations"]
    (i,) = (i for i, op in enumerate(operations) if "prefetch_filter_for" in op)
    assert operations[i]["local_residual"]
    assert operations[i]["prefetch_filter_for"] == operations[i + 1]["index"]
    assert operations[i + 1]["filter_replica_group"] == 1
    source = resident.assembly_path.with_suffix(".cpp").read_text()
    _, region = source.split("replicate_filter<1,true>")
    assert region.index("residual_local(") < region.index("finish_filter();") < region.index("state.grid.barrier();")
    assert "replicate_filter" not in region
    if os.getenv("TT_METAL_SIMULATOR"):
        expected = run()
        with run.session() as forward:
            np.testing.assert_array_equal(forward().view(np.uint32), expected.view(np.uint32))
            data.fill(0)
            np.testing.assert_array_equal(forward(), np.zeros_like(expected))
