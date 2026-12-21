"""The RGB stem retains seven full image rows and two padded filter slices."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_rgb_stem_ring(tmp_path):
    rng = np.random.default_rng(1203)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    image = tensor(3, 73, 63, 3)
    x = cnp.nn.convolution(image, tensor(64, 7, 7, 3), strides=(2, 2), padding=(3, 3), channels_last=True)
    variance = cnp.asarray(rng.random(64, dtype=np.float32))
    y = cnp.nn.relu(batch_norm(x, tensor(64), variance, tensor(64), tensor(64)))
    z = cnp.nn.convolution(y, tensor(16, 1, 1, 64), channels_last=True)

    def compile_graph(name, tune):
        return mosaic.compile(z, backend="sonic", target="blackhole", output_path=tmp_path / name, autotune=tune)

    run = compile_graph("ring", True)
    p = run.plan["performance"]
    (op,) = (o for o in p["operations"] if o.get("rgb_stem"))
    assert op["patch_cache_bytes"] == 7 * (224 * 3 + 32) * 4
    assert op["resident_filter_bytes"] == 64 * 160 * 4
    assert op["resident_norm_bytes"] == 4 * 64 * 4
    assert op["mma"] == 3 * 37 * 4 * 40
    assert op["max_mma_per_core"] == 4 * 40
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected = compile_graph("reference", False)()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        assert totals["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
@pytest.mark.parametrize(
    "planar,batch,peak_rows", [(True, 3, 3), (False, 3, 3), (True, 9, 9)], ids=["nchw", "nhwc", "two_waves"]
)
def test_rgb_stem_pool_halos(tmp_path, planar, batch, peak_rows):
    rng = np.random.default_rng(5521)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    # Worker cuts cross image boundaries. Batch 9 also reuses the halo
    # scratch between two unequal waves of four and five images.
    image = cnp.transpose(tensor(batch, 3, 224, 224), (0, 2, 3, 1)) if planar else tensor(batch, 224, 224, 3)
    conv = cnp.nn.convolution(image, tensor(64, 7, 7, 3), strides=(2, 2), padding=(3, 3), channels_last=True)
    variance = cnp.asarray(rng.random(64, dtype=np.float32))
    activation = cnp.nn.relu(batch_norm(conv, tensor(64), variance, tensor(64), tensor(64)))
    pooled = cnp.nn.max_pool(activation, channels_last=True, kernel_size=(3, 3), strides=(2, 2), padding=(1, 1))
    output = cnp.transpose(pooled, (0, 3, 1, 2))

    def compile_graph(name, *outputs):
        return mosaic.compile(*outputs, backend="sonic", target="blackhole", output_path=tmp_path / name, autotune=True)

    run = compile_graph("paired", output)
    perf = run.plan["performance"]
    (stem,) = (op for op in perf["operations"] if op.get("rgb_stem"))
    (pool,) = (op for op in perf["operations"] if op.get("pool_strip_pixels"))
    assert stem["fused_pool_index"] == pool["index"]
    assert ("fused_interleave_index" in stem) == planar
    if planar:
        assert "work.element.interleave<3,50176>" not in run.assembly_path.with_suffix(".cpp").read_text()
        assert all(op["index"] != stem["fused_interleave_index"] for op in perf["operations"])
    assert stem["pool_halo_bytes"] == 113 * 64 * 4
    assert stem["stem_multicast_bytes"] == stem["resident_filter_bytes"] + stem["resident_norm_bytes"]
    assert stem["patch_cache_bytes"] == 20 * (224 * 3 + 32) * 4
    assert stem["max_mma_per_core"] == peak_rows * 14 * 40
    assert stem["mma"] == batch * 112 * 14 * 40
    assert pool["noc_bytes"] < batch * 112 * 112 * 64 * 4
    assert ".equ SONIC_STEM_POOL, 1" in run.assembly_path.read_text()

    # An externally requested activation cannot be consumed in place.
    reference = compile_graph("shared", activation, output)
    assert not any("fused_pool_index" in op for op in reference.plan["performance"]["operations"])
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        _, expected = reference()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == perf[key]
        assert totals["dram_read_bytes_per_bank"] == list(perf["dram_read_bytes_per_bank"])
