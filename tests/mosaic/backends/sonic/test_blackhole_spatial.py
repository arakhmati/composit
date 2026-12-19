"""Galaxy spatial sharding through VAE normalization and upsampling."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import group_norm
from model_zoo.stable_diffusion.autoencoder_kl import interpolate

pytestmark = pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
galaxy = pytest.mark.skipif(not os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires libttsim_bh_x32.so")


def _project(image, order):
    filters = np.eye(64, dtype=np.float32)[order, None, None, :]
    return cnp.nn.convolution(cnp.asarray(image), cnp.asarray(filters), channels_last=True)


def _placement(run, name):
    return [chips for method, chips in zip(run.plan["methods"], run.plan["op_chips"], strict=True) if method == name]


def _profile(run, path):
    actual = run(profile_path=path)
    report = json.loads(path.read_text())
    assert report["host_relays"] == []
    (phase,) = report["phases"]
    assert phase["scheduled_cores"] == 32 * 130
    assert all(core["mma"] > 0 for core in phase["cores"])
    assert phase["totals"]["dram_write_bytes"] == actual.nbytes
    return actual, phase["totals"]


@galaxy
def test_galaxy_spatial_group_norm(tmp_path):
    # Four image rows per chip. The ramp makes shard-local means and variances
    # very different from those of the full image.
    rng = np.random.default_rng(49)
    image = rng.integers(-2, 3, (1, 128, 68, 64)).astype(np.float32)
    image += (np.arange(128, dtype=np.float32) // 16 - 4)[None, :, None, None]
    bias = rng.integers(-2, 3, 64).astype(np.float32) / 4
    scale = np.linspace(0.5, 1.5, 64, dtype=np.float32)
    shift = rng.integers(-2, 3, 64).astype(np.float32) / 4
    filters = rng.integers(-1, 2, (64, 3, 1, 64)).astype(np.float32) / 16
    # One group has variance near epsilon and one is constant.
    order = rng.permutation(64)
    image[..., order[:4]] /= 2048
    image[..., order[4:8]] = 0
    bias[:8] = 0
    residual = _project(image, order) + cnp.asarray(bias)
    normalized = group_norm(
        residual, cnp.asarray(scale), cnp.asarray(shift), channel_axis=-1, num_groups=16, epsilon=1e-6
    )
    result = cnp.nn.convolution(cnp.nn.silu(normalized), cnp.asarray(filters), channels_last=True, padding=(1, 0))
    result += residual

    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert _placement(run, "convolution") == [32, 32]
    assert _placement(run, "group_norm") == [32]
    assert "reduction" not in run.plan["methods"]
    actual, totals = _profile(run, tmp_path / "group_norm.json")
    np.testing.assert_allclose(actual, cnp.evaluate(result), rtol=3e-3, atol=9e-3)
    assert totals["mma"] == (128 * 68 // 8) * (64 // 16) * (64 // 16 + 192 // 16)
    # One halo row in each direction across each boundary. Each of the two
    # group reductions sends 16 floats up the chain and back down.
    halo_bytes = 2 * 31 * 68 * 64 * 4
    statistics_bytes = 2 * 2 * 31 * 16 * 4
    assert totals["ethernet_payload_bytes"] == halo_bytes + statistics_bytes


@galaxy
def test_galaxy_group_norm_view_before_halo(tmp_path):
    # The final reshape joins G and D into C without moving any pixels.
    image = np.random.default_rng(52).integers(-3, 4, (1, 128, 68, 64)).astype(np.float32)
    grouped = cnp.reshape(cnp.asarray(image), (1, 128, 68, 16, 4))
    centered = grouped - cnp.mean(grouped, axis=(1, 2, 4), keepdims=True)
    variance = cnp.mean(cnp.square(centered), axis=(1, 2, 4), keepdims=True)
    normalized = cnp.reshape(centered / cnp.sqrt(variance + 1e-6), image.shape)
    filters = np.tile(np.eye(64, dtype=np.float32)[:, None, None, :], (1, 3, 1, 1))
    result = cnp.nn.convolution(normalized, cnp.asarray(filters), channels_last=True, padding=(1, 0))
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert _placement(run, "group_norm") == [32]
    actual, totals = _profile(run, tmp_path / "view.json")
    np.testing.assert_allclose(actual, cnp.evaluate(result), rtol=3e-3, atol=5e-3)
    assert totals["ethernet_payload_bytes"] == 2 * 31 * (68 * 64 + 2 * 16) * 4


@pytest.mark.parametrize("case", ["different_axes", "requested_mean", "disabled_fusion"])
def test_galaxy_group_norm_fallback(tmp_path, case):
    result = _project(np.ones((1, 128, 68, 64), dtype=np.float32), np.arange(64))
    grouped = cnp.reshape(result, result.shape[:-1] + (16, 4))
    axes = (1, 4) if case == "different_axes" else (1, 2, 4)
    mean = cnp.mean(grouped, axis=axes, keepdims=True)
    centered = grouped - mean
    variance = cnp.mean(cnp.square(centered), axis=axes, keepdims=True)
    normalized = cnp.reshape(centered / cnp.sqrt(variance + 1e-6), result.shape)
    outputs = (normalized, mean) if case == "requested_mean" else (normalized,)
    run = mosaic.compile(
        *outputs, backend="sonic", target="galaxy", output_path=tmp_path, fuse_kernels=case != "disabled_fusion"
    )
    assert "group_norm" not in run.plan["methods"]
    assert run.plan["methods"].count("reduction") == 2


@galaxy
def test_galaxy_spatial_interpolate(tmp_path):
    rng = np.random.default_rng(50)
    image = rng.integers(-3, 4, (1, 128, 68, 64)).astype(np.float32)
    order = rng.permutation(64)
    result = interpolate(_project(image, order), channels_last=True)
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert _placement(run, "convolution") == [32]
    assert run.plan["op_chips"][-1] == 32
    actual, totals = _profile(run, tmp_path / "interpolate.json")
    expected = image[..., order].repeat(2, axis=1).repeat(2, axis=2)
    np.testing.assert_array_equal(actual, expected, strict=True)
    assert totals["ethernet_payload_bytes"] == 0


def test_galaxy_small_group_norm_stays_local(tmp_path):
    image = cnp.asarray(np.ones((1, 16, 16, 16), dtype=np.float32))
    scale = cnp.asarray(np.ones(16, dtype=np.float32))
    result = group_norm(image, scale, scale, channel_axis=-1, num_groups=4)
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert "group_norm" not in run.plan["methods"]
    assert max(run.plan["op_chips"]) == 1


def test_galaxy_interpolate_split_rows(tmp_path):
    # The same flattened size, but the shards cut through image rows.
    image = np.ones((1, 136, 64, 64), dtype=np.float32)
    result = interpolate(_project(image, np.arange(64)), channels_last=True)
    run = mosaic.compile(result, backend="sonic", target="galaxy", output_path=tmp_path)
    assert _placement(run, "convolution") == [32]
    assert run.plan["op_chips"][-1] == 1


def test_resident_group_norm(tmp_path):
    # 272 pixels per rank and 1,088 runs of 16 elements. The first
    # worker needs space for nine runs because the grid has 130 cores.
    image = np.random.default_rng(83).standard_normal((1, 128, 68, 64), dtype=np.float32)
    grouped = cnp.reshape(cnp.asarray(image), (1, 128, 68, 16, 4))
    centered = grouped - cnp.mean(grouped, axis=(1, 2, 4), keepdims=True)
    variance = cnp.mean(cnp.square(centered), axis=(1, 2, 4), keepdims=True)
    output = cnp.reshape(centered / cnp.sqrt(variance + 1e-6), image.shape)
    run = mosaic.compile(
        output,
        backend="sonic",
        target="galaxy",
        output_path=tmp_path,
        autotune=True,
        performance_model={"scalar_cycles": 64},
    )
    p = run.plan["performance"]
    (norm,) = p["operations"]
    assert norm["method"] == "group_norm" and norm["centered_cache_bytes"] == 9 * 16 * 4
    assert norm["scalar_ops"] == (5 * image.size + 4159) // 4160
    assert p["estimated_cycles"] < p["baseline_cycles"]
    if os.getenv("COMPOSIT_BLACKHOLE_X32_SIMULATOR"):
        path = tmp_path / "centered.json"
        np.testing.assert_allclose(run(profile_path=path), cnp.evaluate(output), rtol=3e-3, atol=5e-3)
        stats = json.loads(path.read_text())["totals"]
        assert stats["ethernet_payload_bytes"] == 4 * 31 * 16 * 4
