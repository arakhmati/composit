"""Check the packed RGB stem, including the numerical boundary before pooling."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm
from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_bfp8_b, unpack_bf16, unpack_bfp8_b


def _pack_relu(values):
    # PACR rounds nonnegative magnitudes up at ties, saturating at 127.
    # Every pixel gets four independent shared exponents.
    groups = values.reshape(-1, 16)
    exponent = np.frexp(groups.max(axis=1, keepdims=True))[1]
    step = np.exp2(exponent - 7)
    codes = np.minimum(np.floor(groups / step + 0.5), 127)
    return (codes * step).astype(np.float32).reshape(values.shape)


def _pack_signed_bf16(values):
    # PACR 0x661 first rounds each BF16 magnitude to six explicit
    # mantissa bits, then rounds against the group's shared exponent.
    bits = np.abs(values).view(np.uint32)
    rounded = ((bits + 0x10000) & 0xFFFE0000).view(np.float32)
    return np.sign(values) * _pack_relu(rounded)


def _pool(values):
    padded = np.pad(values, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows[:, ::2, ::2].max(axis=(-1, -2)).transpose(0, 3, 1, 2)


pytestmark = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)


def test_stem_pool_precision(tmp_path):
    # Three images give each worker at least two convolution rows and
    # exercise both horizontal padding and neighboring workers' halos.
    rng = np.random.default_rng(1231)
    image = rng.standard_normal((3, 3, 224, 224), dtype=np.float32)
    weights = rng.standard_normal((64, 7, 7, 3), dtype=np.float32)
    mean, gain, bias = (cnp.asarray(rng.standard_normal(64, dtype=np.float32)) for _ in range(3))
    variance = cnp.asarray(rng.random(64, dtype=np.float32))

    def compile_stem(data, filter_values, precision):
        source = cnp.transpose(cnp.asarray(data), (0, 2, 3, 1))
        weight = cnp.asarray(filter_values)
        conv = cnp.nn.convolution(source, weight, strides=(2, 2), padding=(3, 3), channels_last=True)
        relu = cnp.nn.relu(batch_norm(conv, mean, variance, gain, bias))
        pool = cnp.nn.max_pool(relu, channels_last=True, kernel_size=(3, 3), strides=(2, 2), padding=(1, 1))
        result = cnp.transpose(pool, (0, 3, 1, 2))
        # Expose the unfused FP32 activation for an independent pooling reference.
        outputs = (relu, result) if precision == "fp32" else (result,)
        return mosaic.compile(
            *outputs,
            constants=[weight],
            backend="sonic",
            target="blackhole",
            output_path=tmp_path / precision,
            autotune=True,
            precision=precision,
        )

    packed = pack_bfp8_b(weights, group_tiles=40)
    reference = compile_stem(
        unpack_bf16(pack_bf16(image)), unpack_bfp8_b(packed, weights.shape, group_tiles=40), "fp32"
    )
    relu, pooled = reference()
    rounded = _pool(_pack_relu(relu))
    assert np.any(rounded != pooled)
    for precision, expected in (("bfp8_b_weights", pooled), ("bfp8_b", rounded)):
        run = compile_stem(image, weights, precision)
        perf = run.plan["performance"]
        (stem,) = (op for op in perf["operations"] if op.get("rgb_stem"))
        assert "fused_interleave_index" in stem and "fused_pool_index" in stem
        assert stem["resident_filter_bytes"] == packed.nbytes == 10880
        assert stem["stem_multicast_bytes"] == 10880 + 4 * 64 * 4
        assert stem["pool_halo_bytes"] == 113 * 64 * 4
        assert {op["format"]: op["storage_bytes"] for op in run.plan["precision_inputs"]} == {
            "bf16": image.size * 2,
            "bfp8_b": packed.nbytes,
        }
        profile = tmp_path / f"{precision}.json"
        actual = run(profile_path=profile)
        np.testing.assert_array_equal(actual, expected)
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes", "dram_write_bytes"):
            assert totals[key] == perf[key]
        assert totals["dram_read_bytes_per_bank"] == list(perf["dram_read_bytes_per_bank"])


def test_folded_stem_bf16_waves(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler
    from mosaic.backends.sonic.blackhole_profile import SonicDevice
    from mosaic.backends.sonic.blackhole_worker import _stripes

    # Signed unit taps make the dot products exact. Exercise RGB and
    # all 49 window positions, plus ties at the BFP8_B pooling boundary.
    rng = np.random.default_rng(1905)
    image = rng.integers(-192, 193, size=(2, 3, 224, 224)).astype(np.float32) / 64
    taps = (np.arange(64) * 13 % 49) * 3 + np.arange(64) % 3
    signs = np.where(np.arange(64) % 3 == 0, -1, 1).astype(np.float32)
    bias = rng.integers(-1, 2, size=64).astype(np.float32) / 64
    y, x_offset, channel = taps // 21, taps // 3 % 7, taps % 3
    weights = np.zeros((64, 8, 8, 4), dtype=np.float32)
    weights[np.arange(64), y, x_offset, channel] = signs
    folded = weights.reshape(64, 4, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4, 5).reshape(64, 4, 4, 16)
    packed = pack_bfp8_b(folded, group_tiles=64).tobytes()
    codes = np.where(bias > 0, 64, np.where(bias < 0, 192, 0)).astype(np.uint8)
    packed += bytes([121]) * 4 + bytes(12) + codes.tobytes()
    # Quantize the 2x2 RGB groups with one padded lane per pixel.
    # Restore the padded NCHW order to sample the original 7x7 taps.
    x = np.pad(image, ((0, 0), (0, 1), (3, 3), (3, 3)))
    groups = x.reshape(2, 4, 115, 2, 115, 2).transpose(0, 2, 4, 3, 5, 1)
    quantized = _pack_signed_bf16(groups)
    assert np.any(quantized != groups)
    x = quantized.transpose(0, 5, 1, 3, 2, 4).reshape(x.shape)
    values = np.stack([x[:, c, i : i + 224 : 2, j : j + 224 : 2] for i, j, c in zip(y, x_offset, channel)], -1)
    signed = _pack_signed_bf16(values * signs)
    assert np.any(signed != values * signs)
    relu = np.maximum(signed + bias, 0)
    expected = _pool(_pack_signed_bf16(relu))
    assert np.any(expected != _pool(relu))

    # Two waves of 112 rows split over 17 cores exercise both halo
    # directions and a partial multicast column.
    source = tmp_path / "stem.cpp"
    source.write_text("""
#include "blackhole_device.hpp"
#include "blackhole_stem_pool.hpp"
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
asm(".equ SONIC_BFP8_FOLDED, 1");
asm(".equ SONIC_VECTOR, 1");
asm(".equ SONIC_POOL, 1");
namespace sonic::blackhole {
// Each halo keeps one extra pixel for left padding. Both the halos
// and the double-buffered output rows must stay in BF16.
static_assert(sizeof(StemPool::sums[0]) == 113 * 64 * 2);
static_assert(StemPool::result_words * sizeof(float) == 2 * 56 * 64 * 2);
using Memory = DeviceMemory<StemPool, 16384>;
constexpr unsigned done = 0x180000 - 16384 - sizeof(Memory) - 64;
[[gnu::section(".layout"), gnu::used]] constexpr Entry layout[] = {
  {"done", done}, {"grid", done + 64}, {"arena", done + 64 + __builtin_offsetof(Memory, sram)}
};
auto& state() { return *reinterpret_cast<Memory*>(done + 64); }
extern "C" [[noreturn]] void bh_worker(unsigned role) { state().work.worker(role); }
extern "C" void block() {
  auto& [grid, stage, io, stem, arena] = state();
  io.core_index = grid.index;
  io.core_count = grid.count;
  io.arena = arena;
  constexpr unsigned weight = DeviceIO::sram_base, pixels = 56 * 56;
  for (unsigned i = 0; i < 2; ++i) {
    stem.run(io, 0, 0, 0, weight + RgbStem::pooled_filter_bytes, i * 3 * 224 * 224 * 2,
             weight, weight + 5 * 4096 + i * pixels * 32, 1, grid.index, grid.count, grid, 2 * pixels);
    grid.barrier();
  }
  *reinterpret_cast<volatile unsigned*>(done) = 1;
}
}
""")
    fw, layout = blackhole_compiler.build(
        tmp_path / "stem.S",
        source,
        kernels=(
            "blackhole_vector.inc",
            "blackhole_split.inc",
            "blackhole_bfp_reduce.inc",
            "blackhole_bfp_staged.inc",
            "blackhole_stem_fold.inc",
        ),
        defines=("SONIC_BF16_INPUT", "SONIC_BFP8_WEIGHTS", "SONIC_BFP8_ACTIVATIONS", "SONIC_BFP8_FOLDED"),
        fidelity_phases=2,
        profile=True,
    )
    image_bytes = pack_bf16(image).tobytes()
    workers, page = 17, 4096
    profile = tmp_path / "stem.json"
    with SonicDevice(os.environ["TT_METAL_SIMULATOR"], 1, profile_path=profile) as device:
        offset = 0
        for address, size in _stripes(0, len(image_bytes)):
            device.write(0, address, image_bytes[offset : offset + size])
            offset += size
        for start in range(0, len(packed), page):
            device.write_l1(0, layout["arena"], packed[start : start + page], start // page)
        device.start_cores(0, fw, layout["done"], layout["grid"], workers)
        device.wait([0], 200_000, drain=workers)
        data = b"".join(
            device.read_l1(0, layout["arena"] + i // workers * page, page, i % workers)
            for i in range(5, 5 + expected.size * 2 // page)
        )
    totals = json.loads(profile.read_text())["totals"]
    assert totals["dram_read_bytes"] == len(image_bytes)
    assert totals["dram_write_bytes"] == 0
    assert totals["mvmul"] == 2 * 112 * 14 * 64 * 2
    actual = np.frombuffer(data, "<u2").reshape(4, 2, 56, 56, 16).transpose(1, 0, 4, 2, 3)
    np.testing.assert_array_equal(actual.reshape(expected.shape), pack_bf16(expected))
