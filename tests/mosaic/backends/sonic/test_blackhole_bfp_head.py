"""Exercise the packed 7x7 reduction and classifier on a Blackhole core."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_bfp8_average_and_classifier(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16, unpack_bf16

    # Two groups of eight images, two input panels, 16 + 8 classes.
    # The 49 pixels of each image straddle chunk and 16-row boundaries.
    rng = np.random.default_rng(297)
    x = rng.integers(0, 5, (16, 49, 32))
    x[:, :, 0] = (np.arange(16) % 5)[:, None]
    x[:, :, 16] = (np.arange(16) // 4)[:, None]
    # An identical signal in every image must keep the same BF16
    # reduction boundaries even when image starts are unaligned.
    x[:, :, 2] = np.arange(49) % 3
    x[:, :, 15] = 4
    x[:, :, 1] = 0
    x[::2, -1, 1] = 4
    x[1::2, 0, 1] = 2
    chunks = np.zeros((196, 144), dtype=np.uint8)
    chunks[:, :8] = 129
    chunks[:, 16:] = x.reshape(-1, 2, 16).transpose(1, 0, 2).reshape(196, 128) * 16

    weights = np.zeros((32, 32), dtype=np.float32)
    weights[np.arange(24), np.arange(24)] = 1
    weights[24:, :8] = -np.eye(8)
    packed = pack_bf16(weights.reshape(32, 2, 16).transpose(1, 0, 2))
    bias = (np.arange(24, dtype=np.float32) % 4 - 2) / 2
    source = tmp_path / "head.cpp"
    source.write_text("""
#include "blackhole_bfp_head.hpp"
#include "blackhole_sram_port.hpp"
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
struct Port : SramPort<SramSpace> {
  DeviceIO& io;
  void gather(unsigned address, float* dest, unsigned first, unsigned chunks) {
    io.read(address + first * 144, dest, chunks * 144);
  }
};
extern "C" void block() {
  auto& io = *reinterpret_cast<DeviceIO*>(0x10000);
  auto& grid = *reinterpret_cast<grid::Grid*>(0x14000);
  grid.index = 0;
  grid.count = 1;
  auto* scratch = reinterpret_cast<float*>(0x20000);
  io.core_index = 0;
  io.core_count = 1;
  io.arena = reinterpret_cast<float*>(0x50000);
  SramSpace space(io);
  Port port{{space, 0}, io};
  bfp_head(port, io, grid, scratch, 0, 0xc000, 0x8000, 0xa000, 0xc240, 49, 16, 32, 24, 1);
  io.read(0x8000, io.arena + 2048, 2048);
  io.read(0xa000, io.arena + 3072, 48);
  constexpr unsigned base = DeviceIO::sram_base;
  bfp_head(port, io, grid, scratch, 0, base, base + 8192, base + 12288, 0xc540, 49, 16, 32, 24, 1);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "head.S",
        source,
        kernels=("blackhole_bfp_act.inc", "blackhole_bfp_fc.inc", "blackhole_bfp_head.inc"),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {0x10000: chunks.tobytes(), 0x18000: packed.tobytes(), 0x1A000: pack_bf16(bias).tobytes()},
        output_address=0x1C000,
        output_size=4 * 144 + 2 * 16 * 24 * 2,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    mean = np.frombuffer(result[:576], np.uint8).reshape(2, 2, 144)
    scale = mean[:, :, :8].astype(int) - 133
    pooled = np.ldexp(mean[:, :, 16:].reshape(2, 2, 8, 16).astype(np.float32), scale[..., None])
    pooled = pooled.transpose(0, 2, 1, 3).reshape(16, 32)
    np.testing.assert_array_equal(pooled[:, 2], np.full(16, 31 / 32))
    # LoFi uses the upper 7 significand bits of the BF16 reciprocal.
    np.testing.assert_allclose(pooled, x.mean(axis=1), atol=0.02, rtol=0.015)
    scores, resident = unpack_bf16(np.frombuffer(result[576:], "<u2")).reshape(2, 16, 24)
    np.testing.assert_array_equal(scores, resident)
    np.testing.assert_allclose(scores, pooled @ weights[:, :24] + bias, atol=0.032)
