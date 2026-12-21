"""Native BFP8_B add, ReLU and repack on one Blackhole core."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_bfp8_residual_aliases_and_format_restore(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim

    # Cross the 128-chunk Dst capacity. Include independent row scales
    # as well as exact sums, cancellations and a fully negative row.
    chunks = 131
    rng = np.random.default_rng(325)
    inputs = np.zeros((2, chunks, 144), dtype=np.uint8)
    inputs[:, :, :8] = rng.integers(122, 132, (2, chunks, 8))
    inputs[:, :, 16:] = rng.integers(0, 256, (2, chunks, 128))
    inputs[:, :, 16:][inputs[:, :, 16:] == 128] = 0
    inputs[:, 0, :8] = 133
    inputs[0, 0, 16:] = np.tile([64, 193, 64, 255], 32)
    inputs[1, 0, 16:] = np.tile([64, 65, 65, 1], 32)
    inputs[:, 0, 16:32] = 193
    # In one row 130 + 126 sets the shared scale, while 128 + 1
    # first rounds to 130 at six mantissa bits, then 132 at scale 4.
    inputs[:, 1, 0] = (134, 133)
    inputs[0, 1, 16:32] = [65] + [64] * 15
    inputs[1, 1, 16:32] = [126] + [1] * 15

    def decode(packed):
        magnitude = packed[:, 16:].reshape(-1, 8, 16)
        scale = packed[:, :8].astype(int) - 133
        return np.ldexp(np.where(magnitude >= 128, -1.0, 1.0) * (magnitude & 127), scale[..., None])

    expected = np.maximum(decode(inputs[0]) + decode(inputs[1]), 0)
    identity = np.eye(16, dtype=np.float32)
    x = rng.integers(-16, 17, (8, 16)).astype(np.float32)
    source = tmp_path / "residual.cpp"
    source.write_text("""
#include "blackhole_bfp_residual.hpp"
#include "blackhole_io.hpp"
#include "blackhole_tile.hpp"
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  auto& io = *reinterpret_cast<DeviceIO*>(0x10000);
  constexpr unsigned chunks = 131, words = chunks * 36;
  auto* lhs = reinterpret_cast<float*>(0x20000);
  auto* rhs = lhs + words;
  auto* out = reinterpret_cast<float*>(0x40000);
  auto* tile = reinterpret_cast<float*>(0x50000);
  io.read(0, lhs, 8 * words);
  io.read(8 * words, tile, 1536);
  bh_residual_bfp8(lhs, rhs, out, chunks);
  bh_residual_bfp8(lhs, rhs, lhs, chunks);
  io.write(4 * words, lhs, 4 * words);
  io.read(0, lhs, 4 * words);
  bh_residual_bfp8(lhs, rhs, rhs, 1);
  bh_residual_bfp8(lhs + 36, rhs + 36, rhs + 36, chunks - 1);
  bh_residual_bfp8(lhs, rhs, out, 0);
  bh_tile(tile, tile + 128, tile + 384, 1);
  io.write(0, out, 4 * words);
  io.write(8 * words, rhs, 4 * words);
  io.write(12 * words, tile + 384, 512);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "residual.S", source, kernels=("blackhole_tile.inc", "blackhole_bfp_residual.inc")
    )
    result = ttsim.run(
        firmware,
        {0x10000: inputs.tobytes() + x.tobytes() + identity.tobytes()},
        output_address=0x10000,
        output_size=3 * chunks * 144 + x.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    packed = np.frombuffer(result[: -x.nbytes], dtype=np.uint8).reshape(3, chunks, 144)
    np.testing.assert_array_equal(packed[0], packed[1])
    np.testing.assert_array_equal(packed[0], packed[2])
    assert not packed[0, :, 8:16].any()
    actual = decode(packed[0])
    assert (actual >= 0).all()
    # PACR rounds the 129 sum up to 130 at half of a BFP8_B step.
    np.testing.assert_array_equal(actual[0, 0], np.zeros(16))
    np.testing.assert_array_equal(actual[0, 1:], np.tile([128, 0, 130, 0], (7, 4)))
    np.testing.assert_array_equal(actual[1, 0], [256] + [132] * 15)
    assert np.linalg.norm(actual - expected) < 0.01 * np.linalg.norm(expected)
    np.testing.assert_array_equal(np.frombuffer(result[-x.nbytes :], "<f4"), x.ravel())
