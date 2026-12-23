"""Exercise BFP8_B activations and BF16 classifier weights in one Blackhole launch."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_bfp8_in_place_expansion_and_bf16_classifier(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16

    # Each 16-value row has a maximum magnitude of 8 before scaling.
    # The shared exponent gives a step of 1/8. Include values on
    # opposite sides of the rounding threshold and vary the exponent.
    rng = np.random.default_rng(43)
    x = rng.integers(-4, 5, (8, 272)).astype(np.float32)
    x[:, 0::16], x[:, 1::16], x[:, 2::16] = 8, -7 / 128, 9 / 128
    scale = np.repeat(np.exp2(np.arange(136) % 3 - 1), 16).reshape(x.shape).astype(np.float32)
    rounded = np.rint(x * 8) / 8 * scale
    # Two output panels, a partial N tile, and two K slices.
    weights = rng.integers(-3, 4, (272, 24)).astype(np.float32)
    packed = pack_bf16(np.pad(weights, ((0, 0), (0, 8))).reshape(272, 2, 16).transpose(1, 0, 2))
    # The last panel has 488 logits. A large preceding panel makes stale
    # padding change the shared exponent in the final eight live columns.
    logits = rng.integers(-4, 5, (2, 1000)).astype(np.float32)
    bias = rng.integers(-16, 17, 1000).astype(np.float32) / 128
    logits[:, ::16], bias[::16] = 8, 0
    logits[:, 496:512], bias[496:512] = 128, 0
    sums = logits + bias
    scores = np.copysign(np.floor(np.abs(sums) * 8 + 0.5) / 8, sums)
    expected = np.concatenate(
        (
            rounded.ravel(),
            np.tile(rounded.ravel(), 4),
            rounded.ravel(),
            (rounded @ weights).ravel(),
            rounded.ravel()[:128],
            scores.ravel(),
            np.array([42], dtype=np.float32),
        )
    )

    source = tmp_path / "activation.cpp"
    source.write_text("""
#include "blackhole_bfp_output.hpp"
#include "blackhole_bfp_pack.hpp"
#include "blackhole_io.hpp"
#include "blackhole_product.hpp"
asm(".equ SONIC_VECTOR, 1");
asm(".equ SONIC_ROW_INPUT, 1");
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
asm(".equ SONIC_BFP8_FOLDED, 1");
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};

extern "C" void block() {
  auto& io = *reinterpret_cast<DeviceIO*>(0x10000);
  auto& product = *reinterpret_cast<ProductBlock<128, 32, true, true>*>(0x50000);
  io.core_index = 0;
  io.core_count = 1;
  io.arena = reinterpret_cast<float*>(0x20000);
  constexpr unsigned base = DeviceIO::sram_base, words = 8 * 272, chunks = words / 128;
  auto* x = io.arena;
  auto* out = io.arena + 0x10000 / 4;
  io.read(0, x, words * 4);
  io.read(0x4000, io.arena + 0x4000 / 4, 272 * 32 * 2);
  io.read(0x9000, io.arena + 0x9000 / 4, 16 * 16 * 4);
  bh_compress_bfp8(x, x, chunks);
  bh_expand_bfp8(x, out, chunks);
  // Expand a single chunk, then cross two 32-chunk Dst boundaries.
  // REPLAY into the halo scratch must retain the packed source.
  for (unsigned i = 1; i < 4; ++i)
    DeviceIO::move(x + i * chunks * 36, x, chunks * 144);
  bh_halo_expand(x, out + words, 1);
  bh_halo_expand(x + 36, out + words + 64, 4 * chunks - 1);
  bh_expand_bf16(out + words, out + words, 4 * chunks);
  bh_bfp8_to_bf16(x, x, chunks);
  bh_expand_bf16(x, x, chunks);
  DeviceIO::move(out + 5 * words, x, words * 4);
  constexpr unsigned scores = base + 0x10000 + 6 * words * 4;
  product.run_bf16(io, base, base + 0x4000, scores, 8, 272, 24);
  // A following FP32 identity product checks restoration of both unpackers.
  product.run(io, base, base + 0x9000, scores + 8 * 24 * 4, 8, 16, 16);
  io.read(0xa000, io.arena + 0xa000 / 4, 2000 * 4);
  io.read(0xc000, io.arena + 0xc000 / 4, 1000 * 2);
  constexpr unsigned prefix = 6 * words + 8 * (24 + 16);
  out[prefix + 2000] = 42;
  for (unsigned i = 0; i < 3; ++i)
    classifier_output(io, product.lhs, base + 0xa000, base + 0xc000, base + 0x10000 + prefix * 4, 2, 1000, i, 3);
  io.write(0, out, (prefix + 2001) * 4);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "activation.S",
        source,
        kernels=("blackhole_tile.inc", "blackhole_vector.inc", "blackhole_bfp_pack.inc", "blackhole_bfp_act.inc"),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {
            0x10000: (x * scale).tobytes(),
            0x14000: packed.tobytes(),
            0x19000: np.eye(16, dtype=np.float32).tobytes(),
            0x1A000: logits.tobytes(),
            0x1C000: pack_bf16(bias).tobytes(),
        },
        output_address=0x10000,
        output_size=expected.nbytes,
        done_address=plan["done"],
        max_cycles=200_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), expected, strict=True)
