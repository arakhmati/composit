"""Check BF16 packer accumulation across physical K slices on Blackhole."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
@pytest.mark.parametrize("depth", [32, 96])
@pytest.mark.parametrize("schedule", ["generic", "paired", "pointwise"])
def test_partial_accumulates_at_logical_k_boundaries(tmp_path, depth, schedule):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_stream_filter

    rng = np.random.default_rng(233)
    x = rng.integers(-1, 2, (16, 128)).astype(np.float32)
    weights = rng.integers(-1, 2, (80, 1, 1, 128)).astype(np.float32)
    # Four increments of 0.75 would each round away if applied directly
    # to 256 in Dst. Accumulating two independent K=64 blocks in L1
    # gives 256 + 3, rounded to nearest-even BF16 by the packer.
    x[0] = 0
    x[0, 0], x[0, 64::16] = 256, 0.75
    weights[..., 0] = weights[..., 64::16] = 1
    # 5 * 260 - 2 * 520 spans the two K=16 faces in a HiFi2 tile.
    # Completing one face at a time gives 264. Pairing faces before
    # advancing fidelity gives TTNN's 260.
    x[:, [1, 17]] = 0
    x[1] = 0
    x[1, [1, 17]] = 5, 2
    weights[..., [1, 17]] = 260, -520
    expected = x @ weights[:, 0, 0].T
    expected[1] = 260 if schedule == "paired" else 264
    assert np.all(expected[0] == 259)
    result = pack_bf16(expected.reshape(16, 5, 16).transpose(1, 0, 2))

    source = tmp_path / "partial.cpp"
    source.write_text("""
#include "blackhole_bfp_partial.hpp"
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
#ifdef SONIC_BFP8_FOLDED
asm(".equ SONIC_BFP8_FOLDED, 1");
#ifdef POINTWISE
#define bh_partial_math bh_partial_math_k16
#endif
#endif
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  if (role == 0) {
    auto* lhs = reinterpret_cast<const float*>(0x10000);
    auto* rhs = reinterpret_cast<const unsigned char*>(0x20000);
    for (unsigned k = 0; k < 128; k += DEPTH) {
      unsigned span = DEPTH < 128 - k ? DEPTH : 128 - k;
      bh_split_unpack_bfp8(lhs + k, rhs + k * 5 * 17, span / 16, 128, 80, span, 2, k / DEPTH);
    }
  } else if (role == 1) {
    bh_partial_math(8, 80, 2, DEPTH / 16, 4, reinterpret_cast<float*>(0x30000));
  }
  harts::fence();
  finished[role] = 1;
  for (;;) harts::pause();
}

struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  constexpr unsigned dram = 17 | (12 << 6);
  noc::transfer<false>(dram, 0x10000, 0x10000, 16 * 128 * 4);
  noc::transfer<false>(dram, 0x20000, 0x20000, 5 * 128 * 17);
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (!finished[i]) harts::pause();
  harts::stop();
  noc::transfer<true>(dram, 0x30000, 0x30000, 16 * 80 * 2);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "partial.S",
        source,
        kernels=("blackhole_split.inc", "blackhole_bfp_reduce.inc", "blackhole_bfp_partial.inc"),
        defines=(f"DEPTH={depth}",)
        + (("SONIC_BFP8_FOLDED",) if schedule != "generic" else ())
        + (("POINTWISE",) if schedule == "pointwise" else ()),
        fidelity_phases=2,
    )
    output = ttsim.run(
        firmware,
        {0x10000: x.tobytes(), 0x20000: pack_stream_filter(weights, 80, depth).tobytes()},
        output_address=0x30000,
        output_size=result.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    assert output == result.tobytes()
