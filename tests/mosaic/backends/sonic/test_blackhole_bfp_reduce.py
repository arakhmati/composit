"""Check that K slicing preserves BF16 Dst accumulation on Blackhole."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
@pytest.mark.parametrize("columns", [48, 80])
@pytest.mark.parametrize("schedule", ["generic", "paired", "pointwise"])
def test_bfp_reduce_retains_bf16_across_slices(tmp_path, columns, schedule):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_stream_filter

    rng = np.random.default_rng(127)
    lhs = rng.integers(-1, 2, (16, 192)).astype(np.float32)
    weights = rng.integers(-1, 2, (columns, 1, 1, 192)).astype(np.float32)
    # 256 plus four increments of 0.75. Each increment is below half
    # a BF16 ulp at 256. An FP32 or per-slice sum would give 259.
    lhs[0] = 0
    lhs[0, 0] = 256
    lhs[0, 128::16] = 0.75
    weights[..., 0] = weights[..., 128::16] = 1
    # 5 * 260 - 2 * 520 spans the two K=16 faces in a HiFi2 tile.
    # Completing one face at a time gives 264. Pairing faces before
    # advancing fidelity gives TTNN's 260.
    lhs[:, [1, 17]] = 0
    lhs[1] = 0
    lhs[1, [1, 17]] = 5, 2
    weights[..., [1, 17]] = 260, -520
    expected = lhs @ weights[:, 0, 0].T
    expected[1] = 260 if schedule == "paired" else 264
    expected[0] = 256

    source = tmp_path / "reduce.cpp"
    source.write_text("""
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#include "blackhole_bfp_reduce.hpp"
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
#ifdef SONIC_BFP8_FOLDED
asm(".equ SONIC_BFP8_FOLDED, 1");
#ifdef POINTWISE
#define bh_bfp_reduce_math bh_bfp_reduce_math_k16
#endif
#endif
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);
constexpr unsigned pitch = 192, columns = COLUMNS, rows = 16;

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  auto* lhs = reinterpret_cast<const float*>(0x10000);
  auto* rhs = reinterpret_cast<const unsigned char*>(0x20000);
  auto* out = reinterpret_cast<float*>(0x30000);
  if (role == 0) {
    bh_split_unpack_bfp8(lhs, rhs, 8, pitch, columns, 128, 2);
    bh_split_unpack_bfp8(lhs + 128, rhs + (columns / 16) * 128 * 17, 4, pitch, columns, 64, 2, 1);
  } else if (role == 1) {
    bh_bfp_reduce_math(pitch / 16, columns, 2, 8);
  } else if (role == 2) {
    bh_bfp_reduce_pack(out, columns, 2);
  }
  harts::fence();
  finished[role] = 1;
  for (;;) harts::pause();
}

struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  constexpr unsigned dram = 17 | (12 << 6);
  noc::transfer<false>(dram, 0x10000, 0x10000, rows * pitch * sizeof(float));
  noc::transfer<false>(dram, 0x20000, 0x20000, (columns / 16) * pitch * 17);
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (!finished[i]) harts::pause();
  harts::stop();
  noc::transfer<true>(dram, 0x30000, 0x30000, rows * columns * sizeof(float));
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "reduce.S",
        source,
        kernels=("blackhole_split.inc", "blackhole_bfp_reduce.inc"),
        defines=(f"COLUMNS={columns}",)
        + (("SONIC_BFP8_FOLDED",) if schedule != "generic" else ())
        + (("POINTWISE",) if schedule == "pointwise" else ()),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {0x10000: lhs.tobytes(), 0x20000: pack_stream_filter(weights, columns, 128).tobytes()},
        output_address=0x30000,
        output_size=expected.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), expected.ravel(), strict=True)
