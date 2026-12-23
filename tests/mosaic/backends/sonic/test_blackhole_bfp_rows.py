"""Exercise complete BF16 rows across all possible seven-strip image seams."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_spatial_strips(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_stream_filter

    rng = np.random.default_rng(812)
    # Eight complete output rows at width 7 can cross an image after
    # any of rows 1..7. At width 14 a cut can only follow row 2 or 4.
    jobs = [(7, 7 * i) for i in range(7)] + [(14, 28 * i) for i in range(7)] + [(28, 56), (56, 0)]
    window = rng.integers(-1, 2, (4, 192, 16)).astype(np.float32)
    weights = rng.integers(-1, 2, (64, 3, 3, 64)).astype(np.float32)
    expected = []
    for side, start in jobs:
        rows, cols = np.divmod(np.arange(start, start + 56), side)
        offsets = (rows + rows // side) * (side + 1) + cols
        taps = [offsets - offsets[0] + dy * (side + 1) + dx for dy in range(3) for dx in range(3)]
        pixels = window[:, taps].transpose(2, 1, 0, 3).reshape(56, -1)
        expected.append(pixels @ weights.reshape(64, -1).T)
    source = tmp_path / "strip.cpp"
    source.write_text("""
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#include "blackhole_bfp_dot.hpp"
#include "blackhole_bfp_reduce.hpp"
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);
constexpr unsigned jobs[][2] = {CASES};
constexpr unsigned count = sizeof(jobs) / sizeof(jobs[0]);

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  const auto* rhs = reinterpret_cast<const void*>(0x20000);
  auto* out = reinterpret_cast<float*>(0x30000);
  for (unsigned job = 0; job < count; ++job) {
    if (role == 0) {
      const unsigned w = jobs[job][0];
      const auto* window = reinterpret_cast<const unsigned short*>(0x10000);
      const void* taps[9];
      for (unsigned i = 0; i < 9; ++i) taps[i] = window + (i / 3 * (w + 1) + i % 3) * 16;
      if (w == 56) bh_bf16_row56_unpack(window, rhs, 192);
      else bh_bf16_window_unpack(taps, rhs, 4, 64, 7, 192, w | (1 << 16), jobs[job][1]);
    } else if (role == 1) bh_bfp_reduce_math(36, 64, 7, 4);
    else if (role == 2) bh_bfp_reduce_pack(out + job * 56 * 64, 64, 7);
    harts::fence();
    finished[role] = job + 1;
    for (unsigned i = 0; i < 3; ++i)
      while (finished[i] <= job) harts::pause();
    harts::fence();
  }
  for (;;) harts::pause();
}

struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  constexpr unsigned dram = 17 | (12 << 6);
  for (unsigned i = 0; i < 4; ++i) {
    unsigned addr = 0x10000 + i * 192 * 32;
    noc::transfer<false>(dram, addr, addr, 192 * 32);
  }
  for (unsigned i = 0; i < 9; ++i) {
    unsigned addr = 0x20000 + i * 4 * 4 * 272;
    noc::transfer<false>(dram, addr, addr, 4 * 4 * 272);
  }
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (finished[i] < count) harts::pause();
  harts::stop();
  for (unsigned i = 0; i < count; ++i) {
    unsigned addr = 0x30000 + i * 56 * 64 * 4;
    noc::transfer<true>(dram, addr, addr, 56 * 64 * 4);
  }
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""".replace("CASES", ",".join(f"{{{w},{i}}}" for w, i in jobs)))
    firmware, plan = blackhole_compiler.build(
        tmp_path / "strip.S",
        source,
        kernels=("blackhole_split.inc", "blackhole_bfp_dot.inc", "blackhole_bfp_reduce.inc"),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {
            0x10000: pack_bf16(window).tobytes(),
            0x20000: pack_stream_filter(weights, 64, 64).tobytes(),
        },
        output_address=0x30000,
        output_size=np.array(expected).nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), np.array(expected).ravel(), strict=True)
