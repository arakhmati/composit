"""Switch native activation layouts without resetting the three TRISCs."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
@pytest.mark.parametrize("side, first", [(7, 45), (28, 0)])
def test_native_bfp_dot_and_bf16_taps(tmp_path, side, first):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_stream_filter

    # Each tap starts one vector later. A 32-channel tap occupies a whole
    # RHS slice, split across both 64-column halves of the accumulator.
    rng = np.random.default_rng(291)
    pixels = rng.integers(-1, 2, (2, 40, 16)).astype(np.float32)
    weights = rng.integers(-1, 2, (128, 3, 3, 32)).astype(np.float32)
    matrix = weights.reshape(128, -1).T

    def taps(step):
        return np.concatenate([pixels[:, i : i + 16 * step : step].transpose(1, 0, 2) for i in range(9)], axis=1)

    # Encode -1, 0 and +1 exactly with a shared exponent of 127.
    packed = np.zeros((18, 2, 144), dtype=np.uint8)
    packed[:, :, :8] = 127
    data = taps(2).transpose(1, 0, 2).reshape(18, 2, 128)
    packed[:, :, 16:] = np.where(data < 0, 0xC0, data * 64)
    dense = pixels[0, :32].reshape(2, 16, 16).transpose(1, 0, 2).reshape(16, 32).copy()
    # Exercise both command orders. The narrow window crosses an image
    # seam and the wide window stays within a row.
    window = rng.integers(-1, 2, (8, 160, 16)).astype(np.float32)
    grouped = rng.integers(-1, 2, (2, 32, 3, 3, 64)).astype(np.float32)

    def gather(step, panels):
        indices = np.arange(first, first + 16)
        pitch = side * step + 1
        offsets = (indices // side * step + indices // (side * side)) * pitch + indices % side * step
        taps = [offsets - offsets[0] + dy * pitch + dx for dy in range(3) for dx in range(3)]
        return panels[:, taps].transpose(2, 1, 0, 3).reshape(16, -1)

    expected = np.stack(
        [
            taps(2).reshape(16, -1) @ matrix,
            dense @ matrix[:32],
            taps(1).reshape(16, -1) @ matrix,
            taps(2).reshape(16, -1) @ matrix,
            taps(2)[:, :2].reshape(16, 32) @ matrix[:32],
            gather(1, window[:2]) @ matrix,
            gather(2, window[:2]) @ matrix,
            dense @ matrix[:32],
        ]
    )
    # In the final block, consume all nine taps for channels 0..63
    # before advancing any of the taps to channels 64..127.
    deep = sum(gather(2, panels) @ w.reshape(32, -1).T for panels, w in zip(np.split(window, 2), grouped))
    expected = np.concatenate([expected.ravel(), deep.ravel()])
    source = tmp_path / "dot.cpp"
    source.write_text("""
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#include "blackhole_bfp_dot.hpp"
#include "blackhole_bfp_reduce.hpp"
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  const auto* rhs = reinterpret_cast<const void*>(0x20000);
  auto* out = reinterpret_cast<float*>(0x30000);
  for (unsigned job = 0; job < 9; ++job) {
    if (role == 0) {
      auto* bf = reinterpret_cast<const unsigned short*>(0x12000);
      if (job == 0) bh_bfp_dot_unpack(reinterpret_cast<void*>(0x10000), rhs, 18, 128, 2, 2);
      else if (job == 1) bh_bf16_dot_unpack(bf, rhs, 2, 128, 2, 2);
      else if (job == 7) bh_split_unpack_bfp8(reinterpret_cast<float*>(0x14000), rhs, 2, 32, 128, 32, 2);
      else if (job >= 5) {
        const unsigned step = job == 5 ? 1 : 2, w = OUTPUT_SIDE * step;
        const auto* window = reinterpret_cast<const unsigned short*>(0x16000);
        const void* taps[9];
        for (unsigned i = 0; i < 9; ++i) taps[i] = window + (i / 3 * (w + 1) + i % 3) * 16;
        if (job == 8)
          bh_bf16_grouped_unpack(taps, reinterpret_cast<void*>(0x50000), 8, 32, 2, 160, w | (step << 16), FIRST_PIXEL);
        else bh_bf16_window_unpack(taps, rhs, 2, 128, 2, 160, w | (step << 16), FIRST_PIXEL);
      } else {
        const void* taps[9];
        for (unsigned i = 0; i < 9; ++i) taps[i] = bf + i * 16;
        if (job == 4) bh_bf16_sample_unpack(taps, rhs, 2, 128, 2, 2, 40, 2);
        else bh_bf16_spatial_unpack(taps, rhs, 2, 128, 2, 2, 40, job - 1);
      }
    } else if (role == 1) {
      if (job == 8) bh_bfp_reduce_math(72, 32, 2, 4);
      else bh_bfp_reduce_math(job == 1 || job == 4 || job == 7 ? 2 : 18, 128, 2, 2);
    } else if (role == 2) bh_bfp_reduce_pack(out + job * 16 * 128, job == 8 ? 32 : 128, 2);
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
  noc::transfer<false>(dram, 0x10000, 0x10000, 18 * 2 * 144);
  noc::transfer<false>(dram, 0x12000, 0x12000, 2 * 40 * 16 * 2);
  noc::transfer<false>(dram, 0x14000, 0x14000, 16 * 32 * 4);
  for (unsigned i = 0; i < 8; ++i) {
    unsigned addr = 0x16000 + i * 160 * 16 * 2;
    noc::transfer<false>(dram, addr, addr, 160 * 16 * 2);
  }
  for (unsigned i = 0; i < 9; ++i) {
    unsigned addr = 0x20000 + i * 2 * 8 * 272;
    noc::transfer<false>(dram, addr, addr, 2 * 8 * 272);
    noc::transfer<false>(dram, addr + 0x30000, addr + 0x30000, 2 * 8 * 272);
  }
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (finished[i] < 9) harts::pause();
  harts::stop();
  for (unsigned i = 0; i < 8; ++i) {
    unsigned addr = 0x30000 + i * 16 * 128 * 4;
    noc::transfer<true>(dram, addr, addr, 16 * 128 * 4);
  }
  noc::transfer<true>(dram, 0x40000, 0x40000, 16 * 32 * 4);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "dot.S",
        source,
        kernels=("blackhole_split.inc", "blackhole_bfp_dot.inc", "blackhole_bfp_reduce.inc"),
        defines=(f"OUTPUT_SIDE={side}", f"FIRST_PIXEL={first}"),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {
            0x10000: packed.tobytes(),
            0x12000: pack_bf16(pixels).tobytes(),
            0x14000: dense.tobytes(),
            0x16000: pack_bf16(window).tobytes(),
            0x20000: pack_stream_filter(weights, 128, 32).tobytes(),
            0x50000: b"".join(pack_stream_filter(w, 32, 64).tobytes() for w in grouped),
        },
        output_address=0x30000,
        output_size=expected.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), expected, strict=True)
