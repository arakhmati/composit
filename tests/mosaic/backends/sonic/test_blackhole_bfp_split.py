"""Exercise native BFP8_B weight unpack and the return to FP32 on one Blackhole core."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_split_bfp8_groups_and_format_restore(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_stream_filter

    # Small signed integers are exactly representable at HiFi2. Vary the
    # shared exponent by K row to catch incorrect exponent offsets.
    rng = np.random.default_rng(574)
    lhs = rng.integers(-3, 4, (24, 144)).astype(np.float32)
    wide = rng.integers(-7, 8, (96, 1, 1, 144)).astype(np.float32)
    wide *= np.exp2(np.arange(144) % 4 - 2).astype(np.float32)
    halo = rng.integers(-7, 8, (32, 1, 1, 16)).astype(np.float32)
    plain = rng.integers(-7, 8, (16, 16)).astype(np.float32)
    weights = pack_stream_filter(wide, 96, 128).tobytes() + pack_stream_filter(halo, 32, 16).tobytes() + plain.tobytes()
    expected = np.concatenate(
        (
            (lhs @ wide[:, 0, 0].T).ravel(),
            (lhs[[0, 1, 2, 3, 4, 5, 6, 8], :16] @ halo[:, 0, 0].T).ravel(),
            (lhs[:8, :16] @ plain).ravel(),
        )
    )

    source = tmp_path / "split.cpp"
    source.write_text("""
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#include "blackhole_split.hpp"
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);
constexpr unsigned pitch = 144, columns = 96, rows = 24;
constexpr unsigned wide_bytes = 6 * pitch * 17, halo_bytes = 2 * 16 * 17;

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  auto* lhs = reinterpret_cast<const float*>(0x10000);
  auto* rhs = reinterpret_cast<const unsigned char*>(0x20000);
  auto* out = reinterpret_cast<float*>(0x30000);
  if (role == 0) {
    // Four panels plus two, followed by a shorter K slice.
    bh_split_unpack_bfp8(lhs, rhs, 8, pitch, columns, 128, 3);
    bh_split_unpack_bfp8(lhs + 128, rhs + 6 * 128 * 17, 1, pitch, columns, 16, 3, 1);
    // The halo REPLAY skips the eighth row. The next call needs FP32.
    bh_split_unpack_bfp8(lhs, rhs + wide_bytes, 1, pitch | (7 << 24), 32, 16);
    bh_split_unpack(lhs, reinterpret_cast<const float*>(rhs + wide_bytes + halo_bytes), 1, pitch, 16, 16);
  } else if (role == 1) {
    bh_split_math(8, columns, 3);
    bh_split_math(1, columns, 3, 1);
    bh_split_math(1, 32);
    bh_split_math(1, 16);
  } else if (role == 2) {
    bh_split_pack(out, 0, columns, 3);
    bh_split_pack(out, 1, columns, 3, 1);
    bh_split_pack(out + rows * columns, 0, 32);
    bh_split_pack(out + rows * columns + 8 * 32, 0, 16);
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
  noc::transfer<false>(dram, 0x20000, 0x20000, wide_bytes + halo_bytes + 16 * 16 * sizeof(float));
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (!finished[i]) harts::pause();
  harts::stop();
  noc::transfer<true>(dram, 0x30000, 0x30000, (rows * columns + 8 * (32 + 16)) * sizeof(float));
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "split.S", source, kernels=("blackhole_split.inc",), fidelity_phases=2
    )
    result = ttsim.run(
        firmware,
        {0x10000: lhs.tobytes(), 0x20000: weights},
        output_address=0x30000,
        output_size=expected.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(result, dtype="<f4"), expected, strict=True)
