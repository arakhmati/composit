// Change all three strides and the accumulating pack mode in a single launch.
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#include "blackhole_split.hpp"

asm(".equ SONIC_SPLIT, 1");
using namespace sonic::blackhole;

constexpr unsigned dram = 17 | (12 << 6);
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);

static void wait(unsigned role) {
  while (!finished[role]) harts::pause();
  harts::fence();
}

extern "C" [[noreturn]] void bh_worker(unsigned role) {
  if (role == 3) {
    // One full 64-row SrcB bank. Split at a row boundary below the NoC limit.
    constexpr unsigned half = 32 * 96 * sizeof(float);
    for (unsigned offset = 0; offset < 2 * half; offset += half)
      noc::transfer<false>(dram, 0x10000 + offset, 0x10000 + offset, half);
    constexpr unsigned chunk = 32 * 80 * sizeof(float);
    for (unsigned offset = 0; offset < 4 * chunk; offset += chunk)
      noc::transfer<false>(dram, 0x20000 + offset, 0x20000 + offset, chunk);
  } else {
    auto* lhs = reinterpret_cast<const float*>(0x10000);
    auto* rhs = reinterpret_cast<const float*>(0x20000);
    auto* out = reinterpret_cast<float*>(0x30000);
    auto panel = [&](unsigned k, unsigned tiles, unsigned pitch, unsigned columns, unsigned depth,
                     unsigned strips, unsigned offset) {
      const unsigned slice = k == 0 ? 0 : 1;
      if (role == 0) bh_split_unpack(lhs + k, rhs + k * 16, tiles, pitch, columns, depth, strips, slice);
      if (role == 1) bh_split_math(tiles, columns, strips, slice);
      if (role == 2) bh_split_pack(out + offset, k != 0, columns, strips, slice);
    };
    if (role == 0) wait(3);
    // A full group and a three-panel tail. Accumulate in both Dst halves.
    panel(0, 3, 96, 112, 80, 8, 0);
    panel(48, 1, 96, 112, 80, 8, 0);
    // Reuse the interleaved MOP across both groups, then change all strides.
    panel(0, 2, 96, 128, 80, 4, 64 * 112);
    // A single unpack MOP feeds two math slices in opposite Dst halves.
    if (role == 0) {
      bh_split_unpack(lhs, rhs, 2, 32, 32, 32, 1);
    } else {
      panel(0, 1, 32, 32, 32, 1, 64 * 112 + 32 * 128);
      panel(16, 1, 32, 32, 32, 1, 64 * 112 + 32 * 128);
    }
  }
  harts::fence();
  finished[role] = 1;
  for (;;) harts::pause();
}

struct Entry {
  char name[24];
  unsigned value;
};
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};

extern "C" void block() {
  for (unsigned i = 0; i < 4; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i) wait(i);
  harts::stop();
  constexpr unsigned chunk = (64 * 112 + 32 * 128 + 8 * 32) * sizeof(float) / 3;
  for (unsigned offset = 0; offset < 3 * chunk; offset += chunk)
    noc::transfer<true>(dram, 0x30000 + offset, 0x30000 + offset, chunk);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
