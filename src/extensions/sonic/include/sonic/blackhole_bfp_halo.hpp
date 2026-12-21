#pragma once

#include "blackhole_bfp_space.hpp"

namespace sonic::blackhole {

// Consecutive whole rows are assigned to each worker. Share the zero
// column between adjacent rows, and a zero row between adjacent images.
// A single linear read per panel supplies all nine overlapping taps.
struct BfpHalo {
  unsigned w, h, stride, pitch, height, panels;
  unsigned lines, shard, panel;
  bool shortcut;

  template <class Geometry>
  constexpr BfpHalo(const Geometry& s, unsigned count)
      : w(s.w), h(s.h), stride(s.sh), pitch(w + (s.kh == 3)), height(s.oh),
        panels(s.channels / 16), lines(s.kh == 1 ? s.batch * height : s.batch * (h + 1)),
        shard(((panels * lines + (s.kh == 3 ? 2 : 0) + count - 1) / count) * pitch),
        panel(lines * pitch), shortcut(s.kh == 1) {}

  static constexpr unsigned capacity = 64 * 1024;
  constexpr unsigned offset(unsigned pixel) const {
    if (shortcut) return pixel;
    const unsigned row = pixel / height;
    return pixel * stride + row * (pitch - height) * stride + row / height * pitch;
  }

  constexpr unsigned length(unsigned start, unsigned n) const {
    if (shortcut) return n;
    return offset(start + n - 1) - offset(start) + 2 * pitch + 3;
  }

  void assemble(BfpPort& port, const BfpShard& input, float* local, unsigned index) const {
    alignas(64) static constexpr float zero[64 * 8]{};
    auto* base = local;
    const unsigned begin = index * shard / pitch, end = begin + shard / pitch;
    const unsigned preserved = shortcut ? panels * lines * w * stride / 8 : 0;
    for (unsigned i = begin; i < end; ++i, local += pitch * 8) {
      if (shortcut) {
        if (i >= panels * lines) break;
        port.span<false, true>(input, local, i * w * stride, w, preserved);
      } else {
        if (i > panels * lines + 1) break;
        unsigned y = i % (h + 1);
        if (!y || i > panels * lines) {
          port.read_local(zero, local, pitch * 32);
          port.issue();
        } else {
          for (unsigned j = 0; j < 8; ++j) local[j] = 0;
          unsigned row = i / (h + 1) * h + y - 1;
          port.span<false, true>(input, local + 8, row * w, w);
        }
      }
    }
    port.drain();
    if (shortcut && begin < panels * lines) {
      // Each worker compacts a distinct part once, before all channel
      // teams reuse it. Consecutive source rows are two rows apart.
      unsigned rows = (end < panels * lines ? end : panels * lines) - begin;
      for (unsigned i = 0; i < rows * w / 2; ++i) {
#pragma GCC unroll 8
        for (unsigned lane = 0; lane < 8; ++lane) base[i * 8 + lane] = base[i * 16 + lane];
      }
    }
  }

  void fetch(BfpPort& port, const float* local, float* dst, unsigned start, unsigned span, unsigned reader) const {
    const unsigned extent = shortcut ? shard / 2 : shard;
    const unsigned plane = shortcut ? panel / 2 : panel;
    const unsigned base = offset(start);
    // Rotate requests so teams need not queue at one panel's owner.
    for (unsigned i = 0; i < panels; ++i) {
      unsigned p = (i + reader) & (panels - 1);
      unsigned src = base + p * plane;
      auto* out = dst + p * span * 8;
      unsigned owner = src / extent, at = src % extent, left = span;
      while (left) {
        const unsigned take = left < extent - at ? left : extent - at;
        port.transfer<false>(grid::tile(owner), reinterpret_cast<__UINTPTR_TYPE__>(local + at * 8),
                             reinterpret_cast<__UINTPTR_TYPE__>(out), take * 32);
        port.issue();
        left -= take;
        out += take * 8;
        at = 0;
        ++owner;
      }
    }
  }
};
}  // namespace sonic::blackhole
