#pragma once

#include "blackhole_bfp_space.hpp"

namespace sonic::blackhole {

// A halo shard contains either contiguous BF16 rows for the 3x3 taps
// or sampled BFP8_B chunks for a stride-two pointwise projection.
// In both layouts a team reads one linear interval per channel panel.
struct BfpHalo {
  unsigned w, h, stride, pitch, height, panels;
  unsigned lines, shard, panel;
  unsigned reciprocal;

  template <class Geometry>
  constexpr BfpHalo(const Geometry& s, unsigned count)
      : w(s.w), h(s.h), stride(s.sh), pitch(w + 1), height(s.oh),
        panels(s.channels / 16), lines(s.batch * (h + 1)),
        shard(s.kh == 1 ? (panels * s.rows() / 8 + count - 1) / count :
                          ((panels * lines + 2 + count - 1) / count) * pitch),
        panel(s.kh == 1 ? s.rows() / 8 : lines * pitch),
        reciprocal(shard > 1 ? ~0u / shard + 1 : 0) {}

  // ceil(2^32 / shard) has error below 1/shard for every address.
  constexpr bool reciprocal_fits() const {
    return shard > 1 && static_cast<unsigned long long>(panels) * panel * shard <= (1ull << 32);
  }

  static constexpr unsigned capacity = 64 * 1024;
  static constexpr unsigned chunk_words = 36;
  constexpr unsigned offset(unsigned pixel) const {
    const unsigned row = pixel / height;
    return pixel * stride + row * (pitch - height) * stride + row / height * pitch;
  }

  constexpr unsigned length(unsigned start, unsigned n) const {
    return offset(start + n - 1) - offset(start) + 2 * pitch + 3;
  }

  // The flattened output rows span all images and panels. Skipping
  // alternate input rows does not require padding at either boundary.
  constexpr unsigned sample_pixel(unsigned pixel) const { return pixel * 2 + pixel / height * w; }
  constexpr unsigned end(unsigned index) const {
    const unsigned stop = (index + 1) * shard;
    return stop < panels * panel ? stop : panels * panel;
  }
  constexpr unsigned source_begin(unsigned index) const { return sample_pixel(index * shard * 8) / 8; }
  constexpr unsigned source_end(unsigned index) const { return sample_pixel(end(index) * 8 - 1) / 8 + 1; }

  consteval bool sample_fits(unsigned bank_words) const {
    if (shard * chunk_words * sizeof(float) > capacity) return false;
    for (unsigned i = 0; i * shard < panels * panel; ++i)
      if ((source_end(i) - source_begin(i)) * chunk_words > bank_words ||
          source_end(i) > 4 * panels * panel) return false;
    return true;
  }

  // Borrow one input bank until all five harts finish sampling. Leave
  // the original packed activation live for the main residual branch.
  void read_samples(BfpPort& port, const BfpShard& input, float* bank, unsigned index) const {
    if (index * shard >= panels * panel) return;
    const unsigned start = source_begin(index);
    port.span<false>(input, bank, start, source_end(index) - start);
    port.drain();
  }

  // Each hart copies disjoint 8x16 chunks. Each selected pixel keeps
  // its exponent and 16 mantissas unchanged, including across row seams.
  void compact(const float* bank, float* local, unsigned index, unsigned lane) const {
    const unsigned first = index * shard, last = end(index), base = source_begin(index) * 8;
    for (unsigned i = first + lane; i < last; i += 5) {
      const unsigned row = i * 8 / height;
      unsigned x = i * 8 - row * height;
      unsigned pixel = i * 16 + row * w - base;
      auto* dst = local + (i - first) * chunk_words;
      for (unsigned j = 0; j < 8; ++j) {
        const auto* src = bank + pixel / 8 * chunk_words;
        const unsigned pos = pixel % 8;
        reinterpret_cast<unsigned char*>(dst)[j] = reinterpret_cast<const unsigned char*>(src)[pos];
#pragma GCC unroll 4
        for (unsigned c = 0; c < 4; ++c)
          dst[4 + j * 4 + c] = src[4 + pos * 4 + c];
        pixel += 2;
        if (++x == height) {
          x = 0;
          pixel += w;
        }
      }
    }
  }

  // Share a zero column between adjacent 3x3 rows and a zero row
  // between adjacent images.
  void assemble(BfpPort& port, const BfpShard& input, const float* expanded, float* local, unsigned index, unsigned lane) const {
    alignas(64) static constexpr float zero[64 * 8]{};
    const unsigned begin = index * shard / pitch, finish = begin + shard / pitch;
    const unsigned first = begin + lane;
    unsigned y = first % (h + 1), row = first / (h + 1) * h;
    for (unsigned i = first; i < finish; i += 2) {
      auto* dst = local + (i - begin) * pitch * 8;
      if (i > panels * lines + 1) break;
      if (!y || i > panels * lines) {
        port.read_local(zero, dst, pitch * 32);
        port.issue();
      } else {
        for (unsigned j = 0; j < 8; ++j) dst[j] = 0;
        port.span<false, true>(input, dst + 8, (row + y - 1) * w, w, expanded);
      }
      y += 2;
      if (y > h) {
        y -= h + 1;
        row += h;
      }
    }
    port.drain();
  }

  template <unsigned Words>
  void fetch(BfpPort& port, const float* local, float* dst, unsigned base, unsigned span, unsigned reader,
             unsigned lane = 0, unsigned step = 1) const {
    auto* cmd = port.cmd;
    cmd[5] = port.tile;
    cmd[7] = 0x2090;
    // Rotate requests so teams need not queue at one panel's owner.
    for (unsigned i = lane; i < panels; i += step) {
      unsigned p = (i + reader) & (panels - 1);
      unsigned src = base + p * panel;
      auto* out = dst + p * span * Words;
      unsigned owner = static_cast<unsigned long long>(src) * reciprocal >> 32;
      unsigned at = src - owner * shard, left = span;
      while (left) {
        const unsigned take = left < shard - at ? left : shard - at;
        cmd[0] = reinterpret_cast<__UINTPTR_TYPE__>(local + at * Words);
        cmd[2] = grid::tile(owner);
        cmd[3] = reinterpret_cast<__UINTPTR_TYPE__>(out);
        cmd[8] = take * Words * sizeof(float);
        cmd[16] = 1;
        while (cmd[16]) {}
        port.issue();
        left -= take;
        out += take * Words;
        at = 0;
        ++owner;
      }
    }
  }
};
}  // namespace sonic::blackhole
