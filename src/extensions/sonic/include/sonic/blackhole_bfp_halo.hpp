#pragma once

#include "blackhole_bfp_space.hpp"

namespace sonic::blackhole {

// A halo shard contains either contiguous BF16 rows for the 3x3 taps
// or sampled BFP8_B chunks for a stride-two pointwise projection.
// In both layouts a team reads one linear interval per channel panel.
struct BfpHalo {
  unsigned w, h, stride, pitch, height, panels;
  unsigned lines, shard, panel;
  unsigned reciprocal, width_reciprocal;

  template <class Geometry>
  constexpr BfpHalo(const Geometry& s, unsigned count)
      : w(s.w), h(s.h), stride(s.sh), pitch(w + 1), height(s.oh),
        panels(s.channels / 16), lines(s.batch * (h + 1)),
        shard(s.kh == 1 ? (panels * s.rows() / 8 + count - 1) / count :
                          ((panels * lines + 2 + count - 1) / count) * pitch),
        panel(s.kh == 1 ? s.rows() / 8 : lines * pitch),
        reciprocal(shard > 1 ? ~0u / shard + 1 : 0), width_reciprocal(w > 1 ? ~0u / w + 1 : 0) {}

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

  // Keep all overlapping 3x3 rows in one input bank. A worker
  // appends only the rows beyond its previous window. Each panel
  // has the same pitch throughout this worker's sequence of blocks.
  constexpr bool reuse_rows() const { return stride == 1 && w == 56 && panels == 4; }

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

  // Two input rows span w/4 packed chunks at these resolutions.
  // Read only those intersecting the first row, including its partial
  // last chunk at width 28. Keep the original offsets for compaction.
  constexpr unsigned sample_chunks(unsigned stop) const {
    const unsigned pair = w / 4, used = (pair + 1) / 2;
    return stop / pair * used + (stop % pair < used ? stop % pair : used);
  }

  // Borrow one input bank until all five harts finish sampling. Leave
  // the original packed activation live for the main residual branch.
  void read_samples(BfpPort& port, const BfpShard& input, float* bank, unsigned index,
                    const ResidualLayout& layout, unsigned lane) const {
    if (index * shard >= panels * panel) return;
    const unsigned base = source_begin(index);
    const unsigned size = source_end(index) - base;
    const unsigned start = base + size * lane / 4, stop = base + size * (lane + 1) / 4;
    bank += (start - base) * chunk_words;
    if (!layout.teams) port.span<false>(input, bank, start, stop - start);
    else for (unsigned pos = start; pos < stop;) {
      const unsigned pair = w / 4, used = (pair + 1) / 2, at = pos % pair;
      if (at >= used) {
        const auto skip = pair - at < stop - pos ? pair - at : stop - pos;
        pos += skip;
        bank += skip * chunk_words;
        continue;
      }
      const auto stripe = pos / 8;
      const auto a = layout.locate(stripe % layout.blocks, stripe / layout.blocks);
      const auto left = stop - pos < used - at ? stop - pos : used - at;
      const unsigned n = left < 8 - pos % 8 ? left : 8 - pos % 8;
      port.read_chunks(input, a, pos % 8, bank, n);
      pos += n;
      bank += n * chunk_words;
    }
    port.drain();
  }

  // Each hart copies disjoint 8x16 chunks. A group of N selected
  // pixels lies in the same input chunk because 2*N divides both
  // the input width and the eight-pixel chunk. Step over skipped
  // rows between groups, keeping each exponent with its mantissas.
  template <unsigned N>
  void compact_groups(const float* bank, float* local, unsigned index, unsigned lane) const {
    const unsigned first = index * shard, last = end(index), base = source_begin(index) * 8;
    for (unsigned i = first + lane; i < last; i += 5) {
      const unsigned row = i * 8 / height;
      unsigned x = i * 8 - row * height;
      unsigned pixel = i * 16 + row * w - base;
      auto* dst = local + (i - first) * chunk_words;
      for (unsigned start = 0; start < 8; start += N) {
        const auto* src = bank + pixel / 8 * chunk_words;
        const unsigned pos = pixel % 8;
#pragma GCC unroll 4
        for (unsigned j = 0; j < N; ++j) {
          const unsigned at = pos + 2 * j;
          reinterpret_cast<unsigned char*>(dst)[start + j] = reinterpret_cast<const unsigned char*>(src)[at];
#pragma GCC unroll 4
          for (unsigned c = 0; c < 4; ++c)
            dst[4 + (start + j) * 4 + c] = src[4 + at * 4 + c];
        }
        pixel += 2 * N;
        x += N;
        if (x == height) {
          x = 0;
          pixel += w;
        }
      }
    }
  }

  void compact(const float* bank, float* local, unsigned index, unsigned lane) const {
    if (w % 8 == 0) compact_groups<4>(bank, local, index, lane);
    else if (w % 4 == 0) compact_groups<2>(bank, local, index, lane);
    else compact_groups<1>(bank, local, index, lane);
  }

  // Expand and scatter complementary halves of the source in parallel.
  // The first cut ends on an eight-chunk stripe. Neighbors start at
  // opposite ends to avoid concentrating writes on half the grid.
  struct Range { unsigned first, last; };
  static constexpr Range half(unsigned count, unsigned index, unsigned pass) {
    const unsigned split = count / 16 * 8;
    return (pass ^ (index & 1)) ? Range{split, count} : Range{0, split};
  }

  // Share a zero column between adjacent 3x3 rows and a zero row
  // between adjacent images.
  void pad(BfpPort& port, float* local, unsigned index) const {
    alignas(64) static constexpr float zero[64 * 8]{};
    const unsigned begin = index * shard / pitch, finish = begin + shard / pitch;
    unsigned y = begin % (h + 1);
    for (unsigned i = begin; i < finish && i <= panels * lines + 1; ++i) {
      auto* dst = local + (i - begin) * pitch * 8;
      if (!y || i > panels * lines) {
        port.read_local(zero, dst, pitch * 32);
        port.issue();
      } else {
#pragma GCC unroll 8
        for (unsigned j = 0; j < 8; ++j) dst[j] = 0;
      }
      if (++y > h) y = 0;
    }
    port.drain();
  }

  // Three senders divide the local stripes. Each BF16 vector goes to
  // the owner of its padded row, which never crosses an SRAM shard.
  // The halo scratch is independent of both active expansion halves.
  template <class Signal>
  void distribute(BfpPort& port, const BfpShard& input, const float* expanded, float* local,
                  unsigned index, unsigned lane, unsigned count, const Signal& done) const {
    const unsigned relative = index < input.first ? index + folded_workers - input.first : index - input.first;
    auto* const regs = port.cmd;
    regs[2] = port.tile;
    regs[7] = 0x12;
    for (unsigned pass = 0; pass < 2; ++pass) {
      const auto [first, last] = half(count, index, pass);
      const unsigned stripes = (last - first + 7) / 8;
      if (!stripes) continue;
      const unsigned start = index % stripes;
      done.wait(pass + 1);
      for (unsigned i = lane; i < stripes; i += 3) {
        const unsigned chunk = first + 8 * (i + start < stripes ? i + start : i + start - stripes);
        const unsigned pixel = (relative + chunk / 8 * folded_workers) * 64;
        const unsigned row = static_cast<unsigned long long>(pixel) * width_reciprocal >> 32;
        const unsigned batch = static_cast<unsigned long long>(row) * width_reciprocal >> 32;
        unsigned x = pixel - row * w;
        unsigned y = row - batch * h;
        unsigned pos = (row + batch + 1) * pitch + x + 1;
        auto* src = expanded + chunk * 64;
        const unsigned end = chunk + 8 < count ? chunk + 8 : count;
        unsigned remain = (end - chunk) * 8;

        while (remain) {
          const unsigned n = remain < w - x ? remain : w - x;
          const unsigned owner = static_cast<unsigned long long>(pos) * reciprocal >> 32;
          const auto* dst = local + (pos - owner * shard) * 8;
          regs[0] = reinterpret_cast<__UINTPTR_TYPE__>(src);
          regs[3] = reinterpret_cast<__UINTPTR_TYPE__>(dst);
          regs[5] = grid::tile(owner);
          regs[8] = n * 32;
          regs[16] = 1;
          while (regs[16]) {}
          port.issue();
          src += n * 8;
          remain -= n;
          x = 0;
          pos += n + 1;
          if (++y == h) {
            y = 0;
            pos += pitch;
          }
        }
      }
    }
    port.drain();
  }

  template <unsigned Words>
  void fetch(BfpPort& port, const float* local, float* dst, unsigned base, unsigned span, unsigned reader,
             unsigned lane = 0, unsigned step = 1, unsigned local_pitch = 0) const {
    auto* cmd = port.cmd;
    cmd[5] = port.tile;
    cmd[7] = 0x2090;
    // Rotate requests so teams need not queue at one panel's owner.
    for (unsigned i = lane; i < panels; i += step) {
      unsigned p = (i + reader) & (panels - 1);
      unsigned src = base + p * panel;
      auto* out = dst + p * (local_pitch ? local_pitch : span) * Words;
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
