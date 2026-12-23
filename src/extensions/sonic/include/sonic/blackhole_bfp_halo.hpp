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

  // Each 64-pixel block starts at one of seven positions in a pair
  // of rows. Count the even columns of even rows before a boundary.
  static constexpr unsigned selected(unsigned w, unsigned block) {
    const unsigned pixel = block * 64, x = pixel % (2 * w);
    return pixel / (2 * w) * (w / 2) + (x < w ? x : w) / 2;
  }

  // One owner holds at most seven consecutive blocks. These span 112
  // samples plus at most one chunk from rounding the ends outwards.
  static constexpr unsigned sample_words = 15 * chunk_words;
  consteval bool scatter_fits(const ResidualLayout& layout, unsigned bank_words) const {
    if (w != 56 && w != 28) return false;
    if (layout.panels * sample_words > bank_words || layout.first_block(layout.members) != layout.blocks ||
        selected(w, layout.blocks) != panel * 8) return false;
    for (unsigned rank = 0; rank < layout.members; ++rank) {
      const auto begin = selected(w, layout.first_block(rank)), end = selected(w, layout.first_block(rank + 1));
      if (end - begin < 8 || ((end + 7) / 8 - begin / 8) * chunk_words > sample_words) return false;
    }
    return true;
  }

  constexpr unsigned sample_bytes(const ResidualLayout& layout) const {
    unsigned bytes = 0;
    for (unsigned rank = 0; rank < layout.members; ++rank) {
      const unsigned begin = selected(w, layout.first_block(rank));
      const unsigned end = selected(w, layout.first_block(rank + 1));
      // A complete chunk includes eight padding bytes. End fragments
      // carry just one shared exponent and 16 mantissas per pixel.
      bytes += (end - begin) * 17 + (end / 8 - (begin + 7) / 8) * 8;
    }
    return bytes * panels;
  }

  template <unsigned W, unsigned Phase>
  [[gnu::always_inline]] static void select_block(float* dst, const float* src) {
    constexpr unsigned begin = selected(W, Phase), end = selected(W, Phase + 1);
    static_assert(end > begin && end - begin <= 28);
#pragma GCC unroll 28
    for (unsigned pos = begin; pos < end; ++pos) {
      const unsigned x = pos * 2 + pos / (W / 2) * W - Phase * 64;
      const auto* from = src + x / 8 * chunk_words;
      auto* to = dst + (pos / 8 - begin / 8) * chunk_words;
      reinterpret_cast<unsigned char*>(to)[pos % 8] = reinterpret_cast<const unsigned char*>(from)[x % 8];
#pragma GCC unroll 4
      for (unsigned c = 0; c < 4; ++c) to[4 + pos % 8 * 4 + c] = from[4 + x % 8 * 4 + c];
    }
  }

  // A receiver can share an edge chunk between two workers. Send
  // disjoint exponent and mantissa ranges there. Interior chunks
  // travel as one burst up to each destination shard boundary.
  void publish_samples(BfpPort& port, const float* src, float* halo, unsigned base,
                       unsigned begin, unsigned end) const {
    const unsigned first = begin / 8;
    auto send = [&](unsigned pos, unsigned offset, unsigned bytes) {
      const unsigned owner = static_cast<unsigned long long>(base + pos) * reciprocal >> 32;
      const auto remote = reinterpret_cast<__UINTPTR_TYPE__>(halo + (base + pos - owner * shard) * chunk_words);
      const auto local = reinterpret_cast<__UINTPTR_TYPE__>(src + (pos - first) * chunk_words);
      port.transfer<true>(grid::tile(owner), remote + offset, local + offset, bytes);
      port.issue();
    };
    auto edge = [&](unsigned pos, unsigned at, unsigned n) {
      send(pos, at, n);
      send(pos, 16 + at * 16, n * 16);
    };
    if (begin % 8) edge(first, begin % 8, 8 - begin % 8);
    for (unsigned pos = (begin + 7) / 8; pos < end / 8;) {
      const unsigned owner = static_cast<unsigned long long>(base + pos) * reciprocal >> 32;
      const unsigned stop = (owner + 1) * shard - base;
      const unsigned count = (stop < end / 8 ? stop : end / 8) - pos;
      send(pos, 0, count * chunk_words * sizeof(float));
      pos += count;
    }
    if (end % 8) edge(end / 8, 0, end % 8);
  }

  template <unsigned W>
  void scatter(BfpPort& port, const float* input, float* buffer, float* halo,
               unsigned index, const ResidualLayout& layout, unsigned lane) const {
    const unsigned team = index / layout.members, rank = index % layout.members;
    const unsigned first = layout.first_block(rank), last = layout.first_block(rank + 1);
    const unsigned begin = selected(W, first), end = selected(W, last);
    for (unsigned p = lane; p < layout.panels; p += 4) {
      auto* out = buffer + p * sample_words;
      for (unsigned b = first; b < last; ++b) {
        const auto* src = input + ((b - first) * layout.panels + p) * 8 * chunk_words;
        auto* dst = out + (selected(W, b) / 8 - begin / 8) * chunk_words;
        switch (b % 7) {
          case 0: select_block<W, 0>(dst, src); break;
          case 1: select_block<W, 1>(dst, src); break;
          case 2: select_block<W, 2>(dst, src); break;
          case 3: select_block<W, 3>(dst, src); break;
          case 4: select_block<W, 4>(dst, src); break;
          case 5: select_block<W, 5>(dst, src); break;
          default: select_block<W, 6>(dst, src); break;
        }
      }
      // Commit a final store in the exponent padding. A fence alone
      // cannot ensure the NIU sees all preceding stores to L1.
      auto& marker = reinterpret_cast<volatile unsigned*>(out)[3];
      asm volatile("" ::: "memory");
      marker = 0;
      grid::Grid::commit(marker);
      publish_samples(port, out, halo, (p + team * layout.panels) * panel, begin, end);
    }
    port.drain();
  }

  void local_samples(BfpPort& port, const BfpShard& input, float* buffer, float* halo,
                     unsigned index, const ResidualLayout& layout, unsigned lane) const {
    const auto* src = input.local(port.stream, index);
    if (w == 56) scatter<56>(port, src, buffer, halo, index, layout, lane);
    else scatter<28>(port, src, buffer, halo, index, layout, lane);
  }

  // Other layouts borrow an input bank until all five harts finish sampling. Leave
  // the original packed activation live for the main residual branch.
  void read_samples(BfpPort& port, const BfpShard& input, float* bank, unsigned index, unsigned lane) const {
    if (index * shard >= panels * panel) return;
    const unsigned base = source_begin(index);
    const unsigned size = source_end(index) - base;
    const unsigned start = base + size * lane / 4, stop = base + size * (lane + 1) / 4;
    bank += (start - base) * chunk_words;
    port.span<false>(input, bank, start, stop - start);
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

  // Two single-team passes have image-aligned partitions of entire
  // output rows. A 56-pixel block covers one or two rows. The first
  // (16 * side / rows_per_block) % 120 workers have one extra block.
  // Each worker owns its stripe plus two overlapping input rows and
  // one final zero pixel per panel. No stripe crosses an image seam.
  template <unsigned Side>
  struct Stripe {
    static_assert(Side == 56 || Side == 28);
    static constexpr unsigned pitch = Side + 1, cols = Side == 56 ? 4 : 8;
    static constexpr unsigned lines = 56 / Side, blocks = 16 * Side / lines;
    static constexpr unsigned small = (blocks / folded_workers) * lines, large = small + lines;
    static constexpr unsigned extra = blocks % folded_workers, cut = extra * large;
    static constexpr unsigned panel = (large + 2) * pitch + 1;
    static constexpr unsigned words = panel * cols * 8;

    static constexpr unsigned payload() {
      // Left pads and the final sentinel use local stores. Every row
      // with real pixels is written once per destination. Only image
      // edges need a complete zero row over the local NoC endpoint.
      return ((16 * Side + 2 * folded_workers) * Side + 2 * 16) * cols * 32;
    }
    static constexpr unsigned count(unsigned worker) { return worker < extra ? large : small; }
    static constexpr unsigned first(unsigned worker) {
      return worker < extra ? worker * large : cut + (worker - extra) * small;
    }
    static constexpr unsigned owner(unsigned row) {
      return row < cut ? row / large : extra + (row - cut) / small;
    }
    static consteval bool aligned() {
      for (unsigned i = 0; i < folded_workers; ++i) {
        if (first(i) % Side + count(i) > Side || count(i) < 2) return false;
        if (owner(first(i)) != i || owner(first(i) + count(i) - 1) != i) return false;
      }
      return true;
    }
    static void pad(BfpPort& port, float* local, unsigned worker) {
      alignas(64) static constexpr float zero[8 * pitch]{};
      const unsigned rows = count(worker), start = first(worker);
      for (unsigned p = 0; p < cols; ++p) {
        auto* dst = local + p * panel * 8;
        for (unsigned y = 0; y <= rows + 2; ++y) {
#pragma GCC unroll 8
          for (unsigned c = 0; c < 8; ++c) dst[y * pitch * 8 + c] = 0;
        }
        if (start % Side == 0) port.read_local(zero, dst, pitch * 32);
        if ((start + rows) % Side == 0) port.read_local(zero, dst + (rows + 1) * pitch * 8, pitch * 32);
      }
      port.drain();
    }

    // A source row belongs to one output stripe plus the top or
    // bottom overlap of at most one neighboring worker. Each panel
    // has a uniform pitch even where the stripe length changes.
    static void scatter(BfpPort& port, float* local, const float* src, unsigned start, unsigned strips,
                        unsigned lane, unsigned lanes) {
      auto* const cmd = port.cmd;
      unsigned pixel = start * 8, left = strips * 8;
      while (left) {
        const unsigned row = pixel / Side, x = pixel % Side;
        const unsigned n = left < Side - x ? left : Side - x;
        const unsigned index = owner(row), y = row - first(index);
        auto send = [&](unsigned worker, unsigned pos) {
          cmd[5] = grid::tile(worker);
          cmd[8] = n * 32;
          for (unsigned p = lane; p < cols; p += lanes) {
            cmd[0] = reinterpret_cast<__UINTPTR_TYPE__>(src + p * strips * 64);
            cmd[3] = reinterpret_cast<__UINTPTR_TYPE__>(local + (p * panel + pos * pitch + x + 1) * 8);
            cmd[16] = 1;
            while (cmd[16]) {}
            port.issue();
          }
        };
        send(index, y + 1);
        if (!y && row % Side) send(index - 1, count(index - 1) + 1);
        if (y + 1 == count(index) && (row + 1) % Side) send(index + 1, 0);
        src += n * 8;
        pixel += n;
        left -= n;
      }
    }
  };
  static constexpr bool direct(unsigned side, unsigned channels) {
    return (side == 56 && channels == 64) || (side == 28 && channels == 128);
  }

  // The padded destination depends on input dimensions only. Both
  // spatial strides use the same layout and the same bank boundary.
  struct Destination {
    unsigned h, w, batch, channels;
    static constexpr unsigned kh = 3, sh = 1;
    unsigned oh{h};
    constexpr unsigned rows() const { return batch * h * w; }
  };

  struct Position { unsigned x, y, offset; };
  constexpr Position locate(unsigned pixel) const {
    const unsigned row = static_cast<unsigned long long>(pixel) * width_reciprocal >> 32;
    const unsigned image = static_cast<unsigned long long>(row) * width_reciprocal >> 32;
    const unsigned x = pixel - row * w;
    return {x, row - image * h, (row + image + 1) * pitch + x + 1};
  }

  // A row belongs to just one SRAM shard. Split at row and image
  // boundaries, leaving the zero column and zero rows untouched.
  void write_rows(BfpPort& port, float* local, const float* src, const Position& start,
                  unsigned remain, unsigned panel_offset = 0) const {
    auto* const regs = port.cmd;
    unsigned x = start.x, y = start.y, pos = start.offset + panel_offset;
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
        const unsigned end = chunk + 8 < count ? chunk + 8 : count;
        write_rows(port, local, expanded + chunk * 64, locate(pixel), (end - chunk) * 8);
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
