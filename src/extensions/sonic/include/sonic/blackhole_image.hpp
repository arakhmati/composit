#pragma once

#include "blackhole_product.hpp"

namespace sonic::blackhole {

extern "C" void bh_max_pool(float* strip);

template <unsigned Elements>
struct PatchCache {
  static_assert(Elements * sizeof(float) <= 96 * 1024);
  alignas(64) float centers[Elements];
};
template <>
struct PatchCache<0> {};

// The RGB stem uses a 7x7 filter, stride two, padding three. The
// caller selects full, row-aligned strips from resident NHWC input.
// Preserve the exact K order and reuse the existing 128-word line.
struct RgbStrip {
  static constexpr unsigned depth = 128;
  // Eight strided RGB windows use overlapping segments of one input row.
  // Read their union once into a line with matching low address bits.
  template <unsigned Words, class IO>
  [[gnu::noinline]] static void row(IO& io, float* line, float* dest, unsigned input,
                                  unsigned width, unsigned y, unsigned x, bool valid) {
    // Successive windows start six words apart. Left padding spans
    // three pixels (nine words), including either partial K slice.
    constexpr unsigned span = 7 * 6 + Words;
    static_assert(span + 15 <= depth);
    const unsigned begin = x < 9 ? 9 - x : 0;
    const unsigned left = x + begin - 9;
    const unsigned available = valid ? width * 3 - left : 0;
    const unsigned count = available < span - begin ? available : span - begin;
    const unsigned src = input + (y * width * 3 + left) * 4;
    auto* row = line + ((src / 4 - begin) & 15);
    for (unsigned c = 0; c < begin; ++c) row[c] = 0;
    if (count) io.read(src, row + begin, count * 4);
    for (unsigned c = begin + count; c < span; ++c) row[c] = 0;
    for (unsigned j = 0; j < 8; ++j) {
#pragma GCC unroll 21
      for (unsigned c = 0; c < Words; ++c) dest[j * depth + c] = row[j * 6 + c];
    }
  }
};

// Keep pixels in NHWC and gather one depth slice of the implicit patch
// matrix into L1. Filters may be OHWI or uploaded as packed RHS panels.
template <unsigned Rows, unsigned Columns, bool PackedRHS = false, unsigned CachedChannels = 0,
          bool RowInput = false, bool RowSeams = false, unsigned Strips = Rows / 8>
struct ImageBlock : BlockedProduct<Rows, Columns, 128, PackedRHS, RowInput>,
                    PatchCache<Strips * (RowInput ? 10 : 8) * CachedChannels> {
  static_assert(Strips && Strips <= Rows / 8);
  static constexpr unsigned depth = 128;
  static_assert(CachedChannels % depth == 0);
  using Base = BlockedProduct<Rows, Columns, depth, PackedRHS, RowInput>;
  static_assert(sizeof(Base) <= 108 * 1024);
  using Base::line;
  using Base::tile;
  using Base::smaller;
  using Base::split;

  // A static stream computes these reciprocals at compile time. For
  // other schedules compute them once per convolution, not per strip.
  struct Divisors {
    unsigned rows, columns, pitch;
    constexpr Divisors(unsigned oh, unsigned ow, unsigned stride)
        : rows(~0u / oh), columns(~0u / ow), pitch(~0u / stride) {}

    // mulhu rounds down by at most one because n < 2^32 and the
    // reciprocal underestimates 2^32 / d by at most one.
    static constexpr unsigned quotient(unsigned n, unsigned d, unsigned reciprocal) {
      const unsigned q = (1ull * n * reciprocal) >> 32;
      return q + (n - q * d >= d);
    }
  };

  // The horizontal taps read slots [0,8), [1,9), [2,10) in that order.
  // When a strip crosses a row boundary, the first tap needs a zero
  // immediately before the second row. Restore the first row's last
  // pixel for the center tap, then mask the second row's first pixel
  // for the right tap. Every real pixel is fetched at most once.
  template <class IO>
  void window(IO& io, float* dest, unsigned input, unsigned batch, unsigned height, unsigned width,
              unsigned pixel, unsigned dx, unsigned dy, const Divisors& index) {
    constexpr unsigned c = CachedChannels;
    static_assert(c && c % 128 == 0);
    const unsigned row = index.quotient(pixel, width, index.columns), x = pixel - row * width;
    const unsigned y = row - index.quotient(row, height, index.rows) * height;
    auto clear = [&](unsigned slot, unsigned size) {
      if (size) bh_zero_tiles(dest + slot * c, size * (c / 128));
    };
    const bool valid = y + dy - 1 < height;
    auto read = [&](unsigned slot, unsigned pos, unsigned size) {
      io.read(input + (pos + dy * width - width) * c * 4, dest + slot * c, size * c * 4);
    };
    if constexpr (RowSeams) {
      const unsigned n = width - x, next = pixel + n;
      if (n < 8 && next < batch * height * width) {
        const bool next_valid = (y + 1 == height ? 0 : y + 1) + dy - 1 < height;
        if (!dx) {
          if (valid) read(0, pixel - 1, n);
          else clear(0, n);
          clear(n, 1);
          if (next_valid) read(n + 1, next, 9 - n);
          else clear(n + 1, 9 - n);
        } else if (dx == 1) {
          if (valid) read(n, next - 1, 1);
        } else if (next_valid) clear(n + 1, 1);
        return;
      }
    }
    if (dx) return;
    if (!valid) return clear(0, 10);
    const unsigned begin = x == 0, end = smaller(10, width - x + 1);
    clear(0, begin);
    read(begin, pixel + begin - 1, end - begin);
    clear(end, 10 - end);
  }

  // Streamed operands start and end on 16-word boundaries. Issue
  // straight-line stores for padding instead of branching per word.
  static void zero_aligned(float* data, unsigned count) {
    for (unsigned i = 0; i < count; i += 16) {
#pragma GCC unroll 16
      for (unsigned j = 0; j < 16; ++j) data[i + j] = 0;
    }
  }

  // Fill up to eight rows of a row-major panel. Walk each kernel row
  // across adjacent pixels together, splitting at output row boundaries.
  // Coordinates and divisions are shared, even for small RGB patches.
  template <bool Aligned = false, class IO>
  static void gather(IO& io, float* dest, unsigned input, unsigned height, unsigned width,
                     unsigned channels, unsigned oh, unsigned ow, unsigned kw, unsigned sh, unsigned sw,
                     unsigned ph, unsigned pw, unsigned pixel, unsigned lanes, unsigned start, unsigned count,
                     const Divisors& index, unsigned row_pitch = depth) {
    const unsigned pitch = kw * channels, words = width * channels;
    const unsigned first = index.quotient(start, pitch, index.pitch), column = start - first * pitch;
    const unsigned left = pw * channels;
    while (lanes) {
      const unsigned y = index.quotient(pixel, ow, index.columns), x = pixel - y * ow;
      const unsigned batch = index.quotient(y, oh, index.rows);
      const unsigned n = smaller(ow - x, lanes);
      const unsigned base = input + batch * height * words * 4;
      unsigned iy = (y - batch * oh) * sh - ph + first;
      for (unsigned i = 0, offset = column; i < count; offset = 0, ++iy) {
        const unsigned size = smaller(count - i, pitch - offset);
        unsigned pos = x * sw * channels + offset;
        for (unsigned j = 0; j < n; ++j, pos += sw * channels) {
          auto* row = dest + j * row_pitch + i;
          const unsigned begin = pos < left ? smaller(size, left - pos) : 0;
          const unsigned ix = pos + begin - left;
          const unsigned valid = iy < height && ix < words ? smaller(size - begin, words - ix) : 0;
          if constexpr (Aligned) zero_aligned(row, begin);
          else for (unsigned d = 0; d < begin; ++d) row[d] = 0;
          if (valid) io.read(base + (iy * words + ix) * 4, row + begin, valid * 4);
          if constexpr (Aligned) zero_aligned(row + begin + valid, size - begin - valid);
          else for (unsigned d = begin + valid; d < size; ++d) row[d] = 0;
        }
        i += size;
      }
      lanes -= n;
      pixel += n;
      dest += n * row_pitch;
    }
  }

  static constexpr bool pointwise(unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw) {
    return kh == 1 && kw == 1 && sh == 1 && sw == 1 && !ph && !pw;
  }

  template <class IO>
  static void load_rows(IO& io, float* dest, unsigned input, unsigned height, unsigned width, unsigned channels,
                        unsigned oh, unsigned ow, unsigned kh, unsigned kw, unsigned sh, unsigned sw,
                        unsigned ph, unsigned pw, unsigned pixel, unsigned lanes, unsigned start, unsigned count,
                        unsigned pitch, const Divisors& index) {
    if (!pointwise(kh, kw, sh, sw, ph, pw))
      return gather(io, dest, input, height, width, channels, oh, ow, kw, sh, sw, ph, pw,
                    pixel, lanes, start, count, index);

    // A unit-stride 1x1 input is already a flat [BHW, C] matrix.
    const unsigned src = input + (pixel * channels + start) * 4;
    if (channels == pitch) {
      io.read(src, dest, lanes * pitch * 4);
    } else {
      for (unsigned j = 0; j < lanes; ++j)
        io.read(src + j * channels * 4, dest + j * pitch, count * 4);
    }
  }

  template <class IO>
  void rgb(IO& io, float* dest, unsigned input, unsigned height, unsigned width, unsigned oh, unsigned ow,
           unsigned pixel, unsigned start, const Divisors& divisors) {
    static_assert(depth == RgbStrip::depth);
    const unsigned row = divisors.quotient(pixel, ow, divisors.columns), x = (pixel - row * ow) * 6;
    const unsigned batch = divisors.quotient(row, oh, divisors.rows), y = (row - batch * oh) * 2;
    input += batch * height * width * 12;
    // Keep the exact 128 + 19 K-slice boundary in the seventh kernel row.
    if (!start) {
      for (unsigned dy = 0; dy < 6; ++dy)
        RgbStrip::row<21>(io, line, dest + dy * 21, input, width, y + dy - 3, x, y + dy - 3 < height);
      RgbStrip::row<2>(io, line, dest + 126, input, width, y + 3, x, y + 3 < height);
    } else {
      RgbStrip::row<19>(io, line, dest, input, width, y + 3, x + 2, y + 3 < height);
    }
  }

  template <class IO, class Finish = decltype(nullptr)>
  void convolution(IO& io, unsigned input, unsigned weight, unsigned output, unsigned batch,
                   unsigned height, unsigned width, unsigned channels, unsigned oh, unsigned ow,
                   unsigned oc, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw,
                   unsigned index = 0, unsigned cores = 1,
                   unsigned first = 0, unsigned pixels = ~0u, const Finish& finish = nullptr) {
    const unsigned rows = smaller(pixels, batch * oh * ow - first);
    const Divisors divisors(oh, ow, kw * channels);
    // Only full strips contained in one row can share a horizontal
    // read. Keep the ordinary traffic pattern for DRAM operands.
    const bool rgb_strips = RowInput && channels == 3 && kh == 7 && kw == 7 && sh == 2 && sw == 2 &&
                            ph == 3 && pw == 3 && ow % 8 == 0 && first % 8 == 0 && input >= IO::sram_base;
    auto load = [&](unsigned pixel, unsigned start, unsigned count, unsigned r, float* dest) {
      const unsigned lanes = RowInput ? smaller(8, rows - pixel) : 1;
      pixel += first;
      if constexpr (CachedChannels && RowInput) {
        const unsigned tap = start / CachedChannels;
        // For taps 0..8, floor(tap * 11 / 32) = floor(tap / 3).
        const unsigned dy = tap * 11 >> 5, dx = tap - dy * 3;
        auto* strip = this->centers + (r / 8) * 10 * CachedChannels;
        if (start % CachedChannels == 0 && (RowSeams || !dx))
          window(io, strip, input, batch, height, width, pixel, dx, dy, divisors);
        return strip + dx * CachedChannels + start % CachedChannels;
      } else if constexpr (CachedChannels) {
        // For a unit-stride 3x3 filter, eight output pixels reuse the same
        // eight center pixels across all three horizontal taps. Read them
        // once at the start of each kernel row, preserving the K order.
        const unsigned tap = start / CachedChannels, lane = r % 8;
        const unsigned iy = pixel / width % height + tap / 3 - 1;
        if (iy < height) {
          const unsigned base = input + pixel / (oh * ow) * height * width * channels * 4;
          auto* strip = this->centers + (r - lane) * CachedChannels;
          if (!lane && start % (3 * CachedChannels) == 0)
            io.read(base + (iy * width + pixel % width) * CachedChannels * 4, strip, 8 * CachedChannels * 4);
          const unsigned pos = lane + tap % 3 - 1;
          if (pos < 8) return strip + pos * CachedChannels + start % CachedChannels;
        }
        // The two outer halo pixels and padded rows use the ordinary gather.
      }
      if (rgb_strips && lanes == 8) {
        rgb(io, dest, input, height, width, oh, ow, pixel, start, divisors);
      } else {
        load_rows(io, dest, input, height, width, channels, oh, ow, kh, kw, sh, sw, ph, pw,
                  pixel, lanes, start, count, depth, divisors);
      }
      if constexpr (RowInput) {
        // The row unpacker consumes a whole strip, including the final
        // partial output and the final 16-word depth tile.
        const unsigned padded = (count + 15) / 16 * 16;
        if (count != padded || lanes < 8)
          for (unsigned j = 0; j < 8; ++j)
            for (unsigned d = j < lanes ? count : 0; d < padded; ++d) dest[j * depth + d] = 0;
      }
      return dest;
    };
    constexpr unsigned pitch = RowInput ? (CachedChannels ? CachedChannels : depth) : 0;
    this->template multiply<true, pitch>(
        io, load, weight, output + first * oc * 4, rows,
        kh * kw * channels, oc, index, cores, finish);
  }

  template <bool Strip = false, class IO>
  void pool(IO& io, unsigned input, unsigned output, unsigned batch, unsigned height, unsigned width,
            unsigned channels, unsigned oh, unsigned ow, unsigned kh, unsigned kw, unsigned sh, unsigned sw,
            unsigned ph, unsigned pw, unsigned index = 0, unsigned cores = 1) {
#ifdef __riscv
    if constexpr (Strip) {
      // The first RHS panel holds 2,048 floats. Reuse its first 1,728
      // for the inputs and pack the four 64-channel results in place.
      constexpr unsigned span = 9;
      const auto [start, finish] = split(batch * oh * (ow / 4), index, cores);
      auto* strip = this->rhs[0];
      for (unsigned i = start; i < finish; ++i) {
        const unsigned row = i / (ow / 4), left = (i % (ow / 4)) * 8;
        const unsigned b = row / oh, top = (row % oh) * 2;
        for (unsigned dy = 0; dy < 3; ++dy) {
          auto* dest = strip + dy * span * 64;
          const unsigned y = top + dy - 1;
          const unsigned begin = left == 0;
          const unsigned x = left + begin - 1;
          const unsigned valid = y < height ? smaller(width - x, span - begin) : 0;
          for (unsigned j = 0; j < begin * 64; ++j) dest[j] = -__builtin_inff();
          if (valid) io.read(input + ((b * height + y) * width + x) * 256, dest + begin * 64, valid * 256);
          for (unsigned j = (begin + valid) * 64; j < span * 64; ++j) dest[j] = -__builtin_inff();
        }
        bh_max_pool(strip);
        io.write(output + i * 1024, strip, 1024);
      }
      return;
    }
#endif
    const auto [begin, end] = split(batch * oh * ow, index, cores);
    for (unsigned pixel = begin; pixel < end; ++pixel) {
      const unsigned b = pixel / (oh * ow), y = pixel / ow % oh * sh - ph, x = pixel % ow * sw - pw;
      for (unsigned c = 0; c < channels; c += depth) {
        const unsigned count = smaller(depth, channels - c);
        for (unsigned i = 0; i < count; ++i) tile[i] = -__builtin_inff();
        for (unsigned dy = 0; dy < kh; ++dy) {
          for (unsigned dx = 0; dx < kw; ++dx) {
            if (y + dy >= height || x + dx >= width) continue;
            const unsigned src = ((b * height + y + dy) * width + x + dx) * channels;
            io.read(input + (src + c) * 4, line, count * 4);
            for (unsigned i = 0; i < count; ++i)
              if (line[i] > tile[i] || line[i] != line[i]) tile[i] = line[i];
          }
        }
        io.write(output + (pixel * channels + c) * 4, tile, count * 4);
      }
    }
  }

  template <class IO>
  void interpolate(IO& io, unsigned input, unsigned output, unsigned batch, unsigned height,
                   unsigned width, unsigned channels, unsigned index = 0, unsigned cores = 1,
                   unsigned first = 0, unsigned pixels = ~0u) {
    // The planner cuts only at complete input rows. Each pixel produces
    // four outputs, so each worker still reads its input only once.
    const unsigned start = first / 4;
    const auto [begin, end] = split(smaller(pixels / 4, batch * height * width - start), index, cores);
    for (unsigned pixel = start + begin; pixel < start + end; ++pixel) {
      const unsigned top = 2 * (pixel / width) * (2 * width) + 2 * (pixel % width);
      for (unsigned c = 0; c < channels; c += depth) {
        const unsigned bytes = smaller(depth, channels - c) * 4;
        io.read(input + (pixel * channels + c) * 4, line, bytes);
        for (unsigned y = 0; y < 2; ++y)
          for (unsigned x = 0; x < 2; ++x)
            io.write(output + ((top + y * 2 * width + x) * channels + c) * 4, line, bytes);
      }
    }
  }
};

using Image = ImageBlock<96, 64>;

}  // namespace sonic::blackhole
