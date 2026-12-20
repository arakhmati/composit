#pragma once

#include "blackhole_product.hpp"

namespace sonic::blackhole {

template <unsigned Elements>
struct PatchCache {
  static_assert(Elements * sizeof(float) <= 96 * 1024);
  alignas(64) float centers[Elements];
};
template <>
struct PatchCache<0> {};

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

  // The horizontal taps read slots [0,8), [1,9), [2,10) in that order.
  // When a strip crosses a row boundary, the first tap needs a zero
  // immediately before the second row. Restore the first row's last
  // pixel for the center tap, then mask the second row's first pixel
  // for the right tap. Every real pixel is fetched at most once.
  template <class IO>
  void window(IO& io, float* dest, unsigned input, unsigned batch, unsigned height, unsigned width,
              unsigned pixel, unsigned tap) {
    constexpr unsigned c = CachedChannels;
    static_assert(c && c % 128 == 0);
    const unsigned x = pixel % width, dx = tap % 3, dy = tap / 3;
    auto clear = [&](unsigned slot, unsigned size) {
      if (size) bh_zero_tiles(dest + slot * c, size * (c / 128));
    };
    auto valid = [&](unsigned pos) { return pos / width % height + dy - 1 < height; };
    auto read = [&](unsigned slot, unsigned pos, unsigned size) {
      io.read(input + (pos + dy * width - width) * c * 4, dest + slot * c, size * c * 4);
    };
    if constexpr (RowSeams) {
      const unsigned n = width - x, next = pixel + n;
      if (n < 8 && next < batch * height * width) {
        if (!dx) {
          if (valid(pixel)) read(0, pixel - 1, n);
          else clear(0, n);
          clear(n, 1);
          if (valid(next)) read(n + 1, next, 9 - n);
          else clear(n + 1, 9 - n);
        } else if (dx == 1) {
          if (valid(pixel)) read(n, next - 1, 1);
        } else if (valid(next)) clear(n + 1, 1);
        return;
      }
    }
    if (dx) return;
    if (!valid(pixel)) return clear(0, 10);
    const unsigned begin = x == 0, end = smaller(10, width - x + 1);
    clear(0, begin);
    read(begin, pixel + begin - 1, end - begin);
    clear(end, 10 - end);
  }

  // Gather a slice of one flattened kh x kw x channels patch. Adjacent
  // horizontal taps can share a read even for a three-channel input.
  template <class IO>
  void patch(IO& io, unsigned input, unsigned height, unsigned width, unsigned channels,
             unsigned y, unsigned x, unsigned kw, unsigned start, unsigned count, float* dest) {
    const unsigned pitch = kw * channels;
    for (unsigned i = 0; i < count;) {
      const unsigned k = start + i, iy = y + k / pitch, offset = k % pitch;
      const unsigned ix = x + offset / channels, c = offset % channels;
      unsigned size = smaller(count - i, pitch - offset);
      // Coordinates wrap on the top and left padded edges.
      if (iy < height && ix < width) {
        size = smaller(size, (width - ix) * channels - c);
        io.read(input + ((iy * width + ix) * channels + c) * 4, dest + i, size * 4);
      } else {
        if (iy < height) size = smaller(size, channels - c);
        for (unsigned j = 0; j < size; ++j) dest[i + j] = 0;
      }
      i += size;
    }
  }

  template <class IO, class Finish = decltype(nullptr)>
  void convolution(IO& io, unsigned input, unsigned weight, unsigned output, unsigned batch,
                   unsigned height, unsigned width, unsigned channels, unsigned oh, unsigned ow,
                   unsigned oc, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw,
                   unsigned index = 0, unsigned cores = 1,
                   unsigned first = 0, unsigned pixels = ~0u, const Finish& finish = nullptr) {
    auto load = [&](unsigned pixel, unsigned start, unsigned count, unsigned r, float* dest) {
      pixel += first;
      const unsigned base = input + (pixel / (oh * ow)) * height * width * channels * 4;
      if constexpr (CachedChannels && RowInput) {
        const unsigned tap = start / CachedChannels;
        auto* strip = this->centers + (r / 8) * 10 * CachedChannels;
        if (start % CachedChannels == 0 && (RowSeams || tap % 3 == 0))
          window(io, strip, input, batch, height, width, pixel, tap);
        return strip + (tap % 3) * CachedChannels + start % CachedChannels;
      } else if constexpr (CachedChannels) {
        // For a unit-stride 3x3 filter, eight output pixels reuse the same
        // eight center pixels across all three horizontal taps. Read them
        // once at the start of each kernel row, preserving the K order.
        const unsigned tap = start / CachedChannels, lane = r % 8;
        const unsigned iy = pixel / width % height + tap / 3 - 1;
        if (iy < height) {
          auto* strip = this->centers + (r - lane) * CachedChannels;
          if (!lane && start % (3 * CachedChannels) == 0)
            io.read(base + (iy * width + pixel % width) * CachedChannels * 4, strip, 8 * CachedChannels * 4);
          const unsigned pos = lane + tap % 3 - 1;
          if (pos < 8) return strip + pos * CachedChannels + start % CachedChannels;
        }
        // The two outer halo pixels and padded rows use the ordinary gather.
      }
      patch(io, base, height, width, channels, pixel / ow % oh * sh - ph, pixel % ow * sw - pw,
            kw, start, count, dest);
      return dest;
    };
    this->template multiply<true, RowInput ? CachedChannels : 0>(
        io, load, weight, output + first * oc * 4, smaller(pixels, batch * oh * ow - first),
        kh * kw * channels, oc, index, cores, finish);
  }

  template <class IO>
  void pool(IO& io, unsigned input, unsigned output, unsigned batch, unsigned height, unsigned width,
            unsigned channels, unsigned oh, unsigned ow, unsigned kh, unsigned kw, unsigned sh, unsigned sw,
            unsigned ph, unsigned pw, unsigned index = 0, unsigned cores = 1) {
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
