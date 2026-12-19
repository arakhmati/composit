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
          bool RowInput = false>
struct ImageBlock : BlockedProduct<Rows, Columns, 128, PackedRHS, RowInput>, PatchCache<Rows / 8 * (RowInput ? 10 : 8) * CachedChannels> {
  static constexpr unsigned depth = 128;
  static_assert(CachedChannels % depth == 0);
  using Base = BlockedProduct<Rows, Columns, depth, PackedRHS, RowInput>;
  static_assert(sizeof(Base) <= 108 * 1024);
  using Base::line;
  using Base::tile;
  using Base::smaller;
  using Base::split;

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

  template <class IO>
  void convolution(IO& io, unsigned input, unsigned weight, unsigned output, unsigned batch,
                   unsigned height, unsigned width, unsigned channels, unsigned oh, unsigned ow,
                   unsigned oc, unsigned kh, unsigned kw, unsigned sh, unsigned sw, unsigned ph, unsigned pw,
                   unsigned index = 0, unsigned cores = 1,
                   unsigned first = 0, unsigned pixels = ~0u) {
    auto load = [&](unsigned pixel, unsigned start, unsigned count, unsigned r, float* dest) {
      pixel += first;
      const unsigned base = input + (pixel / (oh * ow)) * height * width * channels * 4;
      if constexpr (CachedChannels && RowInput) {
        // Only complete, row-aligned strips use this path. One read of
        // the centers and available halos serves three horizontal taps.
        const unsigned tap = start / CachedChannels;
        auto* window = this->centers + (r / 8) * 10 * CachedChannels;
        if (start % (3 * CachedChannels) == 0) {
          const unsigned y = pixel / width % height + tap / 3 - 1;
          const unsigned x = pixel % width;
          const unsigned left = x == 0, right = x + 8 == width;
          const unsigned begin = y < height ? left * CachedChannels : 0;
          const unsigned end = y < height ? (10 - right) * CachedChannels : 0;
          for (unsigned j = 0; j < begin; ++j) window[j] = 0;
          if (end) io.read(base + (y * width + x + left - 1) * CachedChannels * 4,
                           window + begin, (end - begin) * 4);
          for (unsigned j = end; j < 10 * CachedChannels; ++j) window[j] = 0;
        }
        return window + (tap % 3) * CachedChannels + start % CachedChannels;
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
        kh * kw * channels, oc, index, cores);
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
