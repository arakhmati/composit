#pragma once

#include "blackhole_tile.hpp"

namespace sonic::blackhole {

// A depth slice is shared across a rectangle of 8x16 output tiles.
// Both GEMM and implicit convolution accumulate entirely in L1.
template <unsigned Rows, unsigned Columns, unsigned Depth, bool PackedRHS = false, bool RowInput = false>
struct alignas(64) BlockedProduct {
  static constexpr unsigned columns = Columns;
  static_assert(Rows % 8 == 0 && Columns % 16 == 0 && Depth % 16 == 0 && Depth >= Columns);
  float rhs[Columns / 16][Depth * 16], lhs[Depth * 8];
  float sums[Rows * Columns], tile[8 * 16];
  float line[Depth];

  static constexpr unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

  template <bool Transposed, class IO>
  void load_rhs(IO& io, unsigned b, unsigned k, unsigned n, unsigned col, unsigned nc,
                unsigned start, unsigned count, unsigned padded) {
    const unsigned width = (nc + 15) / 16 * 16;
    if constexpr (PackedRHS) {
      // Uploaded [N/16, K, 16] panels already match the unpacker.
      // Only the last K slice may need local zero padding.
      for (unsigned j = 0; j < nc; j += 16) {
        auto* dest = rhs[j / 16];
        io.read(b + ((col + j) * k + start * 16) * 4, dest, count * 16 * 4);
        for (unsigned d = count * 16; d < padded * 16; ++d) dest[d] = 0;
      }
    } else if constexpr (Transposed) {
      // Each OHWI filter is one contiguous row of the transposed RHS.
      for (unsigned j = 0; j < width; ++j) {
        if (j < nc) io.read(b + ((col + j) * k + start) * 4, line, count * 4);
        for (unsigned d = 0; d < padded; ++d)
          rhs[j / 16][d * 16 + j % 16] = j < nc && d < count ? line[d] : 0;
      }
    } else {
      for (unsigned d = 0; d < padded; ++d) {
        if (d < count) io.read(b + ((start + d) * n + col) * 4, line, nc * 4);
        for (unsigned j = 0; j < width; ++j)
          rhs[j / 16][d * 16 + j % 16] = j < nc && d < count ? line[j] : 0;
      }
    }
  }

  struct Range {
    unsigned first, last;
  };

  static constexpr Range split(unsigned count, unsigned index, unsigned cores) {
    if (index >= cores) return {};
    if (cores == 1) return {0, count};
    const unsigned share = count / cores, extra = count % cores;
    const unsigned first = index * share + smaller(index, extra);
    return {first, first + share + (index < extra)};
  }

  template <bool Transposed, unsigned WindowPitch = 0, bool Broadcast = false, class IO, class LoadRow,
            class Finish = decltype(nullptr)>
  void multiply(IO& io, const LoadRow& load_row, unsigned b, unsigned c, unsigned m, unsigned k, unsigned n,
                unsigned index, unsigned cores, const Finish& finish = nullptr) {
    constexpr bool epilogue = !__is_same(Finish, decltype(nullptr));
    static_assert(!epilogue || (Transposed && RowInput));
    static_assert(!RowInput || (WindowPitch ? WindowPitch : Depth) <= 4080);
    static_assert(!Broadcast || (RowInput && !Transposed && !WindowPitch));
    auto block = [&](unsigned row, unsigned col, unsigned nr, unsigned nc) {
      const unsigned out_pitch = (nc + 15) / 16 * 16;
      // With an epilogue, keep the entire block contiguous even when
      // a worker cut leaves a narrower panel than the nominal width.
      const unsigned stride = epilogue ? out_pitch : Columns;
      for (unsigned start = 0; start < k; start += Depth) {
        const unsigned count = smaller(Depth, k - start), tiles = (count + 15) / 16;
        load_rhs<Transposed>(io, b, k, n, col, nc, start, count, tiles * 16);
        for (unsigned r = 0; r < nr; r += 8) {
          const float* panel = lhs;
          const unsigned lanes = smaller(8, nr - r);
          if constexpr (Broadcast) {
            load_row(row, start, count, 0, lhs);
            for (unsigned d = count; d < 16 * tiles; ++d) lhs[d] = 0;
          } else if constexpr (WindowPitch) {
            // Eight pixels share a ten-pixel, one-row window in L1.
            panel = load_row(row + r, start, count, r, line);
          } else {
            for (unsigned lane = 0; lane < 8; ++lane) {
              auto* dest = RowInput ? lhs + lane * Depth : line;
              const float* source = lane < lanes ? load_row(row + r + lane, start, count, r + lane, dest) : nullptr;
              if constexpr (RowInput) {
                for (unsigned d = source ? count : 0; d < 16 * tiles; ++d) dest[d] = 0;
              } else {
                for (unsigned d = 0; d < 16 * tiles; ++d)
                  lhs[(d / 16 * 8 + lane) * 16 + d % 16] = source && d < count ? source[d] : 0;
              }
            }
          }
          for (unsigned j = 0; j < nc; j += 16) {
            if constexpr (Broadcast) {
              bh_tile_row(panel, rhs[j / 16], sums + j, tiles, start != 0);
            } else if constexpr (RowInput) {
              // Pack the first FP32 slice directly into L1. Each later
              // PACR adds one completed slice at the same address.
              bh_tile_rows(panel, rhs[j / 16], sums + r * stride + j, tiles,
                           WindowPitch ? WindowPitch : Depth, start != 0, out_pitch);
            } else {
              bh_tile(lhs, rhs[j / 16], tile, tiles);
              for (unsigned lane = 0; lane < 8; ++lane)
                for (unsigned x = 0; x < 16; ++x) {
                  auto& partial = sums[(r + lane) * Columns + j + x];
                  partial = (start ? partial : 0) + tile[lane * 16 + x];
                }
            }
            io.mma(tiles);
          }
          if constexpr (RowInput && !epilogue) {
            if (start + count == k) {
              // PACR has already assembled adjacent tiles into rows.
              for (unsigned lane = 0; lane < lanes; ++lane) {
                const auto* src = sums + r * Columns + lane * out_pitch;
                io.write(c + ((row + r + lane) * n + col) * 4, src, nc * 4);
              }
            }
          }
        }
      }
      if constexpr (epilogue) finish(sums, col, nc, (nr + 7) / 8);
      if constexpr (!RowInput || epilogue) {
        for (unsigned r = 0; r < nr; ++r)
          io.write(c + ((row + r) * n + col) * 4, sums + r * stride, nc * 4);
      }
    };
    if (cores == 1 && index == 0) {
      for (unsigned row = 0; row < m; row += Rows)
        for (unsigned col = 0; col < n; col += Columns)
          block(row, col, smaller(Rows, m - row), smaller(Columns, n - col));
      return;
    }

    // Partition complete output tiles, never K. Walk each Rows-high band
    // column first so whole columns reuse their RHS panels. Only the ends
    // of a worker's interval can cut a column short.
    const unsigned mt = (m + 7) / 8, nt = (n + 15) / 16, band = Rows / 8 * nt;
    auto [next, end] = split(mt * nt, index, cores);
    while (next < end) {
      const unsigned top = next / band * (Rows / 8);
      const unsigned height = smaller(Rows / 8, mt - top);
      const unsigned within = next % band;
      const unsigned r = within % height, j = within / height;
      const unsigned row = (top + r) * 8, col = j * 16;
      const unsigned h = smaller(height - r, end - next);
      const unsigned w = h == height ? smaller(Columns / 16, smaller(nt - j, (end - next) / h)) : 1;
      block(row, col, smaller(h * 8, m - row), smaller(w * 16, n - col));
      next += h * w;
    }
  }
};

template <unsigned Rows, unsigned Columns, bool PackedRHS = false, bool RowInput = false, bool Broadcast = false>
struct ProductBlock : BlockedProduct<Rows, Columns, 256, PackedRHS, RowInput> {
  static_assert(sizeof(BlockedProduct<Rows, Columns, 256, PackedRHS, RowInput>) <= 148 * 1024);

  template <class IO>
  void run(IO& io, unsigned a, unsigned b, unsigned c, unsigned m, unsigned k, unsigned n,
           unsigned index = 0, unsigned cores = 1) {
    auto load = [&](unsigned row, unsigned start, unsigned count, unsigned, float* dest) {
      io.read(a + (row * k + start) * 4, dest, count * 4);
      return dest;
    };
    this->template multiply<false, 0, Broadcast>(io, load, b, c, m, k, n, index, cores);
  }
};

using Product = ProductBlock<128, 32>;

}  // namespace sonic::blackhole
