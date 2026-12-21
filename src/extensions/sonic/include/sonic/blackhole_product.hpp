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

  template <bool Transposed, bool BF16 = false, class IO>
  void load_rhs(IO& io, unsigned b, unsigned k, unsigned n, unsigned col, unsigned nc,
                unsigned start, unsigned count, unsigned padded) {
    const unsigned width = (nc + 15) / 16 * 16;
    if constexpr (PackedRHS) {
      // Uploaded [N/16, K, 16] panels already match the unpacker.
      // Only the last K slice may need local zero padding.
      constexpr unsigned bytes = BF16 ? 2 : 4;
      constexpr unsigned words = 16 * bytes / sizeof(float);
      for (unsigned j = 0; j < nc; j += 16) {
        auto* dest = rhs[j / 16];
        io.read(b + ((col + j) * k + start * 16) * bytes, dest, count * 16 * bytes);
        for (unsigned d = count * words; d < padded * words; ++d) dest[d] = 0;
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

  template <class Visit>
  static void visit_blocks(unsigned m, unsigned n, unsigned rows, unsigned columns,
                           unsigned index, unsigned cores, const Visit& block, unsigned cut_strips = 1) {
    if (cores == 1 && index == 0) {
      for (unsigned row = 0; row < m; row += rows)
        for (unsigned col = 0; col < n; col += columns)
          block(row, col, smaller(rows, m - row), smaller(columns, n - col));
      return;
    }

    // Partition complete output tiles, never K. Walk each rows-high band
    // column first so whole columns reuse their RHS panels. Only the ends
    // of a worker's interval can cut a column short.
    const unsigned mt = (m + 7) / 8, nt = (n + 15) / 16, band = rows / 8 * nt;
    // Aligned streams divide only complete bands of columns. The
    // planner requires the strip count to be divisible by cut_strips.
    auto [next, end] = split(mt / cut_strips * nt, index, cores);
    next *= cut_strips;
    end *= cut_strips;
    while (next < end) {
      const unsigned top = next / band * (rows / 8);
      const unsigned height = smaller(rows / 8, mt - top);
      const unsigned within = next % band;
      const unsigned r = within % height, j = within / height;
      const unsigned row = (top + r) * 8, col = j * 16;
      const unsigned h = smaller(height - r, end - next);
      const unsigned w = h == height ? smaller(columns / 16, smaller(nt - j, (end - next) / h)) : 1;
      block(row, col, smaller(h * 8, m - row), smaller(w * 16, n - col));
      next += h * w;
    }
  }

  template <bool Transposed, unsigned WindowPitch = 0, bool Broadcast = false, bool BF16 = false, class IO, class LoadRow,
            class Finish = decltype(nullptr)>
  void multiply(IO& io, const LoadRow& load_row, unsigned b, unsigned c, unsigned m, unsigned k, unsigned n,
                unsigned index, unsigned cores, const Finish& finish = nullptr) {
    constexpr bool epilogue = !__is_same(Finish, decltype(nullptr));
    static_assert(!BF16 || (PackedRHS && RowInput && !Transposed && !Broadcast));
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
        const float* local = nullptr;
        if constexpr (Transposed && PackedRHS && RowInput && requires { io.local_rhs; })
          local = io.local_rhs;
        if (!local) load_rhs<Transposed, BF16>(io, b, k, n, col, nc, start, count, tiles * 16);
        for (unsigned r = 0; r < nr; r += 8) {
          const float* panel = lhs;
          const unsigned lanes = smaller(8, nr - r);
          if constexpr (Broadcast) {
            load_row(row, start, count, 0, lhs);
            for (unsigned d = count; d < 16 * tiles; ++d) lhs[d] = 0;
          } else if constexpr (WindowPitch) {
            // Eight pixels share a ten-pixel, one-row window in L1.
            panel = load_row(row + r, start, count, r, lhs);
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
#ifdef __riscv
          if constexpr (RowInput && !Broadcast) {
            // One setup and drain for the whole 8-row strip. A replicated
            // filter can be unpacked in place using its original K stride.
            // A BF16 panel occupies the first half of its FP32 buffer.
            // The unpacker's inter-panel stride counts input elements.
            constexpr unsigned rhs_depth = BF16 ? 2 * Depth : Depth;
            bh_tile_panel(panel, local ? local + col * k + start * 16 : rhs[0], sums + r * stride,
                          tiles, WindowPitch ? WindowPitch : Depth, start != 0, out_pitch, local ? k : rhs_depth);
            io.mma(tiles * (out_pitch / 16));
          } else
#endif
          for (unsigned j = 0; j < nc; j += 16) {
            if constexpr (Broadcast) {
              bh_tile_row(panel, rhs[j / 16], sums + j, tiles, start != 0);
            } else if constexpr (RowInput) {
              // Pack the first FP32 slice directly into L1. Each later
              // PACR adds one completed slice at the same address.
              bh_tile_rows(panel, local ? local + (col + j) * k + start * 16 : rhs[j / 16], sums + r * stride + j, tiles,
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
    visit_blocks(m, n, Rows, Columns, index, cores, block);
  }
};

template <unsigned Rows, unsigned Columns, bool PackedRHS = false, bool RowInput = false, bool Broadcast = false>
struct ProductBlock : BlockedProduct<Rows, Columns, 256, PackedRHS, RowInput> {
  static_assert(sizeof(BlockedProduct<Rows, Columns, 256, PackedRHS, RowInput>) <= 148 * 1024);

  template <bool BF16 = false, class IO>
  void run(IO& io, unsigned a, unsigned b, unsigned c, unsigned m, unsigned k, unsigned n,
           unsigned index = 0, unsigned cores = 1) {
    auto load = [&](unsigned row, unsigned start, unsigned count, unsigned, float* dest) {
      io.read(a + (row * k + start) * 4, dest, count * 4);
      return dest;
    };
    this->template multiply<false, 0, Broadcast, BF16>(io, load, b, c, m, k, n, index, cores);
  }

#ifdef __riscv
  // Keep BF16 classifier weights compact all the way from SRAM to SrcA.
  template <class IO>
  void run_bf16(IO& io, unsigned a, unsigned b, unsigned c, unsigned m, unsigned k, unsigned n,
                unsigned index = 0, unsigned cores = 1) {
    auto* cfg = reinterpret_cast<volatile unsigned*>(0xffef0000);
    cfg[64] = 0x00100015;
    cfg[72] = 5;
    run<true>(io, a, b, c, m, k, n, index, cores);
    // bh_tile_panel drained the final pack and released both sources.
    cfg[64] = 0x00100010;
    cfg[72] = 4;
  }
#endif
};

using Product = ProductBlock<128, 32>;

}  // namespace sonic::blackhole
