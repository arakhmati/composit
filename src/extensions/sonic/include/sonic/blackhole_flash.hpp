#pragma once

#include "blackhole_flash_tile.hpp"

namespace sonic::blackhole {

// One head of row-major Q[Rows,Depth], K[Keys,Depth], V[Keys,ValueDepth].
// Transposed means K is already [Depth,Keys]. Only an 8x16 score block
// lives in L1. Storage depends on the head widths, never on sequence length.
template <unsigned Rows, unsigned Keys, unsigned Depth, unsigned ValueDepth,
          bool Transposed = false, bool Causal = false>
struct alignas(64) Flash {
  static_assert(Rows && Keys && Depth && ValueDepth);
  static constexpr unsigned depth_tiles = (Depth + 15) / 16;
  static constexpr unsigned value_tiles = (ValueDepth + 15) / 16;
  float query[depth_tiles][8][16], rhs[depth_tiles][16][16];
  float numerator[8][value_tiles * 16];
  FlashTile tile;
  float row[depth_tiles * 16];
  OnlineSoftmax state[8];

  static constexpr unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }

  template <class IO>
  void queries(IO& io, unsigned address, unsigned rows) {
    for (unsigned i = 0; i < 8; ++i) {
      if (i < rows) {
        io.read(address + i * Depth * sizeof(float), row, Depth * sizeof(float));
        state[i].reset();
      }
      for (unsigned j = 0; j < depth_tiles * 16; ++j)
        query[j / 16][i][j % 16] = i < rows && j < Depth ? row[j] : 0;
    }
  }

  template <class IO>
  void keys(IO& io, unsigned address, unsigned start, unsigned count) {
    if constexpr (Transposed) {
      for (unsigned j = 0; j < depth_tiles * 16; ++j) {
        float* dst = rhs[j / 16][j % 16];
        if (j < Depth) io.read(address + (j * Keys + start) * sizeof(float), dst, count * sizeof(float));
        for (unsigned i = j < Depth ? count : 0; i < 16; ++i) dst[i] = 0;
      }
    } else {
      for (unsigned i = 0; i < 16; ++i) {
        if (i < count) io.read(address + (start + i) * Depth * sizeof(float), row, Depth * sizeof(float));
        for (unsigned j = 0; j < depth_tiles * 16; ++j)
          rhs[j / 16][j % 16][i] = i < count && j < Depth ? row[j] : 0;
      }
    }
  }

  template <class IO>
  void run(IO& io, unsigned q, unsigned k, unsigned v, unsigned out, float scale,
           unsigned index = 0, unsigned cores = 1, unsigned begin = 0, unsigned limit = Rows) {
    // Global row coordinates preserve the causal cutoff and bias matrix
    // when the head is partitioned into query bands across chips.
    for (unsigned first = begin + index * 8; first < limit; first += cores * 8) {
      const unsigned rows = min(8, limit - first);
      queries(io, q + first * Depth * sizeof(float), rows);
      // Upper-left causal alignment. Do not fetch wholly masked future blocks.
      const unsigned end = Causal ? min(Keys, first + rows) : Keys;
      for (unsigned start = 0; start < end; start += 16) {
        const unsigned count = min(16, end - start);
        keys(io, k, start, count);
        tile.logits<IO, Causal>(io, query[0][0], rhs[0][0], depth_tiles, state, first, rows, start, count, scale);

        // Reuse the key tile for each V panel. The weights remain relative
        // to the updated maximum. Normalize only after consuming all blocks.
        for (unsigned col = 0; col < ValueDepth; col += 16) {
          const unsigned width = min(16, ValueDepth - col);
          for (unsigned i = 0; i < 16; ++i) {
            float* dst = rhs[0][i];
            if (i < count)
              io.read(v + ((start + i) * ValueDepth + col) * sizeof(float), dst, width * sizeof(float));
            for (unsigned j = i < count ? width : 0; j < 16; ++j) dst[j] = 0;
          }
          tile.values(rhs[0][0], numerator, rows, col, width, start == 0);
        }
        io.mma(depth_tiles + value_tiles);
      }
      for (unsigned i = 0; i < rows; ++i) {
        const float inverse = state[i].inverse();
        for (unsigned j = 0; j < ValueDepth; ++j) numerator[i][j] *= inverse;
        io.write(out + (first + i) * ValueDepth * sizeof(float), numerator[i], ValueDepth * sizeof(float));
      }
    }
  }
};

}  // namespace sonic::blackhole
