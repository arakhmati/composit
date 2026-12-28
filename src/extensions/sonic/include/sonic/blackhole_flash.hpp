#pragma once

#include "blackhole_flash_tile.hpp"
#include "blackhole_grid.hpp"

namespace sonic::blackhole {

// One head of row-major Q[Rows,Depth], K[Keys,Depth], V[Keys,ValueDepth].
// Transposed means K is already [Depth,Keys]. One or two 8x16 score blocks
// live in L1. Storage depends on the head widths, never on sequence length.
template <unsigned Rows, unsigned Keys, unsigned Depth, unsigned ValueDepth,
          bool Transposed = false, bool Causal = false, unsigned ValueWorkers = 0>
struct alignas(64) Flash {
  static_assert(Rows && Keys && Depth && ValueDepth);
  static constexpr unsigned depth_tiles = (Depth + 15) / 16;
  static constexpr unsigned value_tiles = (ValueDepth + 15) / 16;
  float query[depth_tiles][8][16], rhs[depth_tiles][16][16];
  float numerator[8][value_tiles * 16];
  FlashTile tiles[ValueWorkers ? 2 : 1];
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
  void values(IO& io, FlashTile& tile, unsigned v, unsigned rows, unsigned start,
              unsigned count, unsigned from, unsigned to) {
    for (unsigned col = from; col < to; col += 16) {
      const unsigned width = min(16, ValueDepth - col);
      for (unsigned i = 0; i < 16; ++i) {
        float* dst = rhs[0][i];
        if (i < count)
          io.read(v + ((start + i) * ValueDepth + col) * sizeof(float), dst, width * sizeof(float));
        for (unsigned j = i < count ? width : 0; j < 16; ++j) dst[j] = 0;
      }
      tile.values(rhs[0][0], numerator, rows, col, width, start == 0);
    }
  }

  // One producer owns each eight-row online softmax. Peers accumulate
  // disjoint V columns in the same K order as the single-worker kernel.
  // Alternate two packets so consumers can read the previous block while
  // the producer computes the next one. Even unused workers rendezvous.
  template <class IO>
  void run_team(IO& io, unsigned q, unsigned k, unsigned v, unsigned out, float scale,
                grid::Grid& grid, unsigned begin, unsigned limit) {
    static_assert(ValueWorkers && ValueDepth % 16 == 0 && !Causal);
    constexpr unsigned team = 1 + ValueWorkers, blocks = (Keys + 15) / 16;
    const unsigned strip = grid.index / team, lane = grid.index % team;
    const unsigned first = begin + strip * 8;
    const bool active = first < limit;
    const unsigned from = lane ? (lane - 1) * value_tiles / ValueWorkers * 16 : 0;
    const unsigned to = lane * value_tiles / ValueWorkers * 16;
    if (active && !lane) queries(io, q + first * Depth * 4, 8);
    for (unsigned step = 0; step <= blocks; ++step) {
      if (active && !lane && step < blocks) {
        auto& tile = tiles[step % 2];
        const unsigned start = step * 16, count = min(16, Keys - start);
        keys(io, k, start, count);
        tile.logits(io, query[0][0], rhs[0][0], depth_tiles, state, first, 8, start, count, scale);
        for (unsigned r = 0; r < 8; ++r)
          tile.packet.inverse[r] = step + 1 == blocks ? state[r].inverse() : 0;
        io.mma(depth_tiles);
      } else if (active && lane && step) {
        auto& tile = tiles[(step - 1) % 2];
        const auto addr = reinterpret_cast<__UINTPTR_TYPE__>(&tile.packet);
        noc::transfer<false>(grid::coord(strip * team), addr, addr, sizeof(tile.packet));
        const unsigned start = (step - 1) * 16;
        values(io, tile, v, 8, start, min(16, Keys - start), from, to);
        io.mma((to - from) / 16);
      }
      if (step < blocks) grid.barrier();
    }
    if (active && lane) {
      const auto& packet = tiles[(blocks - 1) % 2].packet;
      for (unsigned r = 0; r < 8; ++r) {
        for (unsigned j = from; j < to; ++j) numerator[r][j] *= packet.inverse[r];
        io.write(out + ((first + r) * ValueDepth + from) * 4, numerator[r] + from, (to - from) * 4);
      }
    }
  }

  template <class IO>
  void run(IO& io, unsigned q, unsigned k, unsigned v, unsigned out, float scale,
           unsigned index = 0, unsigned cores = 1, unsigned begin = 0, unsigned limit = Rows) {
    auto& tile = tiles[0];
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
        tile.template logits<IO, Causal>(io, query[0][0], rhs[0][0], depth_tiles, state, first, rows, start, count, scale);

        // Reuse the key tile for each V panel. The weights remain relative
        // to the updated maximum. Normalize only after consuming all blocks.
        values(io, tile, v, rows, start, count, 0, ValueDepth);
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
