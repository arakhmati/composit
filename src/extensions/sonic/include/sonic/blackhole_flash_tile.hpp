#pragma once

#include "blackhole_online.hpp"
#include "blackhole_tile.hpp"

namespace sonic::blackhole {

// Common FlashAttention inner loop for ordinary Q/K/V and the V4 shared-KV
// cache. One score block remains in L1 while all corresponding V panels run.
struct alignas(64) FlashTile {
  // Only the score packet travels to peers. The product stays private
  // to the worker responsible for its slice of the output columns.
  struct alignas(64) Packet {
    float scores[8][16], correction[8], inverse[8];
  } packet;
  float product[8][16];

  template <class IO, bool Causal = false>
  void logits(IO& io, const float* q, const float* k, unsigned depth_tiles,
              OnlineSoftmax* state, unsigned first, unsigned rows, unsigned start,
              unsigned count, float scale) {
    auto& scores = packet.scores;
    bh_tile(q, k, scores[0], depth_tiles);
    for (unsigned i = 0; i < 8; ++i) {
      unsigned visible = i < rows ? count : 0;
      if constexpr (Causal) {
        if (first + i < start) visible = 0;
        else if (first + i - start < visible) visible = first + i - start + 1;
      }
      for (unsigned j = 0; j < visible; ++j)
        scores[i][j] = scores[i][j] * scale + io.mask(first + i, start + j);
      if (i < rows) packet.correction[i] = state[i].update(scores[i], visible);
      for (unsigned j = visible; j < 16; ++j) scores[i][j] = 0;
    }
  }

  template <unsigned Stride>
  void values(const float* v, float (*out)[Stride], unsigned rows, unsigned col,
              unsigned width, bool first) {
    bh_tile(packet.scores[0], v, product[0], 1);
    for (unsigned i = 0; i < rows; ++i) {
      for (unsigned j = 0; j < width; ++j) {
        float& acc = out[i][col + j];
        acc = first ? product[i][j] : acc * packet.correction[i] + product[i][j];
      }
    }
  }
};

}  // namespace sonic::blackhole
