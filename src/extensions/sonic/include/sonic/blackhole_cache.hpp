#pragma once

#include "blackhole_mhc.hpp"
#include "blackhole_online.hpp"
#ifdef __riscv
#include "blackhole_flash_tile.hpp"
#endif
#include "blackhole_rope.hpp"

namespace sonic::blackhole::cache {
// Each chip maintains the same shared-KV history for its own query heads.
// Slot contents are valid only up to the request's current position.
constexpr unsigned window = 128, width = 512, row_bytes = width * sizeof(float);
constexpr unsigned max_length = 1u << 20, max_requests = 32;
constexpr unsigned base = 0xd0000000, bank = 2;

struct Pool {
  float maximum[width], mass[width], weighted[width];
};
struct Slot {
  float ring[window][width];
  float compressed[max_length / window][width];
  Pool pool;
};
constexpr unsigned ring = __builtin_offsetof(Slot, ring);
constexpr unsigned compressed = __builtin_offsetof(Slot, compressed);
constexpr unsigned pool = __builtin_offsetof(Slot, pool);

struct Compressor {
  float value[width], gate[width];
  Pool state;

  // Non-overlapping HCA groups use a separate softmax for each channel.
  // Maintain its sufficient statistics so no unfinished projections need
  // to be replayed when a prompt chunk ends in the middle of a group.
  template <class Storage>
  void append(Storage& storage, unsigned position, const float* bias) {
    const unsigned offset = position % window;
    if (offset) storage.read(pool, &state, sizeof(state));
    for (unsigned j = 0; j < width; ++j) {
      const float score = gate[j] + bias[j];
      if (!offset) {
        state.maximum[j] = score;
        state.mass[j] = 1;
        state.weighted[j] = value[j];
      } else {
        OnlineSoftmax stats{state.maximum[j], state.mass[j]};
        float current = score;
        const float previous = stats.update(&current, 1);
        state.maximum[j] = stats.maximum;
        state.mass[j] = stats.mass;
        state.weighted[j] = state.weighted[j] * previous + current * value[j];
      }
    }
    if (offset + 1 != window) storage.write(pool, &state, sizeof(state));
  }

  void finish(float* result, const float* gain, unsigned position) const {
    for (unsigned j = 0; j < width; ++j) result[j] = state.weighted[j] * reciprocal(state.mass[j]);
    normalize(result, width, gain);
    Rotary(position + 1 - window).apply(result);
  }
};

// The ring and compressed history share one online reduction per head.
// FlashAttention streams each block of 16 shared KV rows into L1 once for
// all local heads. Include the learned sink as an initial zero-valued key.
template <unsigned Heads>
struct Attention {
  static constexpr unsigned chunk = 16;
  static constexpr float scale = 0.04419417382415922f;  // 1 / sqrt(512)
  alignas(64) float keys[chunk][width], output[Heads][width];
  OnlineSoftmax stats[Heads];

#ifdef __riscv
  static_assert(Heads % 8 == 0 && width % 16 == 0);
  // Q and K^T are K-major panels of 8x16 and 16x16 tiles. For P @ V,
  // the same KV row supplies a value, packed into 16-column strips.
  alignas(64) float queries[Heads / 8][width * 8], transposed[width * chunk];
  alignas(64) float values[width / 16][chunk * 16];
  FlashTile block;

  // Causality is enforced by the cache writer before this scan.
  static constexpr float mask(unsigned, unsigned) { return 0; }

  void tile(unsigned size) {
    for (unsigned i = 0; i < chunk; ++i) {
      for (unsigned j = 0; j < width; ++j) {
        const float x = i < size ? keys[i][j] : 0;
        transposed[j * chunk + i] = x;
        values[j / 16][i * 16 + j % 16] = x;
      }
    }
    for (unsigned base = 0; base < Heads; base += 8) {
      block.logits(*this, queries[base / 8], transposed, width / 16, stats + base, base, 8, 0, size, scale);
      for (unsigned d = 0; d < width; d += 16)
        block.values(values[d / 16], output + base, 8, d, 16, false);
    }
  }
#endif

  template <class Storage>
  void accumulate(Storage& storage, unsigned address, unsigned length, const float* query) {
    while (length) {
      const unsigned size = length < chunk ? length : chunk;
      storage.read(address, keys, size * row_bytes);
#ifdef __riscv
      tile(size);
      storage.mma((Heads / 8) * (width / 16) * 2);
#else
      // The native cache test replaces the two Tensix products with FP32.
      for (unsigned h = 0; h < Heads; ++h) {
        const float* q = query + h * width;
        float scores[chunk];
        for (unsigned i = 0; i < size; ++i) {
          float dot = 0;
          for (unsigned j = 0; j < width; ++j) dot += q[j] * keys[i][j];
          scores[i] = dot * scale;
        }
        const float correction = stats[h].update(scores, size);
        for (auto& x : output[h]) x *= correction;
        for (unsigned i = 0; i < size; ++i)
          for (unsigned j = 0; j < width; ++j) output[h][j] += scores[i] * keys[i][j];
      }
#endif
      address += size * row_bytes;
      length -= size;
    }
  }

  template <class Storage>
  void run(Storage& storage, unsigned position, float* query, const float* sinks) {
    const Rotary rotation(position);
    for (unsigned h = 0; h < Heads; ++h) {
      float* q = query + h * width;
      normalize(q, width);
      rotation.apply(q);
#ifdef __riscv
      for (unsigned j = 0; j < width; ++j)
        queries[h / 8][(j / 16 * 8 + h % 8) * 16 + j % 16] = q[j];
#endif
      stats[h] = {sinks[h], 1};
      for (auto& x : output[h]) x = 0;
    }
    // RoPE is already baked into KV, so the physical ring can be scanned
    // in address order. The current entry replaced the expired one.
    const unsigned count = position + 1;
    accumulate(storage, ring, count < window ? count : window, query);
    accumulate(storage, compressed, count / window, query);
    for (unsigned h = 0; h < Heads; ++h) {
      float* q = query + h * width;
      const float inverse = stats[h].inverse();
      for (unsigned j = 0; j < width; ++j) q[j] = output[h][j] * inverse;
      rotation.apply(q, true);
    }
  }
};
}  // namespace sonic::blackhole::cache
