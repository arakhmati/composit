#pragma once

#include "blackhole_pointwise.hpp"
#include "blackhole_vector.hpp"

namespace sonic::blackhole {

// Keep one tile of each channel vector in private L1 while streaming the
// team's rows. The intermediate tensors never leave the worker.
struct alignas(64) Channels {
  static constexpr unsigned capacity = 512;
  float values[capacity], means[capacity], divisors[capacity], gains[capacity], biases[capacity];

  template <Op activation, unsigned Tile, bool Normalize, bool Scale, bool Vector = false, bool Prepared = false, class IO>
  void run(IO& io, unsigned input, unsigned mean, unsigned denom, unsigned gain, unsigned bias, unsigned out,
           unsigned width, unsigned rows, unsigned index, unsigned workers, unsigned first = 0) {
    static_assert(Tile && Tile <= capacity && Tile % 16 == 0);
    static_assert(!Vector || Tile % 64 == 0);
    static_assert(!Normalize || Scale);
    static_assert(!Prepared || Normalize);
    static_assert(activation == Op::none || activation == Op::relu || activation == Op::silu || activation == Op::gelu);
    apply<activation, Normalize, Scale, Vector, Prepared>(io, input, mean, denom, gain, bias, out, width,
                                                       rows, index, workers, first, Tile);
  }

  // Share one firmware body across tile widths. GCC 14's host vectorizer
  // can remove association barriers and contract the gain and bias.
  template <Op activation, bool Normalize, bool Scale, bool Vector, bool Prepared, class IO>
  [[gnu::noipa, gnu::optimize("no-tree-vectorize")]]
  void apply(IO& io, unsigned input, unsigned mean, unsigned denom, unsigned gain, unsigned bias, unsigned out,
             unsigned width, unsigned rows, unsigned index, unsigned workers, unsigned first, unsigned tile) {
    // A tile spans one strip within a wide row or several complete
    // narrow rows. The planner ensures each chip has whole tiles.
    const unsigned strip = width < tile ? width : tile, height = tile / strip;
    const unsigned columns = width / strip, col = index % columns * strip;
    const auto [begin, end] = Elementwise::partition(rows / height, index / columns, workers / columns, 1);
    if (begin == end) return;
    const unsigned bytes = tile * sizeof(float);
    auto load = [&](unsigned address, float* vector) {
      io.read(address + col * sizeof(float), vector, strip * sizeof(float));
    };
    bool scaled = false;
    if constexpr (Normalize) {
      load(mean, means);
      load(denom, divisors);
      // Only very large divisors need range reduction on the numerator
      // too. Otherwise cache reciprocals without folding in the gain.
      if constexpr (!Prepared) {
        for (unsigned j = 0; j < strip; ++j) scaled |= __builtin_fabsf(divisors[j]) >= 0x1p125f;
        if (!scaled)
          for (unsigned j = 0; j < strip; ++j) divisors[j] = Elementwise::divide(1.0f, divisors[j]);
      }
    }
    if constexpr (Scale) load(gain, gains);
    load(bias, biases);
    for (unsigned j = strip; j < tile; ++j) {
      if constexpr (Normalize) {
        means[j] = means[j - strip];
        divisors[j] = divisors[j - strip];
      }
      if constexpr (Scale) gains[j] = gains[j - strip];
      biases[j] = biases[j - strip];
    }
    for (unsigned block = begin; block < end; ++block) {
      const unsigned address = ((first + block * height) * width + col) * sizeof(float);
      io.read(input + address, values, bytes);
      if (Vector && !scaled) {
        constexpr bool relu = activation == Op::relu;
        if constexpr (vector_nonlinear(activation, Scale, Normalize)) {
          if constexpr (Scale) bh_affine_silu(values, gains, biases, tile);
          else bh_add_gelu(values, biases, tile);
        } else if constexpr (Normalize) {
          (relu ? bh_normalize_affine_relu : bh_normalize_affine)(values, means, divisors, gains, biases, tile);
        } else if constexpr (Scale) {
          (relu ? bh_affine_relu : bh_affine)(values, gains, biases, tile);
        } else {
          (relu ? bh_add_relu : bh_add)(values, biases, tile);
        }
        if constexpr (activation != Op::none && !relu && !vector_nonlinear(activation, Scale, Normalize))
          for (unsigned j = 0; j < tile; ++j) values[j] = Elementwise::unary(activation, values[j]);
      } else {
        for (unsigned j = 0; j < tile; ++j) {
          float x = values[j];
          if constexpr (Normalize) {
            x = __builtin_assoc_barrier(x - means[j]);
            x = __builtin_assoc_barrier(scaled ? Elementwise::divide(x, divisors[j]) : x * divisors[j]);
          }
          if constexpr (Scale) x = __builtin_assoc_barrier(x * gains[j]);
          values[j] = Elementwise::unary(activation, __builtin_assoc_barrier(x + biases[j]));
        }
      }
      io.write(out + address, values, bytes);
    }
  }
};

}  // namespace sonic::blackhole
