#pragma once

#include "blackhole_pointwise.hpp"

namespace sonic::blackhole {

// Match Elementwise::reduce's runtime Newton iterations. Constant folding
// the width can drop FMA contraction and change the mean by one ulp.
[[gnu::noipa]] inline float layer_norm_factor(unsigned width) {
  return reciprocal(static_cast<float>(width));
}

// Own a complete row in the ordinary elementwise buffer. Keep the reductions
// in input order and round at the same boundaries as the separate kernels.
template <unsigned Width, class IO>
void layer_norm(Elementwise& work, IO& io, unsigned x, unsigned eps, unsigned out,
                unsigned rows, unsigned index, unsigned workers) {
  static_assert(Width > 0 && Width <= 2 * Elementwise::block);
  const auto [begin, end] = Elementwise::partition(rows, index, workers, 1);
  float* row = work.scratch;
  io.read(eps, row, sizeof(float));
  const float epsilon = row[0];
  const float factor = layer_norm_factor(Width);
  for (unsigned r = begin; r < end; ++r) {
    const unsigned offset = r * Width * sizeof(float);
    io.read(x + offset, row, Width * sizeof(float));
    float sum = 0;
    for (unsigned j = 0; j < Width; ++j) sum += row[j];
    const float mean = __builtin_assoc_barrier(sum * factor);
    float squares = 0;
    for (unsigned j = 0; j < Width; ++j) {
      row[j] -= mean;
      squares += __builtin_assoc_barrier(row[j] * row[j]);
    }
    const float variance = __builtin_assoc_barrier(squares * factor);
    const float denom = Elementwise::unary(Op::sqrt, variance + epsilon);
    // A finite FP32 square root cannot reach divide's 2^125 rescaling
    // threshold. Run its reciprocal iterations just once for this row.
    const float inverse = Elementwise::divide(1.0f, denom);
    for (unsigned j = 0; j < Width; ++j) row[j] *= inverse;
    io.write(out + offset, row, Width * sizeof(float));
  }
}

}  // namespace sonic::blackhole
