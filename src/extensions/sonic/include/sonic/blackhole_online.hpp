#pragma once

#include "blackhole_math.hpp"

namespace sonic::blackhole {

// Running softmax statistics shared by standalone reductions and tiled attention.
// A learned sink initializes {sink, 1}. An empty or entirely masked prefix
// has zero mass and contributes nothing, even to the first nonempty tile.
struct OnlineSoftmax {
  float maximum, mass;

  void reset() { maximum = -__builtin_inff(); mass = 0; }

  // Transform this block in place into unnormalized weights relative to
  // the new maximum. Rescale the previous numerator by the returned factor
  // before adding this block's weighted values.
  float update(float* scores, unsigned length) {
    float top = maximum;
    for (unsigned i = 0; i < length; ++i)
      if (scores[i] > top) top = scores[i];
    const float correction = mass == 0 ? 0 : top == maximum ? 1 : exp(maximum - top);
    maximum = top;
    mass *= correction;
    for (unsigned i = 0; i < length; ++i) {
      const float score = scores[i];
      // An FP compare to -infinity can generate unsupported FFLAGS CSR accesses on BRISC.
      const bool masked = __builtin_bit_cast(unsigned, score) == 0xff800000u;
      scores[i] = masked ? 0 : score == top ? 1 : exp(score - top);
      mass += scores[i];
    }
    return correction;
  }

  float inverse() const { return mass == 0 ? 0 : reciprocal(mass); }
};

}  // namespace sonic::blackhole
