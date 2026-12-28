#pragma once

namespace sonic::blackhole {

// V4-Pro layer 0 uses the compressor's YaRN frequencies for both the
// sliding window and compressed entries. Rotate adjacent pairs in the
// final 64 channels. K and V share a vector, so the output uses inverse RoPE.
struct Rotary {
  struct Pair {
    float c, s;
  };
  Pair rotation[32];

  explicit Rotary(unsigned position) {
    // A table of rotations by powers of two lets BRISC compose the exact
    // FP32 position * frequency argument without trigonometric instructions.
    // For positions 1..2^20-1 the unbiased exponents range from -21 to 19.
    // Including the 23 fractional bits gives powers 2^-44 through 2^19.
    static constexpr auto table = [] consteval {
      struct Table {
        float frequency[32];
        Pair powers[64];
      } result{};
      constexpr double theta = 160000, original = 65536, factor = 16;
      auto correction = [](double beta) {
        return 32 * __builtin_log(original / (beta * 6.283185307179586)) / __builtin_log(theta);
      };
      const double low = __builtin_floor(correction(32)), high = __builtin_ceil(correction(1));
      for (int i = 0; i < 32; ++i) {
        const double ramp = i <= low ? 0 : i >= high ? 1 : (i - low) / (high - low);
        result.frequency[i] = float(__builtin_pow(theta, -i / 32.0) * (1 - ramp + ramp / factor));
      }
      for (int i = 0; i < 64; ++i) {
        const double angle = __builtin_ldexp(1.0, i - 44);
        result.powers[i] = {float(__builtin_cos(angle)), float(__builtin_sin(angle))};
      }
      return result;
    }();

    for (unsigned i = 0; i < 32; ++i) {
      Pair r{1, 0};
      if (position) {
        const unsigned bits = __builtin_bit_cast(unsigned, float(position) * table.frequency[i]);
        unsigned power = (bits >> 23) - (127 - 21);
        for (unsigned mask = (bits & 0x7fffff) | 0x800000; mask; mask >>= 1, ++power) {
          if (!(mask & 1)) continue;
          const auto [c, s] = table.powers[power];
          r = {r.c * c - r.s * s, r.s * c + r.c * s};
        }
      }
      rotation[i] = r;
    }
  }

  void apply(float* vector, bool inverse = false) const {
    float* tail = vector + 512 - 64;
    for (const auto [c, s] : rotation) {
      const float x = tail[0], y = tail[1], sine = inverse ? -s : s;
      tail[0] = c * x - sine * y;
      tail[1] = c * y + sine * x;
      tail += 2;
    }
  }
};

}  // namespace sonic::blackhole
