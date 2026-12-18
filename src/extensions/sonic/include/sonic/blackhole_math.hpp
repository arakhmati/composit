#pragma once

// Freestanding Blackhole BRISC math. The core has no floating-point divide
// or square root. Float-to-int casts also cannot request truncation.
namespace sonic::blackhole {

// Newton iterations seeded by reflecting the biased IEEE exponent. Inputs
// to both inverses are positive normal floats from norms and gate sums.
inline float reciprocal(float x) {
  float y = __builtin_bit_cast(float, 0x7ef311c3u - __builtin_bit_cast(unsigned, x));
  for (int i = 0; i < 4; ++i) y *= 2.0f - x * y;
  return y;
}

inline float rsqrt(float x) {
  float y = __builtin_bit_cast(float, 0x5f375a86u - (__builtin_bit_cast(unsigned, x) >> 1));
  for (int i = 0; i < 3; ++i) y *= 1.5f - 0.5f * ((x * y) * y);
  return y;
}

inline float exp(float x) {
  if (x < -87.336545f) return 0.0f;  // BRISC flushes subnormals to zero.
  if (x > 88.72283f) return __builtin_inff();

  // Split x = n ln(2) + r. At 1.5 * 2^23 the spacing of FP32 values is
  // exactly one, so the low bits of rounded also encode the integer n.
  constexpr float bias = 0x1.8p23f;
  const float rounded = x * 1.44269504f + bias;
  const float n = rounded - bias;
  const float r = (x - n * 0.693145751953125f) - n * 1.42860677e-6f;
  const unsigned exponent = __builtin_bit_cast(unsigned, rounded) - __builtin_bit_cast(unsigned, bias) + 127u;
  float p = 1.0f / 720.0f;
  p = 1.0f / 120.0f + r * p;
  p = 1.0f / 24.0f + r * p;
  p = 1.0f / 6.0f + r * p;
  p = 1.0f + r * (1.0f + r * (0.5f + r * p));
  if (exponent == 255) return (p * 2.0f) * 0x1p127f;
  return p * __builtin_bit_cast(float, exponent << 23);
}

inline float sigmoid(float x) {
  const float y = exp(-__builtin_fabsf(x));
  const float scale = reciprocal(1.0f + y);
  return x < 0.0f ? y * scale : scale;
}

inline float sqrt_softplus(float x) {
  if (x < -16.0f) return exp(0.5f * x);
  // softplus = max(x, 0) + log(1 + y). Expand log(1 + y) as
  // 2 atanh(y / (2 + y)), whose argument is bounded by 1/3.
  const float y = exp(-__builtin_fabsf(x));
  const float u = y * reciprocal(2.0f + y);
  const float z = u * u;
  float p = 1.0f / 13.0f;
  p = 1.0f / 11.0f + z * p;
  p = 1.0f / 9.0f + z * p;
  p = 1.0f / 7.0f + z * p;
  p = 1.0f / 5.0f + z * p;
  p = 1.0f / 3.0f + z * p;
  const float softplus = (x > 0.0f ? x : 0.0f) + 2.0f * u * (1.0f + z * p);
  return softplus * rsqrt(softplus);
}

}  // namespace sonic::blackhole
