#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#ifdef __SSE__
#include <xmmintrin.h>
#endif

namespace sonic::blackhole::bfp {
using std::size_t;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;

// Round an unsigned significand to nearest, resolving half-way cases
// with the low bit of the retained part. Used for both BF16 and BFP8_B.
template <unsigned Shift>
constexpr uint32_t rounded(uint32_t value) {
  const uint32_t retained = value >> Shift;
  const uint32_t half = 1u << (Shift - 1);
  const uint32_t discarded = value & ((1u << Shift) - 1);
  return retained + (discarded > half || (discarded == half && (retained & 1)));
}

constexpr uint16_t bf16(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  // TT Metal's BF16 conversion canonicalizes NaNs, including signaling NaNs.
  return (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : rounded<16>(bits);
}

constexpr uint8_t exponent(uint32_t bits) { return (bits >> 23) & 255u; }

// BFP8_B uses a shared FP32 exponent across sixteen output channels.
// Discard the alignment bits *before* rounding the 24-bit significand.
// A carry saturates the magnitude instead of renormalizing the row.
constexpr uint8_t encode(uint32_t bits, uint8_t shared) {
  const auto exp = exponent(bits);
  const unsigned shift = shared - exp;
  if (!exp || shift >= 24) return 0;
  const auto significand = (bits & 0x7fffffu) | 0x800000u;
  const auto magnitude = std::min(127u, rounded<17>(significand >> shift));
  return magnitude ? magnitude | ((bits >> 24) & 128u) : 0;
}

constexpr float decode(uint8_t code, uint8_t shared) {
  const uint32_t magnitude = code & 127u;
  if (!magnitude) return 0.0f;
  const unsigned shift = 7 - std::bit_width(magnitude);
  if (shift > shared) return 0.0f;
  const uint32_t sign = uint32_t(code & 128u) << 24;
  const uint32_t fraction = ((magnitude << shift) & 63u) << 17;
  return std::bit_cast<float>(sign | ((shared - shift) << 23) | fraction);
}

// The host streams directly between logical K×N (or OHWI) and device
// storage. One 16×16 face uses 16 exponents and 256 sign/magnitude bytes.
// All exponents for one unpack descriptor precede that group's codes.
struct Layout {
  size_t k, n, block_columns, slice_depth, group_tiles;
  bool ohwi;

  template <class Visit>
  constexpr void rows(Visit visit) const {
    const size_t width = (n + 15) / 16 * 16, depth = (k + 15) / 16 * 16;
    size_t base = 0;
    for (size_t block = 0; block < width; block += block_columns) {
      const size_t panels = std::min(block_columns, width - block) / 16;
      for (size_t start = 0; start < depth; start += slice_depth) {
        const size_t count = std::min(slice_depth, depth - start);
        // A streamed SrcA group spans at most four output panels. Its
        // final slice or final panel group can be shorter than the rest.
        const size_t group_rows = group_tiles ? 16 * group_tiles : 4 * count;
        const size_t total = panels * count;
        for (size_t first = 0; first < total; first += group_rows) {
          const size_t length = std::min(group_rows, total - first);
          for (size_t i = 0; i < length; ++i) {
            const size_t row = start + (first + i) % count;
            const size_t column = block + 16 * ((first + i) / count);
            visit(row, column, base + i, base + length + i * 16);
          }
          base += length * 17;
        }
      }
    }
  }

  constexpr size_t index(size_t row, size_t column) const {
    return ohwi ? column * k + row : row * n + column;
  }

  constexpr void pack(const float* input, uint8_t* packed) const {
    rows([&](size_t row, size_t column, size_t exp, size_t codes) {
      uint32_t values[16]{};
      uint8_t shared = 0;
      if (row < k) {
        for (size_t i = 0; i < 16 && column + i < n; ++i) {
          values[i] = std::bit_cast<uint32_t>(input[index(row, column + i)]);
          shared = std::max(shared, exponent(values[i]));
        }
      }
      packed[exp] = shared;
      for (size_t i = 0; i < 16; ++i) packed[codes + i] = encode(values[i], shared);
    });
  }

  constexpr void unpack(const uint8_t* packed, float* output) const {
    rows([&](size_t row, size_t column, size_t exp, size_t codes) {
      if (row >= k) return;
      for (size_t i = 0; i < 16 && column + i < n; ++i)
        output[index(row, column + i)] = decode(packed[codes + i], packed[exp]);
    });
  }
};

// Match the FP32 vector sqrt used when TTNN prepares frozen parameters
// on x86. Refine the estimate of the root and its reciprocal together,
// then correct the residual. Round each product separately: contracting
// a multiply and subtract can change a tie in the BFP8_B mantissa.
inline float normalization_root(float x) {
#ifdef __SSE__
  if (x >= std::numeric_limits<float>::min() && x < std::numeric_limits<float>::max() / 2) {
    auto mul = [](float a, float b) {
      volatile float result = a * b;
      return result;
    };
    const float inverse = _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x)));
    const float root = mul(x, inverse), half = 0.5f * inverse;
    const float error = 0.5f - mul(half, root);
    const float refined = root + mul(root, error);
    const float correction = half + mul(half, error);
    return refined + mul(x - mul(refined, refined), correction);
  }
#endif
  return std::sqrt(x);
}

// Fold private frozen normalization into the OHWI filter before BFP
// quantization. The hardware bias descriptor has one exponent per 16
// channels, with the prefix padded to a complete 16-byte unit.
inline void fold(const float* weight, const float* mean, const float* var, const float* gamma,
                 const float* beta, float epsilon, size_t n, size_t k, size_t columns,
                 float* scaled, uint8_t* bias) {
  for (size_t base = 0; base < n; base += columns) {
    const auto nc = std::min(n - base, columns);
    for (size_t i = 0; i < 16; ++i) bias[i] = 0;
    for (size_t col = 0; col < nc; col += 16) {
      uint32_t bits[16];
      uint8_t shared = 0;
      for (unsigned j = 0; j < 16; ++j) {
        const auto ch = base + col + j;
        const float gain = gamma[ch] / normalization_root(var[ch] + epsilon);
        for (size_t x = ch * k; x < (ch + 1) * k; ++x) scaled[x] = weight[x] * gain;
        const float offset = mean[ch] * gain;
        bits[j] = std::bit_cast<uint32_t>(beta[ch] - offset);
        shared = std::max(shared, exponent(bits[j]));
      }
      bias[col / 16] = shared;
      for (unsigned j = 0; j < 16; ++j) bias[16 + col + j] = encode(bits[j], shared);
    }
    bias += nc + 16;
  }
}
}  // namespace sonic::blackhole::bfp
