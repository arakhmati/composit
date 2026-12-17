#pragma once

#include <immintrin.h>
#include <type_traits>
#include <utility>

namespace sonic::simd {

// Make register indices compile-time constants, including on a partial tile.
template <std::size_t... I>
[[gnu::always_inline]] inline void unroll_impl(auto&& fn, std::index_sequence<I...>) {
  (fn(std::integral_constant<std::size_t, I>{}), ...);
}

template <std::size_t Count>
[[gnu::always_inline]] inline void unroll(auto&& fn) {
  unroll_impl(fn, std::make_index_sequence<Count>{});
}

// Tensor rows and batch offsets need not be vector-aligned. Use the same
// load, accumulate and store operations for projection and filter tiles.
template <int Lanes>
struct fp32;

template <>
struct fp32<1> {
  using value = float;
  static value load(const float* p) { return *p; }
  static value fmadd(float x, value w, value sum) { return x * w + sum; }
  static value relu(value x) { return x < 0.0f ? 0.0f : x; }
  static void store(float* p, value x) { *p = x; }
};

template <>
struct fp32<8> {
  using value = __m256;
  static value load(const float* p) { return _mm256_loadu_ps(p); }
  static value fmadd(float x, value w, value sum) { return _mm256_fmadd_ps(_mm256_set1_ps(x), w, sum); }
  static value relu(value x) { return _mm256_max_ps(_mm256_setzero_ps(), x); }
  static void store(float* p, value x) { _mm256_storeu_ps(p, x); }
};

#ifdef __AVX512F__
template <>
struct fp32<16> {
  using value = __m512;
  static value load(const float* p) { return _mm512_loadu_ps(p); }
  static value fmadd(float x, value w, value sum) { return _mm512_fmadd_ps(_mm512_set1_ps(x), w, sum); }
  static value relu(value x) { return _mm512_max_ps(_mm512_setzero_ps(), x); }
  static void store(float* p, value x) { _mm512_storeu_ps(p, x); }
};
inline constexpr int max_lanes = 16;
#else
inline constexpr int max_lanes = 8;
#endif

}  // namespace sonic::simd
