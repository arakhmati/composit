#pragma once

#include "lazy_computation.hpp"

#include <array>
#include <cmath>
#include <functional>
#include <type_traits>

namespace sonic::pointwise {

// The transparent functors operate on both FP32 scalars and Sonic's AVX vectors.
inline constexpr std::plus<> add;
inline constexpr std::minus<> subtract;
inline constexpr std::multiplies<> multiply;
inline constexpr std::divides<> divide;

inline constexpr auto relu = [](auto x) {
  if constexpr (std::is_arithmetic_v<decltype(x)>) {
    return x < 0.0f ? 0.0f : x;
  } else {
    return _mm256_max_ps(_mm256_setzero_ps(), x);
  }
};

inline constexpr auto abs = [](auto x) {
  if constexpr (std::is_arithmetic_v<decltype(x)>) {
    return std::abs(x);
  } else {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
  }
};

inline constexpr auto sqrt = [](auto x) {
  if constexpr (std::is_arithmetic_v<decltype(x)>) {
    return std::sqrt(x);
  } else {
    return _mm256_sqrt_ps(x);
  }
};

namespace detail {

// Range reduction x = n log(2) + r leaves |r| <= log(2)/2. Splitting log(2)
// preserves the small residual even near the FP32 overflow threshold.
template <typename Vector>
inline Vector exp_reduced(Vector r) {
  // Degree-five least-squares fit to (exp(r) - 1 - r) / r^2 on the interval.
  auto p = 0.000198948103f * r + 0.00139295709f;
  p = p * r + 0.00833330409f;
  p = p * r + 0.0416665037f;
  p = p * r + 0.166666667f;
  p = p * r + 0.5f;
  return (p * r + 1.0f) * r + 1.0f;
}

// Approximate the standard normal upper tail on [0, 6] directly to avoid
// cancellation in 1 + erf(x / sqrt(2)) for negative x. Fit (6-t)^3 P/Q
// on 3001 uniformly spaced points with deg(P)=5, deg(Q)=6 and Q(0)=1.
// Starting at Q=1, minimize ((6-t)^3 P - Phi(-t) Q) * (t+0.05)/Q_prev
// by linear least squares for ten iterations to weight absolute GELU error.
// Centering P and Q at t = 2 reduces FP32 rounding error. Beyond 6 the
// omitted contribution t * Phi(-t) is less than 6e-9.
template <typename Vector>
inline Vector normal_tail(Vector t) {
  const auto z = t - 2.0f;
  auto p = -3.09096059e-7f * z + 6.20607231e-6f;
  p = p * z - 4.84072687e-5f;
  p = p * z + 1.89145862e-4f;
  p = p * z - 3.76360412e-4f;
  p = p * z + 3.09064447e-4f;
  auto q = 8.59446832e-4f * z + 4.19711274e-3f;
  q = q * z + 2.68472852e-2f;
  q = q * z + 7.05570553e-2f;
  q = q * z + 2.62457998e-1f;
  q = q * z + 3.52539988e-1f;
  q = q * z + 8.69450874e-1f;
  const auto u = 6.0f - t;
  return (p * (u * u * u)) / q;
}

}  // namespace detail

inline float exp(float x) { return std::exp(x); }

inline __m256 exp(__m256 x) {
  // Outside this interval exp rounds to zero or infinity. Keep NaNs in
  // the second operand of min/max so they propagate through the polynomial.
  x = _mm256_min_ps(_mm256_set1_ps(89.0f), _mm256_max_ps(_mm256_set1_ps(-104.0f), x));
  const auto n = _mm256_round_ps(x * 1.44269504f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  auto r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693147181f), x);
  r = _mm256_fmadd_ps(n, _mm256_set1_ps(1.90465430e-9f), r);
  const auto p = detail::exp_reduced(r);
#if defined(__AVX512F__) && defined(__AVX512VL__)
  return _mm256_scalef_ps(p, n);
#else
  // Split 2^n into two normal factors. Only the final product can underflow.
  auto power_of_two = [](__m256i e) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(e, _mm256_set1_epi32(127)), 23));
  };
  const auto exponent = _mm256_cvtps_epi32(n);
  const auto half = _mm256_srai_epi32(exponent, 1);
  return (p * power_of_two(half)) * power_of_two(_mm256_sub_epi32(exponent, half));
#endif
}

inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline __m256 silu(__m256 x) { return x / (1.0f + exp(-x)); }

inline float gelu(float x) { return x * (0.5f * (1.0f + std::erf(x / std::sqrt(2.0f)))); }

inline __m256 gelu(__m256 x) {
  const auto tail = detail::normal_tail(_mm256_min_ps(abs(x), _mm256_set1_ps(6.0f)));
  return x * _mm256_blendv_ps(1.0f - tail, tail, x);
}

#ifdef __AVX512F__
inline __m512 exp(__m512 x) {
  x = _mm512_min_ps(_mm512_set1_ps(89.0f), _mm512_max_ps(_mm512_set1_ps(-104.0f), x));
  const auto n = _mm512_roundscale_ps(x * 1.44269504f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  auto r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693147181f), x);
  r = _mm512_fmadd_ps(n, _mm512_set1_ps(1.90465430e-9f), r);
  return _mm512_scalef_ps(detail::exp_reduced(r), n);
}

inline __m512 silu(__m512 x) { return x / (1.0f + exp(-x)); }

inline __m512 gelu(__m512 x) {
  const auto tail = detail::normal_tail(_mm512_min_ps(_mm512_abs_ps(x), _mm512_set1_ps(6.0f)));
  const auto negative = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
  return x * _mm512_mask_blend_ps(negative, 1.0f - tail, tail);
}
#endif

namespace detail {

// The lowering pads missing leading axes with ones. Only broadcast leaves need
// a new stride. Keep tuple indices intact when descending into nested maps.
template <std::size_t... Out, std::size_t... In, std::size_t... Strides>
auto broadcast(shape::shape_t<Out...>, shape::shape_t<In...>, stride::stride_t<Strides...>, const auto& input) {
  static_assert(((In == Out || In == 1) && ...));
  return [input](auto type, const auto& index) {
    using Compute = decltype(type);
    if constexpr (((In == Out) && ...)) {
      return input.template load<Compute>(index);
    } else {
      using strides = stride::stride_t<(In == 1 ? 0 : Strides)...>;
      const auto offset = stride::compute_flat_index(strides{}, index);
      if constexpr (std::is_same_v<Compute, tensor::vector8_float32> && std::array{In...}.back() == 1) {
        return _mm256_set1_ps(input[offset]);
      } else {
        return input.template load<Compute>(offset);
      }
    }
  };
}

template <typename T, typename Shape, typename Function>
struct expression_t {
  const Function function;

  inline T operator[](const auto& index) const { return function(T{}, index); }

  template <typename Compute>
  inline auto load(const auto& index) const {
    return function(Compute{}, index);
  }
};

}  // namespace detail

template <typename Shape, typename Operation, typename... Inputs>
auto map(Operation op, const Inputs&... inputs) {
  using strides = decltype(stride::compute_stride(Shape{}));
  const auto compute = [op, inputs...] {
    const auto element = [op, ... views = detail::broadcast(Shape{}, typename Inputs::shape_t{},
                                                           typename Inputs::stride_t{}, inputs())](
                             auto type, const auto& index) { return op(views(type, index)...); };
    return detail::expression_t<float, Shape, decltype(element)>{element};
  };
  return lazy_computation::lazy_computation_t<float, const Shape, const strides, decltype(compute)>{compute};
}

}  // namespace sonic::pointwise
