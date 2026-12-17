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

inline float exp(float x) { return std::exp(x); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
inline float gelu(float x) { return x * (0.5f * (1.0f + std::erf(x / std::sqrt(2.0f)))); }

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
