#pragma once

#include "pointwise.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>
#include <type_traits>

namespace sonic::softmax {

namespace detail {

// Retain all outer coordinates so a map can broadcast a mask across heads.
template <std::size_t Width, std::size_t... Extents, std::size_t... Strides>
constexpr auto coordinates(shape::shape_t<Extents...>, stride::stride_t<Strides...>,
                           std::size_t row, std::size_t column) {
  static_assert(std::array{Extents...}.back() % Width == 0);
  auto index = std::tuple{(row * Width / Strides % Extents)...};
  std::get<sizeof...(Extents) - 1>(index) += column;
  return index;
}

}  // namespace detail

template <std::size_t Rows, std::size_t Width, typename Source>
void compute(const Source& source, float* destination, std::size_t begin, std::size_t end) {
  using matrix = shape::shape_t<Rows, Width>;
  constexpr bool lazy = !std::is_convertible_v<const Source&, const float*>;
  const auto input = [&] {
    if constexpr (lazy) {
      static_assert(Source::shape_t::volume == Rows * Width);
      return source();
    } else {
      return lazy_computation::as_lazy_computation<float, matrix>(static_cast<const float*>(source))();
    }
  }();
  auto output = lazy_computation::as_lazy_computation<float, matrix>(destination)();
  constexpr auto full = Width - Width % 8;
  for (auto row = begin; row < end; ++row) {
    auto* y = &output[row * Width];
    const float* x = y;
    if constexpr (!lazy) x = source + row * Width;

    // Evaluate a lazy producer once during the maximum pass. Its values live
    // in the destination row until the exponential overwrites them.
    const auto read = [&](auto type, std::size_t i) {
      const auto offset = row * Width + i;
      if constexpr (lazy) {
        const auto index =
            detail::coordinates<Width>(typename Source::shape_t{}, typename Source::stride_t{}, row, i);
        const auto value = input.template load<decltype(type)>(index);
        output.template store<decltype(type)>(offset, value);
        return value;
      } else {
        return input.template load<decltype(type)>(offset);
      }
    };
    float maximum = -std::numeric_limits<float>::infinity();
    if constexpr (full) {
      auto peaks = _mm256_set1_ps(maximum);
      for (std::size_t i = 0; i < full; i += 8) peaks = _mm256_max_ps(peaks, read(tensor::vector8_float32{}, i));
      for (int lane = 0; lane < 8; ++lane) maximum = std::max(maximum, peaks[lane]);
    }
    for (auto i = full; i < Width; ++i) maximum = std::max(maximum, read(float{}, i));

    // Save the exponential in its final buffer. NaNs propagate through the sum
    // even when a later value displaced one during the vector maximum.
    double sum = 0;
    if constexpr (full) {
      auto low = _mm256_setzero_pd(), high = _mm256_setzero_pd();
      const auto shift = _mm256_set1_ps(maximum);
      for (std::size_t i = 0; i < full; i += 8) {
        const auto values = pointwise::exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), shift));
        _mm256_storeu_ps(y + i, values);
        low = _mm256_add_pd(low, _mm256_cvtps_pd(_mm256_castps256_ps128(values)));
        high = _mm256_add_pd(high, _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1)));
      }
      const auto partials = _mm256_add_pd(low, high);
      for (int lane = 0; lane < 4; ++lane) sum += partials[lane];
    }
    for (auto i = full; i < Width; ++i) {
      y[i] = pointwise::exp(x[i] - maximum);
      sum += y[i];
    }

    // Match the separate FP32 sum node's rounding before division.
    const float denominator = static_cast<float>(sum);
    for (std::size_t i = 0; i < full; i += 8)
      _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(y + i), _mm256_set1_ps(denominator)));
    for (auto i = full; i < Width; ++i) y[i] /= denominator;
  }
}

}  // namespace sonic::softmax
