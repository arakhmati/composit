#pragma once

#include "pointwise.hpp"

#include <algorithm>
#include <limits>

namespace sonic::softmax {

template <std::size_t Rows, std::size_t Width>
void compute(const float* source, float* destination, std::size_t begin, std::size_t end) {
  using matrix = shape::shape_t<Rows, Width>;
  auto input = lazy_computation::as_lazy_computation<float, matrix>(source)();
  auto output = lazy_computation::as_lazy_computation<float, matrix>(destination)();
  constexpr auto full = Width - Width % 8;
  for (auto row = begin; row < end; ++row) {
    auto* x = &input[row * Width];
    auto* y = &output[row * Width];
    float maximum = -std::numeric_limits<float>::infinity();
    if constexpr (full) {
      auto peaks = _mm256_set1_ps(maximum);
      for (std::size_t i = 0; i < full; i += 8) peaks = _mm256_max_ps(peaks, _mm256_loadu_ps(x + i));
      for (int lane = 0; lane < 8; ++lane) maximum = std::max(maximum, peaks[lane]);
    }
    for (auto i = full; i < Width; ++i) maximum = std::max(maximum, x[i]);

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
