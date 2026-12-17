#pragma once

#include "pointwise.hpp"

#include <memory>
#include <new>

namespace sonic::projection {

enum class activation { none, relu, gelu };

template <std::size_t K, std::size_t N>
struct weight_panel {
  static constexpr auto full = N - N % 8;
  // Leave registers for weights and broadcasts on AVX2. Cap panels at 256 KiB.
#ifdef __AVX512VL__
  static constexpr int vectors = K <= 2048 && full % 32 == 0 ? 4 : full % 16 == 0 ? 2 : 1;
#else
  static constexpr int vectors = full % 16 == 0 ? 2 : 1;
#endif
  __m256 values[K][vectors];
};

// Project contiguous rows into caller-owned storage. Each output tile stays
// local through the full dot product, bias addition and optional activation.
template <std::size_t Rows, std::size_t K, std::size_t N, bool AddBias, activation Act, bool Pack>
void project(const float* source, const float* weights, const float* bias, float* destination,
             weight_panel<K, N>* panel) {
  using lazy_computation::as_lazy_computation;
  using shape::shape_t;
  const auto input = as_lazy_computation<float, shape_t<Rows, K>>(source)();
  auto table = as_lazy_computation<float, shape_t<K, N>>(weights)();
  auto offsets = as_lazy_computation<float, shape_t<N>>(bias)();
  auto output = as_lazy_computation<float, shape_t<Rows, N>>(destination)();

  constexpr int Height = Rows % 4 == 0 ? 4 : Rows % 3 == 0 ? 3 : Rows % 2 == 0 ? 2 : 1;
  auto tiles = [&]<int Lanes, int Vectors>(std::size_t begin, std::size_t end) {
    // Odd row strides and broadcast batch offsets need not be AVX-aligned.
    auto load = [](auto& tensor, std::size_t index) {
      if constexpr (Lanes == 8) return _mm256_loadu_ps(&tensor[index]);
      else return tensor[index];
    };
    using Value = decltype(load(table, 0));
    for (std::size_t col = begin; col < end; col += Lanes * Vectors) {
      // Read strided columns once, then stream them contiguously for each row tile.
      if constexpr (Pack && Lanes == 8) {
        for (std::size_t k = 0; k < K; ++k)
          for (int j = 0; j < Vectors; ++j) panel->values[k][j] = load(table, k * N + col + j * Lanes);
      }
      for (std::size_t row = 0; row < Rows; row += Height) {
        Value sums[Height][Vectors] = {};
        for (std::size_t k = 0; k < K; ++k) {
          Value w[Vectors];
          for (int j = 0; j < Vectors; ++j) {
            if constexpr (Pack && Lanes == 8) w[j] = panel->values[k][j];
            else w[j] = load(table, k * N + col + j * Lanes);
          }
          for (int i = 0; i < Height; ++i) {
            const float x = input[(row + i) * K + k];
            for (int j = 0; j < Vectors; ++j) {
              if constexpr (Lanes == 8) sums[i][j] = _mm256_fmadd_ps(_mm256_set1_ps(x), w[j], sums[i][j]);
              else sums[i][j] += x * w[j];
            }
          }
        }
        for (int i = 0; i < Height; ++i) {
          for (int j = 0; j < Vectors; ++j) {
            const auto column = col + j * Lanes;
            const auto index = (row + i) * N + column;
            auto value = sums[i][j];
            if constexpr (AddBias) value += load(offsets, column);
            if constexpr (Lanes == 8) {
              if constexpr (Act == activation::gelu) {
                for (int lane = 0; lane < Lanes; ++lane) output[index + lane] = pointwise::gelu(value[lane]);
              } else {
                if constexpr (Act == activation::relu) value = _mm256_max_ps(_mm256_setzero_ps(), value);
                _mm256_storeu_ps(&output[index], value);
              }
            } else {
              if constexpr (Act == activation::relu) value = pointwise::relu(value);
              if constexpr (Act == activation::gelu) value = pointwise::gelu(value);
              output[index] = value;
            }
          }
        }
      }
    }
  };

  constexpr auto full = weight_panel<K, N>::full;
  if constexpr (full) tiles.template operator()<8, weight_panel<K, N>::vectors>(0, full);
  if constexpr (N % 8) tiles.template operator()<1, N % 8>(full, N);
}

}  // namespace sonic::projection
