#pragma once

#include "pointwise.hpp"
#include "simd.hpp"

#include <memory>
#include <new>

namespace sonic::projection {

enum class activation { none, relu, gelu };

template <std::size_t K, std::size_t N>
struct weight_panel {
  static constexpr auto full = N - N % 8;
  // Keep at most 32 columns per worker panel and 16 live accumulators.
  static constexpr int lanes = full % 32 == 0 ? simd::max_lanes : 8;
  static constexpr int vectors = full % 16 == 0 ? 2 : 1;
  typename simd::fp32<lanes>::value values[K][vectors];
};

// Project contiguous rows into caller-owned storage. Each output tile stays
// local through the full dot product, bias addition and optional activation.
template <std::size_t Rows, std::size_t K, std::size_t N, bool AddBias, activation Act, bool Pack>
void project(const float* source, const float* weights, const float* bias, float* destination,
             weight_panel<K, N>* panel, std::size_t first_column = 0,
             std::size_t last_column = weight_panel<K, N>::full) {
  using lazy_computation::as_lazy_computation;
  using shape::shape_t;
  const auto input = as_lazy_computation<float, shape_t<Rows, K>>(source)();
  auto table = as_lazy_computation<float, shape_t<K, N>>(weights)();
  auto offsets = as_lazy_computation<float, shape_t<N>>(bias)();
  auto output = as_lazy_computation<float, shape_t<Rows, N>>(destination)();

  using Panel = weight_panel<K, N>;
  constexpr int Height = Panel::lanes == 16 && Rows % 8 == 0 ? 8 :
                         Rows % 4 == 0 ? 4 : Rows % 3 == 0 ? 3 : Rows % 2 == 0 ? 2 : 1;
  auto tiles = [&]<int Lanes, int Vectors>(std::size_t begin, std::size_t end) {
    using Compute = simd::fp32<Lanes>;
    using Value = typename Compute::value;
    auto load = [](auto& tensor, std::size_t index) { return Compute::load(&tensor[index]); };
    for (std::size_t col = begin; col < end; col += Lanes * Vectors) {
      // Read strided columns once, then stream them contiguously for each row tile.
      if constexpr (Pack && Lanes > 1) {
        for (std::size_t k = 0; k < K; ++k)
          for (int j = 0; j < Vectors; ++j) panel->values[k][j] = load(table, k * N + col + j * Lanes);
      }
      for (std::size_t row = 0; row < Rows; row += Height) {
        Value sums[Height][Vectors] = {};
        for (std::size_t k = 0; k < K; ++k) {
          Value w[Vectors];
          for (int j = 0; j < Vectors; ++j) {
            if constexpr (Pack && Lanes > 1) w[j] = panel->values[k][j];
            else w[j] = load(table, k * N + col + j * Lanes);
          }
          for (int i = 0; i < Height; ++i) {
            const float x = input[(row + i) * K + k];
            for (int j = 0; j < Vectors; ++j) {
              sums[i][j] = Compute::fmadd(x, w[j], sums[i][j]);
            }
          }
        }
        for (int i = 0; i < Height; ++i) {
          for (int j = 0; j < Vectors; ++j) {
            const auto column = col + j * Lanes;
            const auto index = (row + i) * N + column;
            auto value = sums[i][j];
            if constexpr (AddBias) value += load(offsets, column);
            if constexpr (Act == activation::gelu && Lanes > 1) {
              for (int lane = 0; lane < Lanes; ++lane) output[index + lane] = pointwise::gelu(value[lane]);
            } else {
              if constexpr (Act == activation::relu) value = Compute::relu(value);
              if constexpr (Act == activation::gelu) value = pointwise::gelu(value);
              Compute::store(&output[index], value);
            }
          }
        }
      }
    }
  };

  constexpr auto full = weight_panel<K, N>::full;
  if constexpr (full) tiles.template operator()<Panel::lanes, Panel::vectors>(first_column, last_column);
  if constexpr (N % 8) tiles.template operator()<1, N % 8>(full, N);
}

}  // namespace sonic::projection
