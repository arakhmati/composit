#pragma once

#include "pointwise.hpp"
#include "simd.hpp"

#include <algorithm>
#include <memory>
#include <new>

namespace sonic::projection {

enum class activation { none, relu, gelu };

// Reorder a frozen row-major K x N table into consecutive K x Columns panels.
template <std::size_t K, std::size_t N, std::size_t Columns>
void prepare(const float* input, float* output) {
  static_assert(Columns > 0 && N % Columns == 0);
  for (std::size_t col = 0; col < N; col += Columns) {
    for (std::size_t k = 0; k < K; ++k) {
      std::copy_n(input + k * N + col, Columns, output + col * K + k * Columns);
    }
  }
}

template <std::size_t K, std::size_t N>
struct weight_panel {
  static constexpr auto full = N - N % 8;
  static constexpr int lanes = full % 32 == 0 ? simd::max_lanes : 8;
  static constexpr int vectors = full % 16 == 0 ? 2 : 1;
  typename simd::fp32<lanes>::value values[K][vectors];
};

// Reinterpret the product as [batch, rows, heads, width] and swap its
// middle axes. The default layout reduces to the identity at compile time.
struct output_layout {
  std::size_t rows = 1, heads = 1, width = 1;

  constexpr std::size_t operator()(std::size_t index) const {
    const auto row = index / (width * heads);
    const auto head = index / width % heads;
    return ((row / rows * heads + head) * rows + row % rows) * width + index % width;
  }
};

// Project contiguous rows into caller-owned storage. Each output tile stays
// local through the full dot product, bias addition and optional activation.
template <std::size_t Rows, std::size_t K, std::size_t N, bool AddBias, activation Act, bool Pack,
          std::size_t PackedColumns = 0, output_layout Layout = {}>
void project(const float* source, const float* weights, const float* bias, float* destination,
             weight_panel<K, N>* panel, std::size_t first_column = 0,
             std::size_t last_column = weight_panel<K, N>::full, std::size_t first_row = 0) {
  using lazy_computation::as_lazy_computation;
  using shape::shape_t;
  using Panel = weight_panel<K, N>;
  const auto input = as_lazy_computation<float, shape_t<Rows, K>>(source)();
  auto table = as_lazy_computation<float, shape_t<K, N>>(weights)();
  auto offsets = as_lazy_computation<float, shape_t<N>>(bias)();

  auto tiles = [&]<int Lanes, int Vectors>(std::size_t begin, std::size_t end) {
    using Compute = simd::fp32<Lanes>;
    using Value = typename Compute::value;
    // Fewer concurrent row streams reduce cache conflicts for deep products.
    constexpr std::size_t Height = Lanes == 16 ? (K >= 2048 ? 8 : 12) : Lanes == 8 ? 4 : 2;
    static_assert(!PackedColumns || (!Pack && N % PackedColumns == 0 && PackedColumns % (Lanes * Vectors) == 0));
    for (std::size_t col = begin; col < end; col += Lanes * Vectors) {
      // Large dynamic tables use worker-local scratch. A frozen table
      // already contains the panels and can be streamed directly.
      if constexpr (Pack && Lanes > 1) {
        for (std::size_t k = 0; k < K; ++k)
          for (int j = 0; j < Vectors; ++j)
            panel->values[k][j] = Compute::load(&table[k * N + col + j * Lanes]);
      }
      auto tile = [&]<std::size_t H>(std::size_t row) {
        Value sums[H][Vectors] = {};
        for (std::size_t k = 0; k < K; ++k) {
          Value w[Vectors];
          simd::unroll<Vectors>([&](auto j) __attribute__((always_inline)) {
            if constexpr (PackedColumns) {
              const auto base = (col / PackedColumns * K + k) * PackedColumns + col % PackedColumns;
              w[j] = Compute::load(&table[base + j * Lanes]);
            } else if constexpr (Pack && Lanes > 1) {
              w[j] = panel->values[k][j];
            } else {
              w[j] = Compute::load(&table[k * N + col + j * Lanes]);
            }
          });
          simd::unroll<H>([&](auto i) __attribute__((always_inline)) {
            const float x = input[(row + i) * K + k];
            simd::unroll<Vectors>([&](auto j) __attribute__((always_inline)) {
              sums[i][j] = Compute::fmadd(x, w[j], sums[i][j]);
            });
          });
        }
        simd::unroll<Vectors>([&](auto j) __attribute__((always_inline)) {
          const auto column = col + j * Lanes;
          simd::unroll<H>([&](auto i) __attribute__((always_inline)) {
            auto value = sums[i][j];
            if constexpr (AddBias) value += Compute::load(&offsets[column]);
            if constexpr (Act == activation::relu) value = Compute::relu(value);
            if constexpr (Act == activation::gelu) value = pointwise::gelu(value);
            Compute::store(destination + Layout((first_row + row + i) * N + column), value);
          });
        });
      };
      constexpr auto complete = Rows - Rows % Height;
      if constexpr (complete)
        for (std::size_t row = 0; row < complete; row += Height) tile.template operator()<Height>(row);
      if constexpr (Rows % Height) tile.template operator()<Rows % Height>(complete);
    }
  };

  if constexpr (Panel::full) tiles.template operator()<Panel::lanes, Panel::vectors>(first_column, last_column);
  if constexpr (N % 8) tiles.template operator()<1, N % 8>(Panel::full, N);
}

}  // namespace sonic::projection
