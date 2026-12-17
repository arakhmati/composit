#pragma once

#include "lazy_computation.hpp"

#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace sonic::reduction {

template <typename T, typename Shape>
using view_t = tensor::tensor_t<std::remove_const_t<T>, Shape, decltype(stride::compute_stride(Shape{})), T*>;

enum class operation { sum, mean, max };

// Outer and Inner retain the input rank, with complementary axes set to one.
// Keep the coordinates for lazy broadcast operands. Only a flattened source
// needs the equivalent linear offset. Each element is evaluated once.
template <operation Op, typename Input, typename Outer, typename Inner, typename Expression>
  requires std::invocable<const Expression&>
void reduce(const Expression& source, float* destination) {
  using Shape = std::remove_cv_t<typename Expression::shape_t>;
  constexpr bool same_shape = std::is_same_v<Shape, std::remove_cv_t<Input>>;
  static_assert(Outer::volume * Inner::volume == Input::volume);
  static_assert(same_shape || std::is_same_v<Shape, shape::shape_t<Input::volume>>);
  const auto input = source();
  view_t<float, Outer> output{destination};
  auto index = []<std::size_t... I>(const auto& outer, const auto& inner, std::index_sequence<I...>) {
    const auto coordinates = std::tuple{(std::get<I>(outer) + std::get<I>(inner))...};
    if constexpr (same_shape) {
      return coordinates;
    } else {
      return std::tuple{stride::compute_flat_index(stride::compute_stride(Input{}), coordinates)};
    }
  };
  auto reduce_at = [&](const auto& outer) {
    double value = Op == operation::max ? -std::numeric_limits<float>::infinity() : 0.0;
    auto accumulate = [&](const auto& inner) {
      const float item = input[index(outer, inner, std::make_index_sequence<Input::rank>{})];
      if constexpr (Op == operation::max) {
        if (item >= value || std::isnan(item)) value = item;
      } else {
        value += item;
      }
    };
    tensor::detail::void_loop<float>(accumulate, Inner{});
    if constexpr (Op == operation::mean) value /= Inner::volume;
    output[outer] = static_cast<float>(value);
  };
  tensor::detail::void_loop<float>(reduce_at, Outer{});
}

template <operation Op, typename Input, typename Outer, typename Inner>
void reduce(const float* source, float* destination) {
  reduce<Op, Input, Outer, Inner>(lazy_computation::as_lazy_computation<float, Input>(source), destination);
}

// Mosaic checks token IDs against the table size before entering native code.
template <typename Ids, std::size_t Rows, std::size_t Width>
void embedding(const std::int64_t* indices, const float* weights, float* destination) {
  const view_t<const std::int64_t, Ids> ids{indices};
  const view_t<const float, shape::shape_t<Rows, Width>> table{weights};
  view_t<float, shape::shape_t<Ids::volume, Width>> output{destination};
  for (std::size_t i = 0; i < Ids::volume; ++i) {
    const auto row = ids[i];
    for (std::size_t j = 0; j < Width; ++j)
      output[std::make_tuple(i, j)] = table[std::make_tuple(row, j)];
  }
}

}  // namespace sonic::reduction
