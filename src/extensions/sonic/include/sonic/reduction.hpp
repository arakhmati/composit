#pragma once

#include "tensor.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sonic::reduction {

template <typename T, typename Shape>
using view_t = tensor::tensor_t<std::remove_const_t<T>, Shape, decltype(stride::compute_stride(Shape{})), T*>;

enum class operation { sum, mean, max };

// Outer and Inner retain the input rank, with complementary axes set to one.
// Adding their input offsets visits each element once with no temporary tensor.
template <operation Op, typename Input, typename Outer, typename Inner>
void reduce(const float* source, float* destination) {
  static_assert(Outer::volume * Inner::volume == Input::volume);
  constexpr auto strides = stride::compute_stride(Input{});
  const view_t<const float, Input> input{source};
  view_t<float, Outer> output{destination};
  auto reduce_at = [&](const auto& outer) {
    const auto base = stride::compute_flat_index(strides, outer);
    double value = Op == operation::max ? -std::numeric_limits<float>::infinity() : 0.0;
    auto accumulate = [&](const auto& inner) {
      const float item = input[base + stride::compute_flat_index(strides, inner)];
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
