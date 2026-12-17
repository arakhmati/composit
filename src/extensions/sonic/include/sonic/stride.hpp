#pragma once

#include "metaprogramming.hpp"
#include "shape.hpp"

#include <cstdint>
#include <tuple>

namespace sonic {

namespace stride {

template <std::size_t... Dimensions>
struct stride_t {};

template <std::size_t Dimension>
constexpr const stride_t<1> compute_stride(const sonic::shape::shape_t<Dimension>&) {
  return {};
}

template <std::size_t Dimension, std::size_t... Dimensions>
constexpr auto compute_stride(const sonic::shape::shape_t<Dimension, Dimensions...>&) {
  auto outer_stride = stride_t<sonic::shape::shape_t<Dimensions...>::volume>{};
  auto inner_stride = compute_stride(sonic::shape::shape_t<Dimensions...>{});
  return sonic::metaprogramming::merge(outer_stride, inner_stride);
}

template <std::size_t... Strides, typename... Indices>
constexpr auto compute_flat_index(const stride_t<Strides...>&, const std::tuple<Indices...>& indices) {
  static_assert(sizeof...(Strides) == sizeof...(Indices));
  return std::apply([](auto... index) { return (0 + ... + (index * Strides)); }, indices);
}

}  // namespace stride

}  // namespace sonic