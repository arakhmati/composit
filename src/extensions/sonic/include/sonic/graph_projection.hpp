#pragma once

#include "fusion.hpp"
#include "projection.hpp"

#include <array>
#include <cstdint>
#include <new>
#include <numeric>
#include <type_traits>

namespace sonic::graph {

namespace detail {

// Specialize on geometry rather than node identity so repeated encoder layers
// share both their projection kernel and its parallel dispatch.
template <auto Left, auto Right, int Threads, bool Packed, bool Bias, projection::activation Act,
          projection::output_layout Layout>
struct projection_kernel {
  static constexpr int64_t columns = 32;
  static constexpr int64_t K = Left.back(), N = Right.back();
  static constexpr int64_t total = [] {
    int64_t result = 1;
    for (std::size_t i = 0; i + 1 < Left.size(); ++i) result *= Left[i];
    return result;
  }();

  // Valid input and output sizes can still have an overflowing operation count.
  static constexpr auto work = std::mul_sat(std::mul_sat(total, K), N);
  static constexpr bool parallel = Threads > 1 && total > 1 && work >= 1'048'576;
  // Share a single packed panel across all rows of short, wide projections.
  static constexpr bool split_columns =
      parallel && Right.size() == 2 && total >= 8 && total <= 256 && N >= 256 && N % columns == 0;
  static constexpr int64_t weight_batches = [] {
    int64_t result = 1;
    for (std::size_t i = 0; i + 2 < Right.size(); ++i) result *= Right[i];
    return result;
  }();
  // Blocks may span batches only when the right operand is shared.
  static constexpr int64_t batch_rows = weight_batches == 1 ? total : Left[Left.size() - 2];
  static constexpr int64_t rows = [] {
    if constexpr (!parallel || split_columns) return batch_rows;
    for (int64_t r : {32, 16, 8, 4, 2})
      if (batch_rows % r == 0 && total >= 4 * r) return r;
    return int64_t{1};
  }();
  static constexpr bool pack = !Packed && rows >= 8 && N >= 256 && K >= 192 && K <= 4096;
  using panel = projection::weight_panel<K, N>;
  using workspace = std::conditional_t<pack, panel, void>;

  static constexpr int64_t weight_batch(int64_t batch) {
    if constexpr (weight_batches == 1) return 0;
    if constexpr (weight_batches == total / batch_rows) return batch;
    // Right-align the batch axes and drop coordinates on broadcast axes.
    int64_t index = 0, stride = 1;
    for (std::size_t axis = 3; axis <= Right.size(); ++axis) {
      const auto left = Left[Left.size() - axis], right = Right[Right.size() - axis];
      if (right != 1) index += (batch % left) * stride;
      batch /= left;
      stride *= right;
    }
    return index;
  }

  template <typename Runtime>
  static void run(const Runtime& rt, const float* input, const float* weights, const float* bias, float* output) {
    constexpr int64_t count = split_columns ? N / columns : total / rows;
    rt.template dispatch<parallel>(count, [=](int64_t begin, int64_t end, unsigned char* scratch) {
      panel* local = nullptr;
      if constexpr (pack) local = new (scratch) panel;
      if constexpr (split_columns) {
        projection::project<rows, K, N, Bias, Act, pack, Packed ? columns : 0, Layout>(
            input, weights, bias, output, local, begin * columns, end * columns);
      } else {
        for (auto block = begin; block < end; ++block) {
          const auto batch = weight_batch(block / (batch_rows / rows));
          projection::project<rows, K, N, Bias, Act, pack, Packed ? columns : 0, Layout>(
              input + block * rows * K, weights + batch * K * N, bias, output, local, 0, panel::full, block * rows);
        }
      }
    });
  }
};

template <const auto& Model, int I>
consteval auto select_projection() {
  constexpr auto& step = Model.steps[I];
  constexpr auto& left = Model.nodes[step.inputs[0]];
  constexpr auto& right = Model.nodes[step.inputs[1]];
  constexpr auto dimensions = []<int Rank>(const auto& node) {
    std::array<int64_t, Rank> shape{};
    for (int d = 0; d < Rank; ++d) shape[d] = node.dim(d);
    return shape;
  };
  constexpr auto act = step.activation == Op::relu ? projection::activation::relu :
                       step.activation == Op::gelu ? projection::activation::gelu : projection::activation::none;
  constexpr auto layout = [] {
    constexpr auto& node = Model.nodes[I];
    if constexpr (node.kind == Op::transpose)
      return projection::output_layout{std::size_t(node.dim(2)), std::size_t(node.dim(1)), std::size_t(node.dim(3))};
    return projection::output_layout{};
  }();
  return projection_kernel<dimensions.template operator()<left.rank()>(left),
                           dimensions.template operator()<right.rank()>(right),
                           Model.threads, right.packing == Packing::projection, step.count == 3, act, layout>{};
}

}  // namespace detail

template <const auto& Model, int I>
struct projection_op : decltype(detail::select_projection<Model, I>()) {};

}  // namespace sonic::graph
