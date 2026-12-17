#pragma once

#include "fusion.hpp"
#include "image.hpp"
#include "winograd.hpp"

#include <cstdint>
#include <new>
#include <numeric>
#include <type_traits>

namespace sonic::graph {

template <const auto& Model, int I>
struct image_op {
  // A fused bias changes the destination node. Window geometry still comes
  // from the original convolution, and the packed layout from its filter.
  static constexpr auto& step = Model.steps[I];
  static constexpr auto& op = Model.nodes[step.source];
  // Keep the logical window dimensions even when the producer is sampled
  // directly from its smaller, pre-interpolation storage.
  static constexpr auto& input = Model.nodes[op.input()];
  static constexpr auto& output = Model.nodes[I];
  static constexpr auto N = input.dim(0), H = input.dim(1), W = input.dim(2);
  static constexpr auto C = input.dim(3), OC = output.dim(3);
  static constexpr bool convolution = op.kind == Op::convolution;
  static constexpr bool transformed = convolution && Model.nodes[step.inputs[1]].packing == Packing::winograd;
  static constexpr bool panels = convolution && Model.nodes[step.inputs[1]].packing == Packing::panels;
  static constexpr bool upsample = transformed && step.inputs[0] != op.input();
  static constexpr bool with_bias = step.count == 3;
  static constexpr auto patch = std::mul_sat<std::size_t>(C, std::size_t(op.kh) * op.kw);
  static constexpr auto work = std::mul_sat(output.volume(), patch);
  static constexpr bool parallel = convolution && Model.threads > 1 && work >= 4'194'304;

  using Window = image::window<N, H, W, C, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw>;
  using Winograd = winograd::convolution<N, H, W, C, OC, with_bias, upsample>;

  // Only instantiate the selected kernel. Winograd requires even dimensions
  // and channel multiples that ordinary convolutions need not satisfy.
  using workspace = typename decltype([] {
    if constexpr (!convolution || panels) return std::type_identity<void>{};
    else if constexpr (transformed) return std::type_identity<typename Winograd::workspace>{};
    else return std::type_identity<typename Window::template filter_panel<OC>>{};
  }())::type;

  template <typename Runtime>
  static void run(const Runtime& rt, const float* input0, const float* input1, const float* bias, float* dest) {
    if constexpr (op.kind == Op::interpolate) {
      image::nearest_2x<N, H, W, C>(input0, dest);
    } else if constexpr (op.kind == Op::pool) {
      Window::max_pool(input0, dest);
    } else if constexpr (transformed) {
      rt.template dispatch<parallel>(Winograd::count, [=](int64_t begin, int64_t end, unsigned char* scratch) {
        Winograd::run(input0, input1, bias, dest, *new (scratch) workspace, begin, end);
      });
    } else {
      static_assert(convolution);
      rt.template dispatch<parallel>(N * Window::OH, [=](int64_t begin, int64_t end, unsigned char* scratch) {
        typename Window::template filter_panel<OC>* panel = nullptr;
        if constexpr (!panels) panel = new (scratch) workspace;
        Window::template convolution<OC, with_bias, panels>(input0, input1, dest, begin, end, panel, bias);
      });
    }
  }
};

}  // namespace sonic::graph
