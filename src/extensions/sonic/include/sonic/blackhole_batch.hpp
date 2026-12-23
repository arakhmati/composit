#pragma once

#include "fusion.hpp"

namespace sonic::blackhole {

// One image tile runs the complete graph. Prove independence on the
// original expressions, before any views or epilogues disappear. In
// particular, equal leading dimensions alone do not establish that a
// score, a reduction, or a broadcast is local to one image.
template <const auto& Model>
struct [[gnu::visibility("hidden")]] ImageBatch {
  using Op = graph::Op;
  using Node = graph::Node;
  static constexpr int size = Model.size;
  struct Layout {
    bool image[size]{};
    int input{-1};
    unsigned width{}, count{1};
  };

  static constexpr Layout layout = [] consteval -> Layout {
    Layout tile{};
    unsigned images = 0;
    bool read = false, convolution = false;
    for (int i = 0; i < size; ++i) {
      const auto& node = Model.nodes[i];
      if ((node.output >= 0) != (i == size - 1)) return {};
      if (node.kind == Op::Input) {
        if (node.weight_slot >= 0 || node.rank() == 0) continue;
        if (node.input_slot < 0 || tile.input >= 0 || node.integer || node.rank() != 4 ||
            node.dim(0) <= 8 || node.dim(0) > 0xffffffffu) return {};
        images = node.dim(0);
        tile.input = i;
        tile.image[i] = true;
        continue;
      }
      for (int id : node.inputs) {
        tile.image[i] |= tile.image[id];
        // One planar read, by the transpose or the fused RGB stem.
        if (id == tile.input) {
          if (read || node.kind != Op::transpose) return {};
          read = true;
        }
      }
      if (!tile.image[i]) continue;  // Pure weight expression, e.g. a normalization inverse.
      if ((node.rank() != 4 && node.rank() != 2) || node.dim(0) != images) return {};
      const auto first = node.input();
      switch (node.kind) {
        case Op::transpose:
          if (node.axes.size() == 0 || node.axes.begin()[0] != 0) return {};
          break;
        case Op::convolution:
          if (!node.channels_last || !tile.image[first] || tile.image[node.input(1)]) return {};
          convolution = true;
          break;
        case Op::pool:
          if (!node.channels_last) return {};
          break;
        case Op::matmul:
          if (node.rank() != 2 || !tile.image[first] || tile.image[node.input(1)]) return {};
          break;
        case Op::mean: case Op::sum: case Op::max:
          if (node.axes.size() == 0 || std::ranges::find(node.axes, 0) != node.axes.end()) return {};
          break;
        case Op::add: case Op::subtract: case Op::multiply: case Op::divide:
          for (int id : node.inputs) {
            const auto& arg = Model.nodes[id];
            if (tile.image[id] ? arg.rank() != node.rank() : arg.rank() == node.rank() && arg.dim(0) != 1)
              return {};
          }
          break;
        case Op::reshape: case Op::abs: case Op::exp: case Op::sqrt:
        case Op::relu: case Op::silu: case Op::gelu:
          break;
        default: return {};
      }
    }
    const auto& out = Model.nodes[size - 1];
    if (!convolution || !read || !tile.image[size - 1] || out.rank() != 2 ||
        !Model.steps[size - 1].materialized()) return {};
    // Prefer the native eight-row projection. Smaller exact divisors can
    // also save SRAM. Uneven batches retain the ordinary full graph.
    for (unsigned width = 8; width >= 2; --width) {
      if (images % width || (out.dim(1) * width) % 16 ||
          (Model.nodes[tile.input].volume() / images * width) % 16) continue;
      tile.width = width;
      tile.count = images / width;
      return tile;
    }
    return {};
  }();

  // Node::shape is an initializer_list. Keep its backing storage static,
  // shared by expressions with the same tiled dimensions.
  template <long long... Values>
  static constexpr graph::Dims dimensions{Values...};

  template <int I>
  static consteval Node slice() {
    constexpr auto& src = Model.nodes[I];
    auto result = src;
    if constexpr (layout.image[I]) {
      if constexpr (src.rank() == 4)
        result.shape = dimensions<layout.width, src.dim(1), src.dim(2), src.dim(3)>;
      else
        result.shape = dimensions<layout.width, src.dim(1)>;
    }
    return result;
  }

  static constexpr const auto& nodes(bool tiled) {
    // Keep this table private to the model library. GCC can otherwise
    // coalesce it across loaded graphs with the same node count, even
    // when Model has internal linkage.
    if constexpr (layout.count > 1) {
      if (tiled) return []<int... I>(std::integer_sequence<int, I...>) -> const auto& {
        static constexpr Node table[]{slice<I>()...};
        return table;
      }(std::make_integer_sequence<int, size>{});
    }
    return Model.nodes;
  }
};
}  // namespace sonic::blackhole
