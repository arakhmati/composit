#pragma once

#include "arena.hpp"

#include <algorithm>
#include <initializer_list>
#include <string_view>

namespace sonic::graph {

using Dims = std::initializer_list<long long>;
using Inputs = std::initializer_list<int>;

// Each expression refers to its operands by ID. This preserves sharing without
// nesting template types across an entire transformer or unrolling its weights.
struct Node {
  std::string_view kind;
  Inputs inputs;
  Dims shape;
  Dims axes;
  int output;
  bool channels_last, keepdims;
  int input_slot = -1, weight_slot = -1;
  bool integer = false, packed = false;
  int kh = 1, kw = 1, sh = 1, sw = 1, ph = 0, pw = 0;

  constexpr int input(int i = 0) const { return inputs.begin()[i]; }
  constexpr long long dim(int i) const { return shape.begin()[i]; }
  constexpr int rank() const { return static_cast<int>(shape.size()); }
  constexpr std::size_t volume() const {
    std::size_t result = 1;
    for (auto d : shape) {
      if (d <= 0 || result > (std::numeric_limits<std::size_t>::max)() / d)
        arena::detail::SONIC_ARENA_SIZE_OVERFLOW();
      result *= d;
    }
    return result;
  }
  constexpr bool same_shape(const Node& other) const {
    return std::equal(shape.begin(), shape.end(), other.shape.begin(), other.shape.end());
  }
};

struct Step {
  std::string_view method;
  int source, output;
  int inputs[4]{}, count{};
  std::string_view activation{};
  long long groups{};
  bool channels_first{}, silu{};

  constexpr bool materialized() const {
    return method != "input" && method != "view" && method != "inline";
  }
};

constexpr std::string_view method(std::string_view op) {
  if (op == "Input") return "input";
  if (op == "reshape") return "view";
  if (op == "matmul") return "projection";
  if (op == "convolution") return "convolution";
  if (op == "sum" || op == "mean" || op == "max") return "reduction";
  if (op == "abs" || op == "exp" || op == "sqrt" || op == "relu" || op == "silu" || op == "gelu" ||
      op == "add" || op == "subtract" || op == "multiply" || op == "divide") return "pointwise";
  return "kernel";
}

template <int N>
struct model {
  const Node (&nodes)[N];
  static constexpr int size = N;
  int threads;
  bool fused;
  Step steps[N]{};
  int schedule[N]{}, length{};

 private:
  int consumers[N]{}, successor[N]{};

  constexpr Step& replace(int id, std::string_view op, Inputs args) {
    auto& step = steps[id];
    step = Step{op, id, nodes[id].output};
    for (int input : args) {
      if (input < 0 || input >= id || step.count == 4) arena::detail::SONIC_INVALID_ARENA_GRAPH();
      step.inputs[step.count++] = input;
    }
    return step;
  }

  constexpr void erase(int id) { replace(id, "inline", {}); }

  constexpr std::string_view kind(int id) const {
    const auto& step = steps[id];
    if (step.method == "inline" || step.method == "normalization" || step.method == "softmax" ||
        step.source != id) return {};
    return nodes[id].kind;
  }

  constexpr void count_consumers() {
    std::fill_n(consumers, N, 0);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < steps[i].count; ++j) {
        const auto id = steps[i].inputs[j];
        if (!consumers[id] || successor[id] != i) {
          ++consumers[id];
          successor[id] = i;
        }
      }
    }
  }

  constexpr bool private_value(int id, int uses = 1) const {
    return nodes[id].output < 0 && consumers[id] == uses;
  }

  // Match exactly the axes reduced by LayerNorm or GroupNorm. GroupNorm
  // retains the batch and the group axis after splitting the channel axis.
  constexpr bool reduces(int id, int rank, int group_axis) const {
    const auto& op = nodes[id];
    if (!op.keepdims) return false;
    auto axis = op.axes.begin();
    for (int i = group_axis < 0 ? rank - 1 : 1; i < rank; ++i) {
      if (i == group_axis) continue;
      if (axis == op.axes.end() || (*axis < 0 ? *axis + rank : *axis) != i) return false;
      ++axis;
    }
    return axis == op.axes.end();
  }

  constexpr void normalization(int node) {
    const auto& output = nodes[node];
    if (kind(node) != "add" || output.rank() == 0) return;
    const int scaled = output.input(), bias = output.input(1);
    if (kind(scaled) != "multiply") return;
    const int normalized = nodes[scaled].input(), weight = nodes[scaled].input(1);
    const bool grouped = kind(normalized) == "reshape";
    const int division = grouped ? nodes[normalized].input() : normalized;
    if (kind(division) != "divide") return;
    const int centered = nodes[division].input(), root = nodes[division].input(1);
    if (kind(centered) != "subtract" || kind(root) != "sqrt") return;
    const int data = nodes[centered].input(), mean = nodes[centered].input(1), shifted = nodes[root].input();
    if (kind(mean) != "mean" || nodes[mean].input() != data || kind(shifted) != "add") return;
    const int variance = nodes[shifted].input(), epsilon = nodes[shifted].input(1);
    if (kind(variance) != "mean" || nodes[epsilon].rank() != 0) return;
    const int square = nodes[variance].input();
    if (kind(square) != "multiply" || nodes[square].input() != centered || nodes[square].input(1) != centered) return;
    if (grouped && (kind(data) != "reshape" || !private_value(data, 2))) return;
    const int source = grouped ? nodes[data].input() : data;
    if (!output.same_shape(nodes[source]) || !output.same_shape(nodes[normalized])) return;
    const Inputs internal{scaled, normalized, division, centered, root, mean, shifted, variance, square};
    for (int id : internal) {
      if (!private_value(id, id == centered ? 2 : 1)) return;
      if (id == source || id == weight || id == bias || id == epsilon) return;
    }

    const int rank = nodes[data].rank();
    int axis = -1;
    long long groups = 0;
    bool first = false;
    if (grouped) {
      if (rank != output.rank() + 1 || output.rank() < 2) return;
      first = output.rank() > 2 && nodes[weight].rank() == output.rank() - 1;
      axis = first ? 1 : output.rank() - 1;
      groups = nodes[data].dim(axis);
      if (!first && output.dim(axis) > 4096) return;  // Bound the stack for per-channel statistics.
      for (int i = 0; i < output.rank(); ++i) {
        const auto extent = i == axis ? groups * nodes[data].dim(i + 1) : nodes[data].dim(i + (i > axis));
        if (extent != output.dim(i)) return;
      }
    }
    const int channel = first ? 1 : output.rank() - 1;
    if (!nodes[weight].same_shape(nodes[bias]) || nodes[weight].rank() != output.rank() - channel) return;
    if (nodes[weight].dim(0) != output.dim(channel)) return;
    for (int i = 1; i < nodes[weight].rank(); ++i)
      if (nodes[weight].dim(i) != 1) return;
    if (!reduces(mean, rank, axis) || !reduces(variance, rank, axis)) return;

    const bool silu = private_value(node) && kind(successor[node]) == "silu";
    for (int id : internal) erase(id);
    if (grouped) erase(data);
    if (silu) erase(node);
    auto& step = replace(silu ? successor[node] : node, "normalization", {source, weight, bias, epsilon});
    step.groups = groups;
    step.channels_first = first;
    step.silu = silu;
  }

  constexpr void softmax(int node) {
    if (kind(node) != "divide") return;
    const int exp = nodes[node].input(), sum = nodes[node].input(1);
    if (kind(exp) != "exp" || kind(sum) != "sum" || nodes[sum].input() != exp) return;
    const int shifted = nodes[exp].input();
    if (kind(shifted) != "subtract") return;
    const int source = nodes[shifted].input(), maximum = nodes[shifted].input(1);
    if (kind(maximum) != "max" || nodes[maximum].input() != source) return;
    const int rank = nodes[source].rank();
    if (rank == 0 || !nodes[node].same_shape(nodes[source])) return;
    if (!reduces(maximum, rank, -1) || !reduces(sum, rank, -1)) return;
    if (!private_value(exp, 2) || !private_value(maximum) || !private_value(shifted) || !private_value(sum)) return;
    for (int id : {maximum, shifted, exp, sum}) erase(id);
    replace(node, "softmax", {source});
  }

  constexpr void with_bias(int node) {
    if (kind(node) != "add") return;
    const auto& output = nodes[node];
    for (int i : {0, 1}) {
      const int producer = output.input(i), bias = output.input(1 - i);
      const auto& op = nodes[producer];
      const auto& offset = nodes[bias];
      const bool projection = kind(producer) == "matmul";
      if (!projection && kind(producer) != "convolution") continue;
      if (producer == bias || !private_value(producer) || !op.same_shape(output)) continue;
      if (!projection && (!op.channels_last || (offset.rank() != 1 && offset.rank() != 4))) continue;
      if (!offset.rank() || offset.dim(offset.rank() - 1) != output.dim(output.rank() - 1)) continue;
      if (!std::all_of(offset.shape.begin(), offset.shape.end() - 1, [](auto d) { return d == 1; })) continue;
      const int next = successor[node];
      const bool activate = projection && private_value(node) && (kind(next) == "relu" || kind(next) == "gelu");
      erase(producer);
      if (activate) erase(node);
      auto& step = replace(activate ? next : node, projection ? "projection" : "convolution",
                           {op.input(), op.input(1), bias});
      step.source = producer;
      if (activate) step.activation = nodes[next].kind;
      break;
    }
  }

  constexpr void defer_expressions() {
    // Fusing a compound operation changes the number of effective consumers.
    // In particular a stable softmax now reads its scores through one kernel.
    count_consumers();
    for (int id = 0; id < N; ++id) {
      if (steps[id].method != "pointwise" || !private_value(id)) continue;
      const int sink = successor[id];
      const auto consumer = steps[sink].method;
      if ((consumer == "pointwise" && nodes[id].same_shape(nodes[sink])) ||
          consumer == "reduction" || consumer == "softmax") {
        steps[id].method = "inline";
      }
    }
  }

 public:
  consteval model(const Node (&expressions)[N], int workers, bool fuse)
      : nodes(expressions), threads(workers), fused(fuse) {
    for (int i = 0; i < N; ++i) replace(i, method(nodes[i].kind), nodes[i].inputs);
    if (fuse) {
      count_consumers();
      for (int i = 0; i < N; ++i) normalization(i);
      for (int i = 0; i < N; ++i) softmax(i);
      for (int i = 0; i < N; ++i) with_bias(i);
      defer_expressions();
    }
    for (int i = 0; i < N; ++i) {
      auto& step = steps[i];
      if (step.method == "view") {
        const int parent = step.inputs[0];
        step.source = steps[parent].method == "view" ? steps[parent].source : parent;
        // Write a requested reshape directly into the caller's buffer.
        auto& root = steps[step.source];
        if (root.materialized() && root.output < 0) root.output = step.output;
      } else if (step.materialized()) {
        schedule[length++] = i;
      }
    }
  }
};

}  // namespace sonic::graph
