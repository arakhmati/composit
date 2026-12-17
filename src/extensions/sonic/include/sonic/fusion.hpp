#pragma once

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <string_view>

namespace sonic::fusion {

using Dims = std::initializer_list<long long>;
using Inputs = std::initializer_list<int>;

// Node IDs are positions in topological order. No input values or weights are
// needed to specialize the graph, only shapes and operation attributes.
struct Node {
  std::string_view kind;
  Inputs inputs;
  Dims shape;
  Dims axes;
  bool requested, channels_last, keepdims;

  constexpr int input(int i = 0) const { return inputs.begin()[i]; }
  constexpr long long dim(int i) const { return shape.begin()[i]; }
  constexpr int rank() const { return static_cast<int>(shape.size()); }
  constexpr bool same_shape(const Node& other) const {
    return std::equal(shape.begin(), shape.end(), other.shape.begin(), other.shape.end());
  }
};

// A replacement stores its ordered inputs followed by operation-specific
// metadata. Normalization takes eight words, bias and softmax take fewer.
// A pointwise region needs at most two leaves and three words per step.
template <int N>
struct Plan {
  struct Record {
    const char* tag = nullptr;
    int start = 0, count = 0;
  };
  Record records[N]{};
  long long words[8 * N]{};
  int used = 0;

  constexpr void push(int node, long long value) {
    words[used++] = value;
    ++records[node].count;
  }

  constexpr void replace(int node, const char* tag, Inputs args, Dims attributes = {}) {
    records[node] = {tag, used};
    push(node, args.size());
    for (auto id : args) push(node, id);
    for (auto value : attributes) push(node, value);
  }

  constexpr void erase(int node) { records[node] = {"remove"}; }

  // The host compiler has already resolved every decision. The executable
  // only serializes the constant table back to the graph adapter.
  void print() const {
    for (int i = 0; i < N; ++i) {
      const auto& record = records[i];
      if (!record.tag) continue;
      std::printf("%d %s", i, record.tag);
      for (int j = 0; j < record.count; ++j) std::printf(" %lld", words[record.start + j]);
      std::putchar('\n');
    }
  }
};

template <int N>
struct Planner {
  const Node (&graph)[N];
  Plan<N> plan{};
  int consumers[N]{}, successor[N]{};

  constexpr std::string_view kind(int id) const {
    return plan.records[id].tag ? "replaced" : graph[id].kind;
  }

  constexpr bool private_value(int id, int uses = 1) const {
    return !graph[id].requested && consumers[id] == uses;
  }

  // Match exactly the axes reduced by LayerNorm or GroupNorm. GroupNorm
  // retains the batch and the group axis after splitting the channel axis.
  constexpr bool reduces(int id, int rank, int group_axis) const {
    const auto& op = graph[id];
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
    const auto& output = graph[node];
    if (kind(node) != "add" || output.rank() == 0) return;
    const int scaled = output.input(), bias = output.input(1);
    if (kind(scaled) != "multiply") return;
    const int normalized = graph[scaled].input(), weight = graph[scaled].input(1);
    const bool grouped = kind(normalized) == "reshape";
    const int division = grouped ? graph[normalized].input() : normalized;
    if (kind(division) != "divide") return;
    const int centered = graph[division].input(), root = graph[division].input(1);
    if (kind(centered) != "subtract" || kind(root) != "sqrt") return;
    const int data = graph[centered].input(), mean = graph[centered].input(1), shifted = graph[root].input();
    if (kind(mean) != "mean" || graph[mean].input() != data || kind(shifted) != "add") return;
    const int variance = graph[shifted].input(), epsilon = graph[shifted].input(1);
    if (kind(variance) != "mean" || graph[epsilon].rank() != 0) return;
    const int square = graph[variance].input();
    if (kind(square) != "multiply" || graph[square].input() != centered || graph[square].input(1) != centered) return;
    if (grouped && (kind(data) != "reshape" || !private_value(data, 2))) return;
    const int source = grouped ? graph[data].input() : data;
    if (!output.same_shape(graph[source]) || !output.same_shape(graph[normalized])) return;
    const Inputs internal{scaled, normalized, division, centered, root, mean, shifted, variance, square};
    for (int id : internal) {
      if (!private_value(id, id == centered ? 2 : 1)) return;
      if (id == source || id == weight || id == bias || id == epsilon) return;
    }

    const int rank = graph[data].rank();
    int axis = -1;
    long long groups = 0;
    bool first = false;
    if (grouped) {
      if (rank != output.rank() + 1 || output.rank() < 2) return;
      first = output.rank() > 2 && graph[weight].rank() == output.rank() - 1;
      axis = first ? 1 : output.rank() - 1;
      groups = graph[data].dim(axis);
      if (!first && output.dim(axis) > 4096) return;  // Bound the stack for per-channel statistics.
      for (int i = 0; i < output.rank(); ++i) {
        const auto extent = i == axis ? groups * graph[data].dim(i + 1) : graph[data].dim(i + (i > axis));
        if (extent != output.dim(i)) return;
      }
    }
    const int channel = first ? 1 : output.rank() - 1;
    if (!graph[weight].same_shape(graph[bias]) || graph[weight].rank() != output.rank() - channel) return;
    if (graph[weight].dim(0) != output.dim(channel)) return;
    for (int i = 1; i < graph[weight].rank(); ++i)
      if (graph[weight].dim(i) != 1) return;
    if (!reduces(mean, rank, axis) || !reduces(variance, rank, axis)) return;

    const bool silu = private_value(node) && kind(successor[node]) == "silu";
    for (int id : internal) plan.erase(id);
    if (grouped) plan.erase(data);
    if (silu) plan.erase(node);
    plan.replace(silu ? successor[node] : node, "norm", {source, weight, bias, epsilon}, {groups, first, silu});
  }

  constexpr void softmax(int node) {
    if (kind(node) != "divide") return;
    const int exp = graph[node].input(), sum = graph[node].input(1);
    if (kind(exp) != "exp" || kind(sum) != "sum" || graph[sum].input() != exp) return;
    const int shifted = graph[exp].input();
    if (kind(shifted) != "subtract") return;
    const int source = graph[shifted].input(), maximum = graph[shifted].input(1);
    if (kind(maximum) != "max" || graph[maximum].input() != source) return;
    const int rank = graph[source].rank();
    if (rank == 0 || !graph[node].same_shape(graph[source])) return;
    if (!reduces(maximum, rank, -1) || !reduces(sum, rank, -1)) return;
    if (!private_value(exp, 2) || !private_value(maximum) || !private_value(shifted) || !private_value(sum)) return;
    for (int id : {maximum, shifted, exp, sum}) plan.erase(id);
    plan.replace(node, "softmax", {source});
  }

  constexpr void with_bias(int node) {
    if (kind(node) != "add") return;
    const auto& output = graph[node];
    for (int i : {0, 1}) {
      const int producer = output.input(i), bias = output.input(1 - i);
      const auto& op = graph[producer];
      const auto& offset = graph[bias];
      const bool projection = kind(producer) == "matmul";
      if (!projection && kind(producer) != "convolution") continue;
      if (producer == bias || !private_value(producer) || !op.same_shape(output)) continue;
      if (!projection && (!op.channels_last || (offset.rank() != 1 && offset.rank() != 4))) continue;
      if (!offset.rank() || offset.dim(offset.rank() - 1) != output.dim(output.rank() - 1)) continue;
      if (!std::all_of(offset.shape.begin(), offset.shape.end() - 1, [](auto d) { return d == 1; })) continue;
      const int next = successor[node];
      const bool activate = projection && private_value(node) && (kind(next) == "relu" || kind(next) == "gelu");
      plan.erase(producer);
      if (activate) plan.erase(node);
      plan.replace(activate ? next : node, "bias", {op.input(), op.input(1), bias}, {producer, activate ? next : -1});
      break;
    }
  }

  constexpr bool pointwise(int id) const {
    const auto op = kind(id);
    return op == "abs" || op == "exp" || op == "sqrt" || op == "relu" || op == "silu" || op == "gelu" ||
           op == "add" || op == "subtract" || op == "multiply" || op == "divide";
  }

  constexpr void expressions() {
    // Walk backwards from the sink. Only leaves may broadcast. Deduplicate
    // repeated operands, then emit the local expression in topological order.
    int seen[N]{}, index[N]{}, pending[N]{}, members[N]{}, leaves[N]{};
    for (int sink = N - 1; sink >= 0; --sink) {
      if (!pointwise(sink)) continue;
      int size = 1, depth = 1, count = 0;
      members[0] = pending[0] = sink;
      while (depth) {
        for (int id : graph[pending[--depth]].inputs) {
          if (seen[id] == sink + 1) continue;
          seen[id] = sink + 1;
          if (pointwise(id) && private_value(id) && graph[id].same_shape(graph[sink])) {
            members[size++] = pending[depth++] = id;
          } else {
            index[id] = count;
            leaves[count++] = id;
          }
        }
      }
      if (size == 1) continue;
      std::sort(members, members + size);
      plan.records[sink] = {"map", plan.used};
      plan.push(sink, count);
      for (int i = 0; i < count; ++i) plan.push(sink, leaves[i]);
      for (int i = 0; i < size; ++i) {
        const int id = members[i];
        plan.push(sink, id);
        plan.push(sink, index[graph[id].input()]);
        plan.push(sink, graph[id].inputs.size() == 2 ? index[graph[id].input(1)] : -1);
        index[id] = count + i;
        if (id != sink) plan.erase(id);
      }
    }
  }

  consteval explicit Planner(const Node (&nodes)[N]) : graph(nodes) {
    // Count each consumer once, even when a square reads one value twice.
    for (int node = 0; node < N; ++node)
      for (int input : graph[node].inputs)
        if (consumers[input] == 0 || successor[input] != node) {
          ++consumers[input];
          successor[input] = node;
        }
    for (int node = 0; node < N; ++node) normalization(node);
    for (int node = 0; node < N; ++node) softmax(node);
    for (int node = 0; node < N; ++node) with_bias(node);
    expressions();
  }
};

}  // namespace sonic::fusion
