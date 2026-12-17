#pragma once

#include "fusion.hpp"
#include "graph_image.hpp"
#include "graph_projection.hpp"
#include "normalization.hpp"
#include "reduction.hpp"
#include "softmax.hpp"

#include <charconv>
#include <cstring>
#include <string>
#include <utility>

static_assert(__cplusplus > 202302L, "Sonic requires C++26. Use GCC 14 or newer with -std=c++26.");

namespace sonic::graph {

namespace detail {

struct requirements {
  std::size_t scratch{};
  bool parallel{};
};

template <typename Kernel>
consteval requirements workspace() {
  if constexpr (std::is_void_v<typename Kernel::workspace>) return {0, Kernel::parallel};
  else return {sizeof(typename Kernel::workspace), Kernel::parallel};
}

template <const auto& Model, int I>
consteval requirements resources() {
  constexpr auto method = Model.steps[I].method;
  if constexpr (method == Method::projection) return workspace<projection_op<Model, I>>();
  if constexpr (method == Method::convolution) return workspace<image_op<Model, I>>();
  if constexpr (method == Method::softmax || method == Method::normalization) {
    constexpr auto& node = Model.nodes[I];
    return {0, Model.threads > 1 && node.volume() >= 65'536 && node.volume() > node.dim(node.rank() - 1)};
  }
  return {};
}

template <const auto& Model, std::size_t... J>
consteval requirements measure(std::index_sequence<J...>) {
  requirements result;
  for (auto r : std::array<requirements, sizeof...(J)>{resources<Model, Model.schedule[J]>()...}) {
    result.scratch = std::max(result.scratch, r.scratch);
    result.parallel |= r.parallel;
  }
  return result;
}

// A deferred expression keeps every leaf live up to the consumer that actually
// reads it. Reverse order also propagates uses through arbitrary reshape chains.
template <const auto& Model, bool Reuse>
consteval auto lifetimes() {
  std::array<arena::node, Model.size> slots{};
  for (int i = Model.size; i-- > 0;) {
    const auto& step = Model.steps[i];
    auto& slot = slots[i];
    if (step.materialized() && step.output < 0) {
      slot.bytes = Model.nodes[i].volume() * sizeof(float);
    }
    const std::size_t read = step.materialized() ? i : slot.last_use;
    for (int j = 0; j < step.count; ++j) {
      auto& source = slots[step.inputs[j]];
      source.last_use = std::max(source.last_use, read);
    }
  }
  if constexpr (Reuse && Model.fused) {
    // Elementwise kernels, softmax and normalization finish reading each
    // element before replacing it. Only the data input of normalization can
    // be reused. Its scale, bias and epsilon may be shared across rows.
    for (int i = 0; i < Model.size; ++i) {
      const auto& step = Model.steps[i];
      if (!step.count) continue;
      const int sink = step.method == Method::inlined ? static_cast<int>(slots[i].last_use) : i;
      const auto method = Model.steps[sink].method;
      auto& result = slots[sink];
      if (!result.bytes || result.reuse_from >= 0) continue;
      if (method != Method::pointwise && method != Method::softmax && method != Method::normalization) continue;
      const int candidates = method == Method::normalization ? 1 : step.count;
      for (int j = 0; j < candidates; ++j) {
        const int id = step.inputs[j];
        if (slots[id].bytes && slots[id].last_use == static_cast<std::size_t>(sink) &&
            Model.nodes[id].same_shape(Model.nodes[sink])) {
          result.reuse_from = id;
          break;
        }
      }
    }
    // A chain of in-place results occupies the original slot until the last reader.
    for (int i = Model.size; i-- > 0;)
      if (slots[i].reuse_from >= 0) slots[slots[i].reuse_from].last_use = slots[i].last_use;
  }
  return slots;
}

template <std::size_t Bytes>
struct alignas(64) scratch {
  unsigned char data[Bytes ? Bytes : 1];
};

}  // namespace detail

// The compiled model consists of an ordered subset of expression roots and
// constant addresses. Only the values between roots need tensor storage.
template <const auto& Model, bool Reuse, std::size_t Limit, std::size_t... Sizes>
struct program {
  static constexpr auto& graph = Model;
  using sequence = std::make_index_sequence<Model.length>;
  static constexpr auto resources = detail::measure<Model>(sequence{});
  static constexpr int workers = resources.parallel ? Model.threads : 0;
  using scratch = detail::scratch<resources.scratch>;
  static constexpr std::size_t stride = resources.scratch ? sizeof(scratch) : 0;
  static constexpr std::size_t copies = workers ? workers : 1;
  static_assert(stride <= (std::numeric_limits<std::size_t>::max)() / copies, "SONIC_ARENA_SIZE_OVERFLOW");
  static constexpr std::size_t extra = copies * stride;
  static constexpr auto memory =
      arena::detail::try_plan<Limit, Sizes...>(detail::lifetimes<Model, Reuse>(), extra, Reuse);

  // C++26 can include values from the completed layout in a diagnostic.
  static consteval std::string budget_error() {
    if constexpr (memory.fits) return {};
    auto number = [](std::size_t value) {
      char digits[std::numeric_limits<std::size_t>::digits10 + 1]{};
      const auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
      return std::string(digits, end);
    };
    auto message = "SONIC_MEMORY_BUDGET_EXCEEDED required=" + number(memory.required_bytes);
    if (memory.required_bytes > Limit) return message + " limit=" + number(Limit);
    return message + " no_matching_candidate";
  }
  static_assert(memory.fits, budget_error());
};

namespace detail {

// Pad leading axes only for broadcast operands. A scalar uses one logical lane.
template <const auto& Model, int I, int Rank>
consteval auto shape_of() {
  return []<int... D>(std::integer_sequence<int, D...>) {
    constexpr auto& n = Model.nodes[I];
    constexpr int pad = Rank - n.rank();
    return shape::shape_t<(D < pad ? 1 : n.dim(D - pad))...>{};
  }(std::make_integer_sequence<int, Rank>{});
}

template <const auto& Model, int I>
consteval auto operation() {
  constexpr auto op = Model.nodes[I].kind;
  if constexpr (op == Op::add) return pointwise::add;
  else if constexpr (op == Op::subtract) return pointwise::subtract;
  else if constexpr (op == Op::multiply) return pointwise::multiply;
  else if constexpr (op == Op::divide) return pointwise::divide;
  else if constexpr (op == Op::sqrt) return pointwise::sqrt;
  else if constexpr (op == Op::abs) return pointwise::abs;
  else if constexpr (op == Op::relu) return pointwise::relu;
  else if constexpr (op == Op::exp) return [](auto x) { return pointwise::exp(x); };
  else if constexpr (op == Op::gelu) return [](auto x) { return pointwise::gelu(x); };
  else if constexpr (op == Op::silu) return [](auto x) { return pointwise::silu(x); };
  else static_assert(op == Op::none, "Unknown pointwise operation");
}

template <const auto& Model, int I, bool Inner, int... D>
consteval auto reduction_shape(std::integer_sequence<int, D...>) {
  constexpr auto& src = Model.nodes[Model.steps[I].inputs[0]];
  constexpr auto extent = [](int d) {
    constexpr auto& axes = Model.nodes[I].axes;
    const bool reduced = std::find(axes.begin(), axes.end(), d) != axes.end();
    return reduced == Inner && src.rank() ? src.dim(d) : 1LL;
  };
  return shape::shape_t<extent(D)...>{};
}

}  // namespace detail

// Runtime contains external pointers only. All control flow over expression
// kinds, dependencies, storage choices and kernel selection is compile-time.
template <typename Program, typename Pool>
struct runtime {
  static constexpr auto& Model = Program::graph;
  unsigned char* data;
  const void* const* inputs;
  const void* const* weights;
  void* const* outputs;
  Pool* pool;

  template <bool Parallel>
  void dispatch(int64_t count, const auto& fn) const {
    // Compute the address from the current binding, even if another graph
    // used this arena between forwards. The pool never retains a tensor pointer.
    auto partition = [&](int64_t begin, int64_t end, int64_t id) {
      unsigned char* scratch = nullptr;
      if constexpr (Program::stride)
        scratch = data + Program::memory.scratch_offset + id * Program::stride;
      fn(begin, end, scratch);
    };
    if constexpr (Parallel) pool->dispatch_ranges(count, partition);
    else partition(0, count, 0);
  }

  template <int I>
  static consteval int root() {
    if constexpr (Model.steps[I].method == Method::view) return Model.steps[I].source;
    else return I;
  }

  template <int I>
  float* destination() const {
    constexpr int output = Model.steps[I].output;
    static_assert(Model.steps[I].materialized());
    if constexpr (output >= 0) return static_cast<float*>(outputs[output]);
    else return reinterpret_cast<float*>(data + Program::memory.offsets[I]);
  }

  template <int I>
  auto read() const {
    constexpr int id = root<I>();
    constexpr auto& n = Model.nodes[id];
    using T = std::conditional_t<n.integer, int64_t, float>;
    if constexpr (n.input_slot >= 0) return static_cast<const T*>(inputs[n.input_slot]);
    else if constexpr (n.weight_slot >= 0) return static_cast<const T*>(weights[n.weight_slot]);
    else return static_cast<const T*>(destination<id>());
  }

  template <int I, int Rank>
  auto operand() const {
    if constexpr (Model.steps[I].method == Method::inlined) return expression<I, Rank>();
    else return lazy_computation::as_lazy_computation<float, decltype(detail::shape_of<Model, I, Rank>())>(read<I>());
  }

  template <int I, int Rank>
  auto expression() const {
    constexpr auto& step = Model.steps[I];
    using Shape = decltype(detail::shape_of<Model, I, Rank>());
    constexpr auto op = detail::operation<Model, I>();
    auto a = operand<step.inputs[0], Rank>();
    if constexpr (step.count == 1) return pointwise::map<Shape>(op, a);
    else if constexpr (step.inputs[0] == step.inputs[1]) {
      // Square and similar repeated operands must only evaluate the subtree once.
      return pointwise::map<Shape>([op](auto x) { return op(x, x); }, a);
    } else {
      return pointwise::map<Shape>(op, a, operand<step.inputs[1], Rank>());
    }
  }

  template <int I>
  auto source() const {
    if constexpr (Model.steps[I].method == Method::inlined)
      return expression<I, std::max(1, Model.nodes[I].rank())>();
    else return read<I>();
  }

  template <int I>
  void reduce(float* out) const {
    constexpr auto& n = Model.nodes[I];
    constexpr int id = Model.steps[I].inputs[0];
    constexpr int rank = std::max(1, Model.nodes[id].rank());
    using indices = std::make_integer_sequence<int, rank>;
    using Input = decltype(detail::shape_of<Model, id, rank>());
    using Outer = decltype(detail::reduction_shape<Model, I, false>(indices{}));
    using Inner = decltype(detail::reduction_shape<Model, I, true>(indices{}));
    using op = reduction::operation;
    constexpr auto kind = n.kind == Op::max ? op::max : n.kind == Op::mean ? op::mean : op::sum;
    reduction::reduce<kind, Input, Outer, Inner>(source<id>(), out);
  }

  template <int I>
  void normalize(float* out) const {
    constexpr auto& s = Model.steps[I];
    constexpr auto& n = Model.nodes[I];
    constexpr auto channels = n.dim(s.channels_first ? 1 : n.rank() - 1);
    const auto launch = [&](int64_t count, const auto& fn) {
      dispatch<detail::resources<Model, I>().parallel>(count, [&](auto begin, auto end, auto*) { fn(begin, end); });
    };
    const auto* x = read<s.inputs[0]>();
    const auto* w = read<s.inputs[1]>();
    const auto* b = read<s.inputs[2]>();
    const auto eps = *read<s.inputs[3]>();
    if constexpr (s.groups && !s.channels_first) {
      constexpr auto pixels = n.volume() / n.dim(0) / channels;
      normalization::group_norm<n.dim(0), pixels, channels, s.groups, s.silu>(x, w, b, eps, out, launch);
    } else {
      constexpr auto groups = s.channels_first ? s.groups : 1;
      constexpr auto spatial = s.channels_first ? n.volume() / n.dim(0) / channels : 1;
      constexpr auto rows = n.volume() / channels / spatial * groups;
      normalization::row_norm<rows, groups, channels / groups, spatial, s.silu>(x, w, b, eps, out, launch);
    }
  }

  template <int I>
  void evaluate() const {
    constexpr auto& s = Model.steps[I];
    constexpr auto& n = Model.nodes[I];
    constexpr int first = s.inputs[0];
    constexpr int rank = std::max(1, n.rank());
    auto* out = destination<I>();
    if constexpr (s.method == Method::pointwise) {
      auto expr = expression<I, rank>();
      if constexpr (n.rank() && n.dim(rank - 1) % 8 == 0)
        lazy_computation::evaluate_to<tensor::vector8_float32>(expr, out);
      else lazy_computation::evaluate_to(expr, out);
    } else if constexpr (s.method == Method::projection || s.method == Method::convolution ||
                         n.kind == Op::pool || n.kind == Op::interpolate) {
      using Kernel = std::conditional_t<s.method == Method::projection, projection_op<Model, I>, image_op<Model, I>>;
      const float *other = nullptr, *bias = nullptr;
      if constexpr (s.count >= 2) other = read<s.inputs[1]>();
      if constexpr (s.count == 3) bias = read<s.inputs[2]>();
      Kernel::run(*this, read<first>(), other, bias, out);
    } else if constexpr (s.method == Method::normalization) {
      normalize<I>(out);
    } else if constexpr (s.method == Method::softmax) {
      constexpr auto width = n.dim(rank - 1);
      constexpr auto rows = n.volume() / width;
      const auto x = source<first>();
      dispatch<detail::resources<Model, I>().parallel>(rows, [&](auto begin, auto end, auto*) {
        softmax::compute<rows, width>(x, out, begin, end);
      });
    } else if constexpr (s.method == Method::reduction) {
      reduce<I>(out);
    } else if constexpr (n.kind == Op::embedding) {
      constexpr auto& table = Model.nodes[s.inputs[1]];
      using Ids = decltype(detail::shape_of<Model, first, std::max(1, Model.nodes[first].rank())>());
      reduction::embedding<Ids, table.dim(0), table.dim(1)>(read<first>(), read<s.inputs[1]>(), out);
    } else if constexpr (n.kind == Op::transpose) {
      [&]<int... D>(std::integer_sequence<int, D...>) {
        using Order = lazy_computation::order_t<n.axes.begin()[D]...>;
        auto a = operand<first, rank>();
        lazy_computation::evaluate_to(lazy_computation::transpose<Order>(a), out);
      }(std::make_integer_sequence<int, rank>{});
    } else static_assert(n.kind == Op::none, "Unsupported Sonic kernel");
  }

  template <int I, std::size_t Output>
  void copy_result() const {
    constexpr auto& node = Model.nodes[I];
    if constexpr (Model.steps[root<I>()].output != Output || Model.steps[root<I>()].method == Method::input)
      std::memcpy(outputs[Output], read<I>(), node.volume() * (node.integer ? sizeof(int64_t) : sizeof(float)));
  }

  // Bound fold depth independently of the number of model nodes.
  template <std::size_t Start, std::size_t Count>
  static void expand(const auto& fn) {
    if constexpr (Count > 128) {
      expand<Start, Count / 2>(fn);
      expand<Start + Count / 2, Count - Count / 2>(fn);
    } else {
      [&]<std::size_t... J>(std::index_sequence<J...>) {
        (fn.template operator()<Start + J>(), ...);
      }(std::make_index_sequence<Count>{});
    }
  }

  template <const auto& Results>
  void run() const {
    expand<0, Model.length>([&]<std::size_t J>() { evaluate<Model.schedule[J]>(); });
    expand<0, Results.size()>([&]<std::size_t J>() { copy_result<Results[J], J>(); });
  }
};

}  // namespace sonic::graph
