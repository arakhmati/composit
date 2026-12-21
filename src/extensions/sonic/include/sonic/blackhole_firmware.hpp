#pragma once

#include "blackhole_cost.hpp"
#include "blackhole_grid.hpp"
#include "graph_op.hpp"
#include <algorithm>

namespace sonic::blackhole::firmware {

// Approximate *additional* BRISC cycles beyond the resource floors.
// These are loop budgets, not hardware timings. Count work on a busy
// worker, never the sum of concurrently executing worker clocks.
using graph::Op;

// Arrival traverses at most two levels. A complete rectangle can
// publish the release to every worker in one multicast.
constexpr unsigned barrier_events(unsigned workers) {
  const unsigned levels = workers <= 1 ? 0 : workers <= grid::Grid::fanout + 1 ? 1 : 2;
  return levels + (grid::multicast_release(workers) ? 1 : levels);
}

constexpr Count dispatch(Count events, Rates rates) {
  // DeviceIO::invalidate clears 96 tags/victims, then the kernel sets up
  // its partition. sync_cycles already covers part of each grid event.
  const auto signal = round_up_div(216ull * rates.sync_cycles, Rates{}.sync_cycles);
  return plus(960, times(events, signal));
}

constexpr Count exchange(const auto& traffic) {
  // Include issue and polling on both controllers, plus two NoC copies
  // at 32 bytes/cycle. DeviceIO::move costs eight cycles per local word.
  return plus(times(traffic.serial_commands, 640),
              plus(round_up_div(traffic.busiest_link_bytes, 16), times(traffic.controller_bytes, 2)));
}

// BRISC indexes each non-contiguous strip with a quotient/remainder
// pair per dimension. A zero-stride suffix can be broadcast in one go.
constexpr Count suffix(const auto& out, const auto& in) {
  bool trailing = false;
  Count width = 1;
  bool repeat = false;
  for (int k = 1; k <= out.rank(); ++k) {
    const auto extent = out.dim(out.rank() - k);
    if (extent == 1) continue;
    const bool broadcast = k > in.rank() || in.dim(in.rank() - k) == 1;
    if (trailing && repeat != broadcast) break;
    repeat = broadcast;
    width *= extent;
    trailing = true;
  }
  return width;
}

constexpr Count pointwise(const auto& p, int i, Count values) {
  const auto& op = p.nodes[i];
  const auto& a = p.actions[i];
  const bool binary = a.args[1] >= 0;
  Count width = suffix(op, p.nodes[a.args[0]]);
  if (binary) width = std::min(width, suffix(op, p.nodes[a.args[1]]));
  Count cycles = 8;
  // Newton iterations, exponential and normal CDF polynomial execute
  // as scalar loops in Elementwise::unary and Elementwise::divide.
  switch (op.kind) {
    case Op::divide: cycles = 70; break;
    case Op::sqrt: cycles = 42; break;
    case Op::gelu: cycles = 156; break;
    case Op::silu: cycles = 116; break;
    case Op::causal_mask: cycles = 100; break;
    case Op::exp: cycles = 80; break;
    default: break;
  }
  const auto strips = round_up_div(values, std::min(512ull, width));
  const auto offsets = width < p.volumes[i] ? round_up_div(values, width) : 0;
  return plus(times(values, cycles), plus(times(strips, binary ? 620 : 460),
                                         times(offsets, 46 * op.rank() * (1 + binary))));
}

constexpr Count transpose(const auto& p, int i, Count values) {
  const auto& op = p.nodes[i];
  const auto& input = p.nodes[p.actions[i].args[0]];
  Count width = 1, stride = 1;
  for (int i = op.rank() - 1; i >= 0; --i) {
    if (op.dim(i) == 1) continue;
    Count step = 1;
    const auto axis = op.axes.begin()[i];
    for (int j = axis + 1; j < input.rank(); ++j) step *= input.dim(j);
    if (width == 1) stride = step;
    if (step != width * stride) break;
    width *= op.dim(i);
  }
  // Scalar gathers use the 64-line DeviceIO cache. Large strides can
  // evict a line before the next contiguous element is visited.
  const Count visit = stride == 1 ? 2 : stride >= 16 && width > 64 ? 226 : 66;
  return plus(times(values, visit), times(round_up_div(values, std::min(width, 512ull)), 340 + 60 * op.rank()));
}

constexpr Count reduction(const auto& p, int i, Count values) {
  const auto& op = p.nodes[i];
  const auto& in = p.nodes[p.actions[i].args[0]];
  const auto span = p.volumes[p.actions[i].args[0]] / p.volumes[i];
  // A singleton at the end of the reduction does not force stride
  // one. Skip it exactly as Elementwise::span does for strided means.
  Count width = 1, stride = 1;
  int axis = in.rank() - 1;
  auto reduced = [&](int k) {
    for (int d : op.axes)
      if ((d < 0 ? d + in.rank() : d) == k) return true;
    return false;
  };
  for (; axis >= 0; --axis) {
    if (in.dim(axis) == 1) continue;
    if (reduced(axis)) width *= in.dim(axis);
    else if (width == 1) stride *= in.dim(axis);
    else break;
  }
  const auto strips = round_up_div(span, std::min(width, 512ull));
  const auto loads = times(strips, 200 + (width < span ? 50 * op.axes.size() : 0));
  const Count visit = stride == 1 ? 7 : stride >= 16 && width > 64 ? 226 : 74;
  return times(values, plus(plus((width < span ? 52 : 74) * op.rank(), loads), times(span, visit)));
}

// A vector strip has two or three blocking IO calls plus the SFPU
// configuration and drain. Charge only the scalar control, leaving the
// actual SFPU issue words in compute_cycles.
constexpr Count vector(Count strips, Count operands = 2) {
  return times(strips, 200 + 210 * (1 + operands));
}

constexpr Count flash(Count pairs, Count strips, Count depth, Count columns, bool transposed, Count peers = 0) {
  // Each 8x16 pair packs K, updates the online max and sum, then
  // reweights the value accumulator. Query packing and normalization
  // run once per strip. A producer can overlap the previous V packet.
  // Transposed K uses a separate short IO request per depth row.
  const Count scores = 20000 + (transposed ? 320 : 272) * depth;
  const Count values = 300 * columns + (peers ? 220 : 0);
  const auto ends = times(strips, 120 * depth + 72 * columns);
  if (!peers) return plus(ends, times(pairs, scores + values));
  return plus(ends, plus(times(pairs, std::max(scores, values)), std::min(scores, values)));
}

}  // namespace sonic::blackhole::firmware
