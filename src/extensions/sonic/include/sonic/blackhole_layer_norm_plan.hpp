#pragma once

#include "blackhole_cost.hpp"
#include "blackhole_pointwise.hpp"
#include "fusion.hpp"

namespace sonic::blackhole {

// Fuse just the two last-axis means and their normalization. Keep any
// following affine transform independent, including its broadcast rules.
constexpr void layer_norm(auto& g, int i) {
  const auto& nodes = g.nodes;
  const auto& out = nodes[i];
  if (g.skip[i] || g.steps[i].method != graph::Method::pointwise || out.kind != Op::divide ||
      !out.rank() || g.width(i) > 2 * Elementwise::block) return;
  const int center = out.input(), denom = out.input(1);
  if (nodes[center].kind != Op::subtract || nodes[denom].kind != Op::sqrt) return;
  const int x = nodes[center].input(), mean = nodes[center].input(1), sum = nodes[denom].input();
  if (!out.same_shape(nodes[x]) || nodes[sum].kind != Op::add) return;
  const int var = nodes[sum].input(), eps = nodes[sum].input(1);
  if (nodes[eps].kind != Op::Input || nodes[eps].rank() != 0) return;
  for (int j : {mean, var}) {
    const auto& op = nodes[j];
    if (op.kind != Op::mean || !op.keepdims || op.axes.size() != 1 ||
        op.axes.begin()[0] != out.rank() - 1) return;
  }
  const int square = nodes[var].input();
  if (nodes[mean].input() != x || nodes[square].kind != Op::multiply ||
      nodes[square].input() != center || nodes[square].input(1) != center) return;
  // A view also counts as a user. The center appears twice in the square
  // and once in the final division, all other intermediates have one use.
  for (int j : {mean, center, square, var, sum, denom})
    if (g.skip[j] || g.steps[j].output >= 0 || g.consumers[j] != (j == center ? 3u : 1u)) return;
  for (int j : {mean, center, square, var, sum, denom}) g.skip[j] = true;
  auto& a = g.actions[i];
  a.layer_norm = true;
  a.args[0] = x;
  a.args[1] = eps;
}

constexpr void layer_norm_cost(auto& e, const auto& p, int i) {
  const auto& a = p.actions[i];
  const Count width = p.width(i), rows = p.volumes[i] / width;
  e.access(p, a.args[0], p.volumes[i] * 4);
  e.access(p, a.args[1], a.workers * 4);
  // Price the busiest worker's whole rows. Each row needs two sums,
  // subtraction, square and division, two mean scales, epsilon and sqrt.
  e.scalar_ops = round_up_div(rows, a.workers) * a.workers * (5 * width + 4);
  e.loop_cycles = times(round_up_div(rows, a.workers), 550 + 15 * width);
}

}  // namespace sonic::blackhole
