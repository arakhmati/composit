#pragma once

#include "blackhole_cost.hpp"
#include "blackhole_vector.hpp"
#include "fusion.hpp"

namespace sonic::blackhole {

// Match from the last user backwards, before allocating the graph. Only
// the trailing dimension may vary in a parameter. In particular a full
// residual tensor must not be mistaken for a channel bias.
constexpr void channel_chain(auto& p, int i, bool sharded) {
  using graph::Op;
  const auto& nodes = p.nodes;
  const auto& op = nodes[i];
  if (p.skip[i] || op.rank() < 2 || p.steps[i].method != graph::Method::pointwise) return;
  const unsigned width = p.width(i);
  if (width % 16 || p.volumes[i] == width) return;
  const bool activate = op.kind == Op::relu || op.kind == Op::silu || op.kind == Op::gelu;
  const int add = activate ? op.input() : i;
  auto stage = [&](int j, Op kind) {
    if (nodes[j].kind != kind || p.skip[j] || !op.same_shape(nodes[j]) ||
        (j != i && !p.private_result(j))) return false;
    const int lhs = nodes[j].input(), rhs = nodes[j].input(1);
    return op.same_shape(nodes[lhs]) && nodes[rhs].rank() && p.width(rhs) == width &&
           p.volumes[rhs] == width && (!sharded || nodes[p.root(rhs)].kind == Op::Input);
  };
  if (!stage(add, Op::add)) return;
  const int mul = nodes[add].input();
  const bool scale = stage(mul, Op::multiply);
  if (!scale && !activate) return;
  // The folded normalization denominator can be an earlier kernel
  // result. Only use that pattern when every operand is on one chip.
  const int div = scale ? nodes[mul].input() : mul;
  const bool normalize = scale && !sharded && !p.actions[div].layer_norm && stage(div, Op::divide) &&
                         stage(nodes[div].input(), Op::subtract);
  auto& a = p.actions[i];
  a.channel_chain = true;
  a.args[0] = div;
  a.args[1] = nodes[add].input(1);
  if (activate) p.skip[add] = true;
  if (scale) {
    p.skip[mul] = true;
    a.args[2] = nodes[mul].input(1);
  }
  if (normalize) {
    const int sub = nodes[div].input();
    p.skip[sub] = p.skip[div] = true;
    a.args[0] = nodes[sub].input();
    a.args[3] = nodes[sub].input(1);
    a.args[4] = nodes[div].input(1);
  }
}

// Charge for the longest row band, the parameters each team loads once
// and every arithmetic operation. The output access is in the initial
// estimate. No intermediate is written to shared SRAM.
constexpr bool channel_cost(auto& best, const auto& initial, auto& p, int i, const auto& t, Rates rates) {
  using graph::Op;
  auto& a = p.actions[i];
  const auto op = p.nodes[i].kind;
  const unsigned width = p.width(i), chips = p.shard_count(i);
  const Count rows = a.split ? p.row_cut(i, 1) : p.volumes[i] / width;
  const unsigned activation = op == Op::add ? 0 : op == Op::relu ? 1 : 8;
  const bool norm = a.args[3] >= 0, scale = a.args[2] >= 0;
  const unsigned arithmetic = 1 + scale + 2 * norm;
  unsigned trials = 0;
  for (unsigned tile : {512u, 384u, 256u, 192u, 128u, 64u, 48u, 32u, 16u}) {
    const unsigned span = std::min(tile, width);
    if (width % span || tile % span || (tile < 64 && width % 64 == 0 && a.address < p.local)) continue;
    const unsigned pack = tile / span, columns = width / span;
    if (pack > 1 && (width < 64 || width % 64 || rows % pack ||
        (a.split && rows * chips * width != p.volumes[i]))) continue;
    const unsigned teams = std::min<Count>(rows / pack, initial.grid / columns);
    if (!teams) continue;
    const unsigned workers = columns * teams;
    auto trial = initial;
    trial.access(p, a.args[0], p.volumes[i] * 4);
    // Shorter bands can have empty teams. Only active teams read the
    // parameters, while the busiest rank still determines issue time.
    Count readers = teams * chips;
    if (a.split && rows * chips * width != p.volumes[i]) {
      readers = 0;
      for (unsigned r = 0; r < chips; ++r)
        readers += std::min(teams, (p.row_cut(i, r + 1) - p.row_cut(i, r)) / pack);
    }
    for (int j = 1; j < 5; ++j)
      if (a.args[j] >= 0) trial.access(p, a.args[j], Count(width) * readers * 4);
    const Count steps = round_up_div(rows / pack, teams);
    const Count scalar = steps * tile * (arithmetic + activation);
    const auto issue = norm ? normalized_cost(tile) : scale ? affine_cost(tile) : vector_cost(Op::add, tile);
    // The fused ReLU uses range predicates on both halves of each
    // 64-word group. SiLU and GELU still run on the scalar core.
    const Count activate = op == Op::relu ? 2 + 10 * (tile / 64) : tile * activation;
    const Count vector = steps * (issue + activate) + (tile - span) * arithmetic;
    const bool sfpu = tile % 64 == 0 && vector < scalar;
    if (!sfpu && pack > 1) continue;
    const Count work = (sfpu ? vector : scalar) + (norm ? span : 0);
    trial.scalar_ops = times(work, workers * chips);
    trial.finish(t, workers, chips, rates);
    if (!trials || trial.estimated_cycles < best.estimated_cycles) {
      best = trial;
      a.workers = workers;
      a.bias_columns = tile;
      a.sfpu = sfpu;
    }
    ++trials;
  }
  best.alternatives = trials;
  return trials != 0;
}

// A dense strip uses two L1 buffers. Strips never cross a rank boundary.
// Try only whole groups, so neither pack padding nor an unmodelled tail
// can overwrite the next worker's data.
constexpr void try_sfpu(auto& best, const auto& initial, auto& p, int i, const auto& t, Rates rates) {
  using graph::Op;
  const auto& op = p.nodes[i];
  if (op.kind != Op::add && op.kind != Op::subtract && op.kind != Op::multiply) return;
  auto& a = p.actions[i];
  const int x = a.args[0], y = a.args[1];
  if (!op.same_shape(p.nodes[x])) return;
  const unsigned chips = p.shard_count(i);
  const Count n = p.volumes[i];
  const bool dense = op.same_shape(p.nodes[y]);
  const unsigned width = op.rank() ? p.width(i) : 1;
  const Count rows = a.split ? p.row_cut(i, 1) : n / width;
  if (a.split && rows * width * chips != n) return;
  if (!dense && (!p.nodes[y].rank() || p.volumes[y] != width || p.width(y) != width)) return;
  unsigned trials = best.alternatives;
  auto consider = [&](unsigned workers, unsigned columns, Count work, Count rhs) {
    auto trial = initial;
    trial.access(p, x, n * 4);
    if (!dense || p.root(x) != p.root(y)) trial.access(p, y, rhs * 4);
    trial.scalar_ops = times(work, workers * chips);
    trial.finish(t, workers, chips, rates);
    ++trials;
    if (trial.estimated_cycles < best.estimated_cycles) {
      best = trial;
      a.workers = workers;
      a.bias_columns = columns;
      a.sfpu = true;
    }
  };
  if (dense && n % (64 * chips) == 0) {
    const Count groups = n / (64 * chips);
    const unsigned workers = std::min<Count>(initial.grid, groups);
    const Count peak = round_up_div(groups, workers);
    const Count work = (peak / 8) * vector_cost(op.kind, 512)
                       + (peak % 8 ? vector_cost(op.kind, peak % 8 * 64) : 0);
    consider(workers, 0, work, n);
  } else if (!dense) {
    for (unsigned tile : {512u, 384u, 256u, 192u, 128u}) {
      if (width % tile) continue;
      const unsigned columns = width / tile;
      const unsigned teams = std::min<Count>(rows, initial.grid / columns);
      if (!teams) continue;
      consider(columns * teams, tile, round_up_div(rows, teams) * vector_cost(op.kind, tile),
               Count(width) * teams * chips);
    }
  }
  best.alternatives = trials;
}
}  // namespace sonic::blackhole
