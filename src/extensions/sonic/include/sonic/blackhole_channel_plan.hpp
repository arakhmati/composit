#pragma once

#include "blackhole_activation.hpp"
#include "blackhole_cost.hpp"
#include "blackhole_firmware.hpp"
#include "blackhole_vector.hpp"
#include "fusion.hpp"

namespace sonic::blackhole {

constexpr unsigned relu_cost(unsigned count) { return 2 + 10 * (count / 64); }

// A residual is a pair of equally shaped tensors. Keep broadcast operands
// for the channel matcher below. Only the sum disappears, so a shortcut
// with multiple readers remains usable in other branches.
constexpr bool residual_relu(auto& p, int i) {
  const auto& out = p.nodes[i];
  if (p.skip[i] || out.kind != graph::Op::relu || out.rank() < 2 || p.volumes[i] % 64) return false;
  const int sum = out.input();
  if (p.nodes[sum].kind != graph::Op::add || p.skip[sum] || !p.private_result(sum)) return false;
  const int x = p.nodes[sum].input(), y = p.nodes[sum].input(1);
  if (!out.same_shape(p.nodes[x]) || !out.same_shape(p.nodes[y])) return false;
  auto& a = p.actions[i];
  a.residual_relu = true;
  a.sfpu = true;
  a.args[0] = x;
  a.args[1] = y;
  p.skip[sum] = true;
  return true;
}

// Prepare a channel vector once for all row teams. Both intermediates
// must be private because the sqrt slot will hold its reciprocal.
constexpr void prepare_norm(auto& p, int denom) {
  using graph::Op;
  const auto& nodes = p.nodes;
  const auto& op = nodes[denom];
  if (op.kind != Op::sqrt || op.rank() != 1 || p.skip[denom] || !p.private_result(denom)) return;
  const int sum = op.input();
  if (nodes[sum].kind != Op::add || p.skip[sum] || !p.private_result(sum)) return;
  const int var = nodes[sum].input(), eps = nodes[sum].input(1);
  if (nodes[var].kind != Op::Input || !op.same_shape(nodes[var]) ||
      nodes[eps].kind != Op::Input || nodes[eps].rank()) return;
  auto& a = p.actions[denom];
  a.prepare_norm = true;
  a.args[0] = var;
  a.args[1] = eps;
  p.skip[sum] = true;
}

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
    prepare_norm(p, a.args[4]);
  }
}

// The inverse preparation may follow the convolution in topological
// order. Schedule the combined work at the final add/ReLU, rebuilding
// every input lifetime before allocation. Only private results disappear.
constexpr void conv_norm(auto& p, int i) {
  using graph::Op;
  auto& a = p.actions[i];
  if (!a.channel_chain || a.args[4] < 0 || !p.actions[a.args[4]].prepare_norm ||
      (p.nodes[i].kind != Op::add && p.nodes[i].kind != Op::relu)) return;
  const auto [conv, bias, gain, mean, inverse, unused] = a.args;
  if (p.nodes[conv].kind != Op::convolution || p.skip[conv] || !p.private_result(conv)) return;
  const auto& c = p.actions[conv];
  a = {{c.args[0], c.args[1], mean, inverse, gain, bias}};
  a.convolution = conv;
  a.sfpu = true;
  p.skip[conv] = true;
}

// Consecutive normalization preparations have no data dependencies.
// Rotate their worker ranges and charge only increases in the longest
// firmware path. Byte, arithmetic and barrier costs remain additive.
template <unsigned Cores>
struct NormRun {
  Count busy[Cores]{}, peak{};
  unsigned first{};

  constexpr void schedule(auto& a, auto& op, Rates rates) {
    a.norm_first = first;
    Cost work;
    work.score(rates, 0, plus(op.loop_cycles, firmware::dispatch(0, rates)));
    const Count before = peak;
    for (unsigned j = 0; j < a.workers; ++j) {
      auto& elapsed = busy[first];
      elapsed = plus(elapsed, work.firmware_cycles);
      peak = std::max(peak, elapsed);
      first = (first + 1) % op.grid;
    }
    const Count overlap = work.firmware_cycles - (peak - before);
    op.firmware_cycles -= overlap;
    op.estimated_cycles -= overlap;
    if (!a.defer_barrier) *this = {};
  }
};

// Trade off the longest partition against duplicated scalar reads. Each
// worker fetches one epsilon word and owns complete 16-float lines.
constexpr void prepare_cost(auto& best, const auto& initial, auto& p, int i, const auto& t, Rates rates) {
  auto& a = p.actions[i];
  const Count n = p.volumes[i];
  unsigned trials = 0;
  for (unsigned strip : {128u, 64u, 32u, 16u}) {
    const unsigned workers = std::min<Count>(initial.grid, round_up_div(n, strip));
    if (trials && workers == a.workers) continue;
    auto trial = initial;
    trial.access(p, a.args[0], n * 4);
    trial.access(p, a.args[1], workers * 4);
    trial.scalar_ops = 3 * round_up_div(n / 16, workers) * 16 * workers;
    trial.loop_cycles = 600 + trial.scalar_ops / workers * 32;
    trial.finish(t, workers, 1, rates);
    if (!trials || trial.estimated_cycles < best.estimated_cycles) {
      best = trial;
      a.workers = workers;
    }
    ++trials;
    if (workers == initial.grid) break;
  }
  best.alternatives = trials;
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
  const bool inverse = norm && p.actions[a.args[4]].prepare_norm;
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
    const Count steps = round_up_div(rows / pack, teams);
    const Count scalar = steps * tile * (arithmetic + activation);
    const auto issue = norm ? normalized_cost(tile) : scale ? affine_cost(tile) : vector_cost(Op::add, tile);
    const Count activate = op == Op::relu ? relu_cost(tile) : tile * activation;
    Count group = issue + activate;
    if (vector_nonlinear(op, scale, norm)) {
      // Include constant setup, two loop instructions and one PACR
      // per pair of interleaved 32-lane groups.
      const unsigned words = scale ? isa::activation_words<Op::silu> : isa::activation_words<Op::gelu>;
      group = (scale ? 100 : 84) + (words + 3) * (tile / 64);
    }
    const Count vector = steps * group + (tile - span) * arithmetic;
    const bool sfpu = tile % 64 == 0 && vector < scalar;
    if (!sfpu && pack > 1) continue;
    const Count work = (sfpu ? vector : scalar) + (norm && !inverse ? span : 0);
    auto consider = [&](unsigned active) {
      const unsigned workers = columns * active;
      auto trial = initial;
      trial.access(p, a.args[0], p.volumes[i] * 4);
      // Shorter bands can have empty teams. Only active teams read the
      // parameters, while the busiest rank still determines issue time.
      Count readers = active * chips;
      if (a.split && rows * chips * width != p.volumes[i]) {
        readers = 0;
        for (unsigned r = 0; r < chips; ++r)
          readers += std::min(active, (p.row_cut(i, r + 1) - p.row_cut(i, r)) / pack);
      }
      for (int j = 1; j < 5; ++j)
        if (a.args[j] >= 0) trial.access(p, a.args[j], Count(width) * readers * 4);
      trial.scalar_ops = times(work, workers * chips);
      trial.loop_cycles = sfpu ? plus(firmware::vector(steps, 1), times(work, 5))
                               : times(steps, 420 + tile * (8 * arithmetic + 18 * activation));
      // Channels::apply scans the divisors and prepares one reciprocal
      // per channel unless a preceding kernel already produced it.
      if (norm && !inverse) trial.loop_cycles = plus(trial.loop_cycles, 55ull * span);
      trial.finish(t, workers, chips, rates);
      if (!trials || trial.estimated_cycles < best.estimated_cycles) {
        best = trial;
        a.workers = workers;
        a.bias_columns = tile;
        a.sfpu = sfpu;
      }
      ++trials;
    };
    // Prefer the fewest copies of the four normalization vectors that
    // keep the same longest row band. Restore more teams if NoC wins.
    const unsigned fewest = round_up_div(rows / pack, steps);
    if (inverse && fewest < teams) consider(fewest);
    consider(teams);
  }
  best.alternatives = trials;
  return trials != 0;
}

// Issue one kernel per full 512-word strip and one for any remaining
// complete SFPU groups on the busiest worker.
constexpr Count dense_vector_cost(Count groups, graph::Op op, bool relu = false) {
  auto strip = [&](unsigned words) { return vector_cost(op, words) + (relu ? relu_cost(words) : 0); };
  return groups / 8 * strip(512) + (groups % 8 ? strip(groups % 8 * 64) : 0);
}

constexpr void residual_cost(auto& e, const auto& p, int i) {
  const auto& a = p.actions[i];
  const auto n = p.volumes[i];
  if (a.local_residual) {
    // The busiest owner may receive a short final page. Count vector
    // setup once and charge no NoC copies for reading or writing L1.
    const Count groups = n / 64, per_round = a.workers * 16;
    const Count peak = groups / per_round * 16 + std::min<Count>(groups % per_round, 16);
    e.scalar_ops = times(40 + 48 * round_up_div(peak, 16) + 20 * peak, a.workers);
    e.loop_cycles = 0;
    return;
  }
  e.access(p, a.args[0], n * 4);
  if (p.root(a.args[0]) != p.root(a.args[1])) e.access(p, a.args[1], n * 4);
  const Count peak = round_up_div(n / 64, a.workers);
  e.scalar_ops = dense_vector_cost(peak, graph::Op::add, true) * a.workers;
  e.loop_cycles = plus(firmware::vector(round_up_div(peak, 8)), times(peak, 200));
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
    const auto strips = round_up_div(n, Count(workers) * chips * (columns ? columns : 512));
    trial.loop_cycles = plus(firmware::vector(strips, dense ? 2 : 1), times(work, 4));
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
    consider(workers, 0, dense_vector_cost(peak, op.kind), n);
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
