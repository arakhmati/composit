#pragma once

#include "blackhole_graph.hpp"
#include "blackhole_stream_layout.hpp"

namespace sonic::blackhole {

// A depth panel of eight pixels is one striped L1 page. Store successive
// pages of the same channel panel together, so a spatial band needs just
// one contiguous transfer per 128 channels. No padding or conversion.
template <class Plan>
consteval void select_stream_layout(Plan& p) {
  if (p.stages != 1 || p.collective) return;
  constexpr unsigned depth = StreamLayout::depth;
  static_assert(8 * depth * sizeof(float) == Plan::stripe);
  // A local add is independent of element order. Its entire connected
  // component must agree on the permutation, including both branches.
  int group[Plan::size]{};
  for (int i = 0; i < Plan::size; ++i) group[i] = i;
  auto root = [&](int i) {
    while (group[i] != i) i = group[i];
    return i;
  };
  for (int i = 0; i < Plan::size; ++i) {
    const auto& a = p.actions[i];
    if (p.skip[i] || !a.local_residual) continue;
    for (int j : {0, 1}) group[root(Plan::root(a.args[j]))] = i;
  }
  bool row[Plan::size]{};
  for (int i = 0; i < Plan::size; ++i) {
    const auto& a = p.actions[i];
    // Each producer must own one full panel. No external tensor, view,
    // halo or retained private buffer can change its physical layout.
    if (p.slots[i].last_use == Plan::size || a.address < Plan::local || a.address % Plan::stripe ||
        (!a.local_residual && (!a.stream || a.retain_words || a.channel_teams <= 1 ||
          p.width(i) != depth * a.channel_teams || p.volumes[i] % (8 * p.width(i)))))
      row[root(i)] = true;
    if (p.skip[i]) continue;
    for (int j = 0; j < 6; ++j) {
      const int src = a.args[j];
      if (src < 0) continue;
      const auto& op = p.kernel(i);
      if (Plan::root(src) == src && ((a.local_residual && j < 2) ||
          (!j && a.stream && !a.consume_words && op.kh == 1 && op.kw == 1 && !op.ph && !op.pw))) continue;
      row[root(Plan::root(src))] = true;
    }
  }
  for (int i = 0; i < Plan::size; ++i) {
    auto& a = p.actions[i];
    if (p.skip[i]) continue;
    a.tiled_output = !row[root(i)];
    a.tiled_input = a.stream && !row[root(Plan::root(a.args[0]))];
    // Many channel teams would otherwise gather the same strided
    // pixels independently. A replicated 1x1 filter leaves the second
    // RHS slot free on every worker until the end-of-operation barrier.
    if (!a.tiled_input || !a.replica_bytes || a.channel_teams < 8 || a.workers != p.workers[0] ||
        p.kernel(i).sw == 1 || !p.barrier_after(i)) continue;
    const auto pixels = p.volumes[i] / p.width(i);
    const auto words = pixels * p.width(a.args[0]);
    if (pixels % 8 == 0 && words <= a.workers * StreamLayout::columns * depth)
      a.sampled_bytes = words * sizeof(float);
  }
}
}  // namespace sonic::blackhole
