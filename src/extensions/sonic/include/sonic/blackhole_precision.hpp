#pragma once

#include "blackhole_estimate.hpp"

namespace sonic::blackhole {

// Apply the physical upload layout only after the block search has selected
// a consumer. Reject a streaming policy if a shared input would require
// two incompatible physical layouts.
// The original SRAM slots are upper bounds. Pinning and replication below
// use the exact packed spans and can reuse the remaining space.
template <class Plan>
consteval unsigned compact_filters(Plan& plan, Estimate* costs, Rates rates) {
  unsigned tail = 0;
  for (int i = 0; i < Plan::size; ++i) {
    auto& a = plan.actions[i];
    if (plan.skip[i]) continue;
    auto& e = costs[i];
    const auto& op = plan.kernel(i);
    const int w = a.args[1];
    const bool stem = op.kind == Op::convolution && RgbStem::pooled(plan, i);
    if (stem) {
      const int src = RgbStem::planar_source(plan, i, a.workers);
      if (src >= 0) {
        if (plan.slots[src].last_use != std::size_t(a.args[0]) || plan.first_reader[src] != a.args[0]) {
          plan.fits = false;
          return 0;
        }
        plan.actions[src].storage_bytes = plan.volumes[src] * RgbStem::planar_sample_bytes;
      }
    }
    bool bias = false;
#ifdef SONIC_BF16_FC
    if (op.kind == Op::add && op.rank() == 2 && !a.split && w >= 0 && plan.nodes[w].rank() == 1 &&
        plan.width(w) == plan.width(i) && plan.width(w) % 8 == 0 && plan.nodes[a.args[0]].kind == Op::matmul) {
      const int rhs = plan.actions[a.args[0]].args[1];
      bias = rhs >= 0 && plan.actions[rhs].storage_bytes;
    }
#endif
    if (w < 0 || (!a.packed_rhs && !bias) || !plan.actions[w].preload ||
        plan.first_reader[w] != i || plan.slots[w].last_use != std::size_t(i)) {
      if (stem || a.stream) plan.fits = false;
      continue;
    }
    auto& input = plan.actions[w];
    const Count raw = plan.volumes[w] * 4;
    if (stem) {
      input.storage_bytes = RgbStem::pooled_filter_bytes;
      input.bfp_columns = RgbStem::channels;
      input.bfp_depth = RgbStem::pooled_pitch;
      input.bfp_group_tiles = input.bfp_columns * input.bfp_depth / 256;
    } else if (a.stream) {
      const auto block = a.channel_teams > 1 ? blocking::team_block(plan, i, a.blocking, a.channel_teams)
                                            : blocking::block(a.blocking, true);
      const unsigned channels = plan.width(a.args[0]);
      const unsigned width = plan.width(i) / a.channel_teams;
      if (!a.cut_strips || channels % 16 || width % 16 || (a.channel_teams > 1 && width != block.columns)) {
        plan.fits = false;
        return 0;
      }
      // A packed exponent prefix covers a fixed set of columns. Split
      // only between spatial strips, never inside a column group.
      if (a.channel_teams == 1 && !a.retain_words && !a.consume_words) {
        a.cut_strips = StreamLayout::spatial_cut;
        const Count strips = round_up_div(plan.volumes[i] / width, 8);
        if (round_up_div(strips, a.workers) * 8 * width > StreamLayout::output_tiles * 128)
          a.defer_stores = false;
      }
      input.bfp_columns = std::min<unsigned>(width, block.columns);
      const bool shift = (a.channel_teams > 1 || (a.replica_bytes && channels == 64)) &&
        StreamLayout::shift_window(channels, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, width);
      const unsigned pitch = shift ? channels :
        StreamLayout::input_pitch(block.rows, channels, op.kh, op.kw, a.tiled_input);
      input.bfp_depth = a.replica_bytes && !a.tiled_input && input.bfp_columns <= 64 ?
                         std::min(pitch, 1024u) : StreamLayout::depth;
      input.storage_bytes = raw / 64 * 17;
      if (a.replica_bytes) {
        const unsigned compact = a.replica_bytes / 64 * 17;
        const Count saved = Count(a.replica_bytes - compact) * a.workers;
        e.local_bytes -= saved;
        e.noc_bytes -= saved;
        a.replica_bytes = compact;
        tail = std::max(tail, compact);
      }
#ifdef SONIC_BF16_FC
    } else if (bias || (op.kind == Op::matmul && a.row_input && !a.broadcast_lhs && !a.pooled_projection &&
               !a.flash && !a.split && plan.nodes[w].rank() == 2)) {
      input.storage_bytes = raw / 2;
#endif
    } else {
      continue;
    }
    Estimate before, after;
    const Count bytes = input.storage_bytes;
    plan.cached_input_bytes -= raw - bytes;
    for (auto [transfer, n] : {std::pair{&before, raw}, std::pair{&after, bytes}}) {
      transfer->dram(false, input.preload - 1, n, n);
      if (a.packed_rhs) transfer->packed_ports(input.preload - 1, input.address, n, 1);
    }
    e.dram_read_bytes -= raw - bytes;
    e.noc_bytes -= raw - bytes;
    for (unsigned bank = 0; bank < 8; ++bank) {
      e.reads[bank] -= before.reads[bank] - after.reads[bank];
      e.port1[bank] -= before.port1[bank] - after.port1[bank];
    }
    e.rescore_transfers(a.workers, rates);
  }
  return tail;
}
}  // namespace sonic::blackhole
