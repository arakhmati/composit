#pragma once

#include "blackhole_estimate.hpp"
#include "blackhole_bfp_order.hpp"

namespace sonic::blackhole {

// A folded operand is private to its convolution. Only its BFP8_B
// coefficients reach the device. The other constants remain host inputs.
template <class Plan>
consteval void charge_input(Plan& plan, Estimate& e, int w, Count bytes, unsigned workers, Rates rates) {
  auto& input = plan.actions[w];
  if (!input.preload) {
    plan.fits = false;
    return;
  }
  const Count raw = plan.volumes[w] * 4;
  plan.cached_input_bytes -= raw - bytes;
  Estimate before, after;
  for (auto [transfer, n] : {std::pair{&before, raw}, std::pair{&after, bytes}}) {
    if (!n) continue;
    transfer->dram(false, input.preload - 1, n, n);
    if (plan.packed_input[w]) transfer->packed_ports(input.preload - 1, input.address, n, 1);
  }
  e.dram_read_bytes -= raw - bytes;
  e.noc_bytes -= raw - bytes;
  for (unsigned bank = 0; bank < 8; ++bank) {
    e.reads[bank] -= before.reads[bank] - after.reads[bank];
    e.port1[bank] -= before.port1[bank] - after.port1[bank];
  }
  e.rescore_transfers(workers, rates);
  if (!bytes) input.preload = input.readers = 0;
  else input.storage_bytes = bytes;
}

#ifdef SONIC_BFP8_FOLDED
template <class Plan>
consteval bool fold_normalization(Plan& p, Estimate& e, int i, Rates rates) {
  auto& a = p.actions[i];
  const auto [src, w, mean, inv, gain, bias] = a.args;
  if (a.convolution < 0 || inv < 0 || !p.actions[inv].prepare_norm) return false;
  const int var = p.actions[inv].args[0], epsilon = p.actions[inv].args[1];
  for (int j : {w, mean, gain, bias, var}) {
    if (j < 0 || p.nodes[j].weight_slot < 0 || p.first_reader[j] != int(p.slots[j].last_use)) return false;
  }
  // The scalar epsilon is checked at invocation against its compile value.
  p.skip[inv] = true;
  p.actions[var].readers = p.actions[epsilon].readers = 0;
  for (int id : {mean, gain}) charge_input(p, e, id, 0, a.workers, rates);
  const unsigned n = p.width(i), block = p.actions[w].bfp_columns;
  charge_input(p, e, bias, n + round_up_div(n, block) * 16, a.workers, rates);
  return p.fits;
}

// Allocate whole rounds of worker pages for physical activation shards.
// Pool and head addressing use the regular linear tensor layout. The
// packed tensors use 144-byte chunks in eight-chunk stripes per worker.
template <class Plan>
consteval void pack_folded_activations(Plan& p) {
  constexpr auto page = Plan::stripe * Plan::cores;
  std::array<arena::node, Plan::size> live{};
  for (int i = 0; i < Plan::size - 1; ++i) {
    const auto& a = p.actions[i];
    if (p.skip[i] || p.nodes[i].kind == Op::Input) continue;
    auto& slot = p.slots[i];
    if (a.stream || a.local_residual) {
      const auto stripes = round_up_div(p.volumes[i] * folded_tiles_per_pass(p.batch_tiles), 128 * 8 * p.cores);
      const ResidualLayout layout(p.volumes[i] * folded_tiles_per_pass(p.batch_tiles) / p.width(i), p.width(i));
      const auto peak = layout.teams ? layout.owned(0) : stripes * 8;
      slot.bytes = round_up_div(peak * 144, p.stripe) * page;
    }
    live[i] = {round_up_div(slot.bytes, page) * page, slot.last_use, -1};
    if (!a.local_residual) continue;
    for (int src : {a.args[0], a.args[1]}) {
      if (src < 0 || p.slots[src].last_use != std::size_t(i) || p.slots[src].bytes != slot.bytes) continue;
      const int owner = live[src].reuse_from < 0 ? src : live[src].reuse_from;
      live[i].reuse_from = owner;
      live[owner].last_use = std::max(live[owner].last_use, slot.last_use);
      break;
    }
  }
  const auto layout = arena::plan<~0uz>(live, 0);
  p.sram_bytes = layout.required_bytes / p.cores;
  for (int i = 0; i < Plan::size; ++i)
    if (live[i].bytes) p.actions[i].address = p.local + layout.offsets[i];
}
#endif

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
#ifdef SONIC_BFP8_FOLDED
    if (op.kind == Op::convolution && !stem && !a.stream) {
      plan.fits = false;
      return 0;
    }
#endif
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
#ifdef SONIC_BFP8_FOLDED
      // Compact filters let a team cover more columns for the same
      // replica budget. A wider team shares its gathered halo across
      // the two halves of Dst. Retain smaller cuts when already local.
      const unsigned k = plan.width(a.args[0]) * op.kh * op.kw;
      const bool wide = Plan::reuse_storage && op.kh == 3 && plan.width(a.args[0]) == 512 && plan.batch_tiles == 2;
      const unsigned budget = (wide ? 2 : 1) * folded_alternate_bytes;
      while (a.channel_teams > 1) {
        unsigned nc = plan.width(i) / (a.channel_teams / 2);
        if (nc > 128 || k * nc / 16 * 17 > budget) break;
        a.channel_teams /= 2;
        a.blocking = 5;
      }
      // For a pointwise projection, compare the cost of fetching each
      // team's packed activation with replicating a smaller filter.
      // Split only when the new partition still needs one Dst block
      // and the busiest worker will do no more matrix work.
      if (op.kh == 1 && op.sh == 1 && a.channel_teams > 1 && plan.width(i) / a.channel_teams == 128) {
        const unsigned teams = a.channel_teams;
        const unsigned group = folded_tiles_per_pass(plan.batch_tiles);
        const unsigned strips = plan.volumes[i] / plan.width(i) / 8 * group;
        const auto busiest = [&](unsigned t) { return round_up_div(strips, a.workers / t); };
        const auto transfer = [&](unsigned t) {
          return Count(strips) * (k / 16) * 144 * t + raw / t / 64 * 17 * a.workers;
        };
        if (2 * teams <= a.workers && busiest(2 * teams) <= 8 &&
            busiest(2 * teams) <= 2 * busiest(teams) && transfer(2 * teams) < transfer(teams))
          a.channel_teams *= 2;
        // Two consecutive 128-column blocks can use the same input
        // bank. Merge adjacent teams when this saves a gather without
        // adding any Dst blocks on the critical path. Keep at least
        // two spatial blocks per worker to overlap reads with math.
        else if (group == 2 && teams >= 4 && k * 256 / 16 * 17 <= budget &&
                 busiest(teams / 2) > 8 &&
                 2 * round_up_div(busiest(teams / 2), 8) <= round_up_div(busiest(teams), 8))
          a.channel_teams /= 2;
      }
      const unsigned full = raw / a.channel_teams;
      e.local_bytes = e.local_bytes + Count(full) * a.workers - Count(a.replica_bytes) * a.workers;
      e.noc_bytes = e.noc_bytes + Count(full) * a.workers - Count(a.replica_bytes) * a.workers;
      a.replica_bytes = full;
#endif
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
#ifdef SONIC_BFP8_FOLDED
      // A paired team owns two independently packed Dst blocks.
      input.bfp_columns = std::min(input.bfp_columns, 128u);
#endif
      const bool shift = (a.channel_teams > 1 || (a.replica_bytes && channels == 64)) &&
        StreamLayout::shift_window(channels, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, width);
      const unsigned pitch = shift ? channels :
        StreamLayout::input_pitch(block.rows, channels, op.kh, op.kw, a.tiled_input);
      input.bfp_depth = a.replica_bytes && !a.tiled_input && input.bfp_columns <= 64 ?
                         std::min(pitch, 1024u) : StreamLayout::depth;
#ifdef SONIC_BFP8_FOLDED
      input.bfp_depth = bfp_slice_depth(op.kh, channels);
      a.tiled_input = a.tiled_output = false;
      a.retain_words = a.consume_words = a.sampled_bytes = 0;
      a.defer_stores = false;
#endif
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
    charge_input(plan, e, w, input.storage_bytes, a.workers, rates);
#ifdef SONIC_BFP8_FOLDED
    if ((stem || a.stream) && !fold_normalization(plan, e, i, rates)) {
      plan.fits = false;
      return 0;
    }
#endif
  }
#ifdef SONIC_BFP8_FOLDED
  if constexpr (Plan::reuse_storage) {
    if (plan.batch_tiles == 2) pack_folded_activations(plan);
  }
  // The 7x7 average uses one LoFi product per pair of columns for
  // each eight-image group. FC and the convolutions remain HiFi2.
  constexpr int last = Plan::size - 1;
  if (last < 2 || !plan.actions[last - 2].spatial_mean_tile) {
    plan.fits = false;
    return 0;
  }
  auto& mean = costs[last - 2];
  mean.mma = plan.volumes[last - 2] / 128 * 25;
  mean.max_mma_per_core = round_up_div(plan.volumes[last - 2] / 128, plan.cores) * 25;
  auto& output = plan.actions[last];
  output.storage_bytes = plan.volumes[last] * 2;
  auto& write = costs[last];
  write.dram_write_bytes -= output.storage_bytes;
  write.noc_bytes -= output.storage_bytes;
  Estimate padding;
  padding.dram(true, output.address + output.storage_bytes, output.storage_bytes, output.storage_bytes);
  for (unsigned bank = 0; bank < 8; ++bank) write.writes[bank] -= padding.writes[bank];
#endif
  return tail;
}
}  // namespace sonic::blackhole
