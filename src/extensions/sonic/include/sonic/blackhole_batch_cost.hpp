#pragma once

#include "blackhole_bfp_order.hpp"
#include "blackhole_estimate.hpp"
#include "blackhole_prefetch.hpp"

namespace sonic::blackhole {

// The tile loop keeps the compiled SRAM layout. Only the image and output
// DRAM addresses advance. Count their true contiguous bank ranges instead
// of multiplying the first tile's (potentially partial) 64 KiB stripes.
consteval void batch_range(Estimate& op, unsigned address, Count bytes, unsigned tiles,
                           bool output, Count plane = 0) {
  Estimate first, all;
  first.dram(output, address, bytes, bytes);
  all.dram(output, address, bytes * tiles, bytes * tiles);
  auto& banks = output ? op.writes : op.reads;
  for (unsigned b = 0; b < 8; ++b) {
    const auto original = output ? first.writes[b] : first.reads[b];
    const auto expanded = output ? all.writes[b] : all.reads[b];
    banks[b] = banks[b] - original * tiles + expanded;
  }
  // The fused RGB stem alternates planes between the two DRAM ports.
  // Each tile starts at port zero even for an odd number of planes.
  if (plane) {
    // Bank phases repeat even if the number of images is very large.
    constexpr Count period = 8 * 65536;
    const auto phases = period / std::gcd(bytes, period);
    for (unsigned t = 1; t < tiles && t < phases; ++t) {
      const Count copies = 1 + (tiles - 1 - t) / phases;
      for (Count p = plane; p < bytes; p += 2 * plane) {
        for (unsigned b = 0; b < 8; ++b) {
          auto span = [&](Count addr) {
            return Estimate::bank_prefix(addr + plane, b) - Estimate::bank_prefix(addr, b);
          };
          op.port1[b] = op.port1[b] - copies * span(address + p) + copies * span(address + t * bytes + p);
        }
      }
    }
  }
}

template <class Plan>
consteval void batch_cost(Plan& plan, Estimate* operations, Rates rates) {
  constexpr int input = Plan::batch_input, output = Plan::size - 1;
  const unsigned tiles = plan.batch_tiles;
  bool changed[Plan::size]{};
  const auto pinned = pin_inputs(plan);
  plan.batch_arena = plan.sram_bytes;
  plan.sram_bytes = pinned.sram_bytes;
  for (int i = 0; i < Plan::size; ++i) {
    if (plan.skip[i]) continue;
    auto& op = operations[i];
    // Use binary doubling so a very large batch needs only log N steps.
    auto copy = op;
    for (auto n = tiles - 1; n; n >>= 1) {
      if (n & 1) op.accumulate(copy);
      if (n > 1) copy.accumulate(copy);
    }
  }

#ifdef SONIC_BFP8_FOLDED
  // Logical tiles share a replica and split their combined spatial
  // extent. Recompute the actual busiest worker for this partition.
  const unsigned group = folded_tiles_per_pass(tiles), passes = tiles / group;
  for (int i = 0; i < Plan::size; ++i) {
    const auto& a = plan.actions[i];
    if (!a.stream) continue;
    const auto& kernel = plan.kernel(i);
    const unsigned width = plan.width(i) / a.channel_teams;
    const auto waves = folded_waves(kernel.dim(0) * group, kernel.kh, kernel.sh,
                                     plan.width(a.args[0]), width, a.channel_teams);
    const unsigned rows = plan.volumes[i] / plan.width(i) * group / waves;
    const unsigned workers = a.workers / a.channel_teams;
    const unsigned channels = plan.width(a.args[0]);
    const auto step = folded_strip_step(rows, kernel.kh, kernel.sh, channels, workers, plan.width(i));
    const auto strips = round_up_div(rows / (8 * step), workers) * step;
    auto& op = operations[i];
    const Count saved = Count(tiles - passes) * a.replica_bytes * a.workers;
    op.local_bytes -= saved;
    op.noc_bytes -= saved;
    const Count barriers = Count(waves - 1) * passes * firmware::barrier_events(a.workers);
    op.sync_events += barriers;
    op.sync_cycles += barriers * rates.sync_cycles;
    op.max_mma_per_core = strips * (width / 16) * (channels / 16) * kernel.kh * kernel.kw * passes * waves;
    op.idle_mma_slots = op.max_mma_per_core * a.workers - op.mma;
    op.compute_cycles = op.max_mma_per_core * std::max<Count>(rates.mma_cycles, op.replay_words * rates.scalar_cycles)
                        + op.scalar_ops * rates.scalar_cycles;
    changed[i] = true;
  }
#endif

  // Frozen preloads moved to exclusive pages run once per launch. Remove
  // each extra copy at the op that originally paid for its first read.
  for (int i = 0; i < Plan::size; ++i) {
    auto& a = plan.actions[i];
    if (!pinned.actions[i].pinned) continue;
    changed[plan.first_reader[i]] = true;
    auto& op = operations[plan.first_reader[i]];
    const Count bytes = plan.input_bytes(i);
    Estimate once;
    once.dram(false, a.preload - 1, bytes, bytes);
    if (plan.packed_input[i]) once.packed_ports(a.preload - 1, a.address, bytes, 1);
    op.dram_read_bytes -= (tiles - 1) * bytes;
    op.noc_bytes -= (tiles - 1) * bytes;
    for (unsigned b = 0; b < 8; ++b) {
      op.reads[b] -= (tiles - 1) * once.reads[b];
      op.port1[b] -= (tiles - 1) * once.port1[b];
    }
    a = pinned.actions[i];
  }

  int reader = plan.first_reader[input];
  Count plane = 0;
  if (plan.skip[reader]) {
    reader = plan.first_reader[reader];
    if (!RgbStem::pooled(plan, reader) || RgbStem::planar_source(plan, reader, plan.actions[reader].workers) != input) {
      plan.fits = false;
      return;
    }
    plane = plan.input_bytes(input) / plan.nodes[input].dim(0) / 3;
  }
  changed[reader] = changed[output] = true;
  batch_range(operations[reader], plan.actions[input].address, plan.input_bytes(input), tiles, false, plane);
  batch_range(operations[output], plan.actions[output].address, plan.input_bytes(output), tiles, true);
  for (int i = 0; i < Plan::size; ++i) {
    if (!changed[i]) continue;
    operations[i].rescore_transfers(plan.actions[i].workers, rates);
  }
}
}  // namespace sonic::blackhole
