#pragma once

#include "blackhole_bfp_order.hpp"
#include "blackhole_estimate.hpp"

namespace sonic::blackhole::folded_cost {

// Empirical warm-forward model for the folded HiFi2 image schedule.
// Training data, units and limitations are in docs/blackhole/calibration.md.
// Keep this separate from the generic launch cost and the issue floor.
constexpr bool calibrated(Rates r, unsigned tiles, unsigned workers) {
  return tiles == 2 && workers == folded_workers && r.fidelity_phases == 2 &&
         r.mma_cycles == 8 && r.scalar_cycles == 1 && r.dram_bytes_per_cycle == 48 &&
         r.noc_bytes_per_cycle == 32 && r.sync_cycles == 32 && r.firmware_percent == 100;
}

// Both observers see the same schedule and issue floor. Only the exposed
// costs differ. Keep the original estimate available for trace comparisons.
enum class Profile { original, pipeline };

// One chunk holds eight pixels by sixteen channels. Each term is the
// exposed cost after overlap, so these rates are not peak bandwidths.
struct Convolution {
  Count peak_mma, channels, width, columns, partial_tiles, taps, stride, waves;
  Count source_chunks, replica_bytes;
  bool multicast, shared_input, planar;

  constexpr Count cycles(Profile profile = Profile::original) const {
    const Count depth = channels / 16 * taps;
    const Count output = peak_mma / depth;
    const Count strips = output / (width / 16);
    const Count input = strips * (channels / 16);
    const Count partials = partial_tiles ? round_up_div(depth, partial_tiles) : 0;
    const bool pipeline = profile == Profile::pipeline;
    Count cost = 2 * peak_mma;
    // In the pipeline fit a wave contributes a fixed launch cost. Most
    // BF16 partial traffic overlaps the reduction (0.075 cycle per chunk).
    cost += pipeline ? 1825 * waves + (540 + 3 * partials) * output / 40
                     : (37 + 7 * partials) * output / 2;
    if (planar) cost += (pipeline ? 11 : 19) * output;
    if (multicast) cost += pipeline ? 8700 + replica_bytes / 32 : 14200 + 3 * replica_bytes / 64;
    if (taps == 9) {
      // Expand each unique input once. Each 64-pixel panel then
      // gathers a window whose area grows with the squared stride.
      const Count panels = waves * round_up_div(strips / waves, 8) * (width / columns);
      cost += pipeline ? 22 * source_chunks + (83 + 12 * stride * stride) * input
                       : 31 * source_chunks + (89 + 21 * stride * stride) * input + 512 * panels;
      // The paired training kernels used a 32-channel reduction. A
      // one-face MOP shortens the dispatch gaps at the same issue floor.
      if (bfp_reduction_step(3, channels, partial_tiles) == 16)
        cost -= std::min(cost - 2 * peak_mma, 4 * peak_mma / 5);
    } else {
      if (shared_input) cost += (pipeline ? 14 : 26) * input;
      if (stride == 2) cost += pipeline ? 7050 + 14 * source_chunks : 9900 + 10 * source_chunks;
    }
    return cost;
  }
};

constexpr Count residual(Count chunks, Count filter_bytes, unsigned teams, Profile profile = Profile::original) {
  // The next projection's filter arrives concurrently with the add.
  if (profile == Profile::pipeline) {
    const Count transfer = filter_bytes ? 3000 + filter_bytes / (teams <= 4 ? 48 : 80) : 0;
    return std::max(1000 + 11 * chunks, transfer);
  }
  const Count transfer = filter_bytes ? 500 + filter_bytes / (teams <= 4 ? 17 : 22) : 0;
  return std::max(680 + 13 * chunks, transfer);
}

// The spare bank hides the grouped seed read and its barrier. The
// subsequent peer exchange remains exposed. Estimate the busiest
// reader's 4 KiB stripes plus fixed launch costs.
constexpr Count seed_cycles(Count bytes, unsigned group, Profile profile = Profile::original) {
  const auto stripes = round_up_div(bytes, 4096 * group);
  return profile == Profile::pipeline ? 2070 + 68 * stripes : 1910 + 128 * stripes;
}

// Each classifier worker reads a single BF16 panel and bias, followed
// by all BFP8_B means. One completion round covers each group's logits.
constexpr Count classifier(Count peak_mma, Count channels, Count classes, Count groups,
                           Profile profile = Profile::original) {
  const Count local = 16 * channels * 2 + 32 + peak_mma * 144;
  const Count owner = round_up_div(classes, 16) * folded_mean_stripe * 144;
  return 47 * peak_mma + std::max(local, owner) / (profile == Profile::pipeline ? 61 : 32) + 340 * groups;
}

template <int Size>
struct Prediction {
  Count total{}, operations[Size]{};
};

template <Profile profile = Profile::original, class Plan>
consteval auto predict(const Plan& p, const Estimate* ops) {
  Prediction<Plan::size> result;
  constexpr bool pipeline = profile == Profile::pipeline;
  constexpr unsigned images = 16, workers = folded_workers;
  constexpr unsigned first = RgbStem::first_wave(images, workers);
  constexpr Count passes = images / first;
  constexpr Count peak_rows = round_up_div(first * RgbStem::stem_width, workers);
  const auto filters = folded_filters(p);
  for (int i = 0; i < Plan::size; ++i) {
    if (p.skip[i]) continue;
    const auto& a = p.actions[i];
    const auto& op = ops[i];
    auto& cycles = result.operations[i];
    if (a.stream) {
      const auto& k = p.kernel(i);
      const unsigned src = a.args[0], channels = p.width(src);
      const unsigned width = p.width(i) / a.channel_teams;
      const auto waves = folded_waves(images, k.kh, k.sh, channels, width, a.channel_teams);
      const auto group = StreamLayout::replica_group(a.workers, a.channel_teams, a.replica_bytes);
      cycles = Convolution{op.max_mma_per_core, channels, width, p.actions[a.args[1]].bfp_columns,
                           bfp_partial_tiles(p, i), unsigned(k.kh * k.kw), unsigned(k.sh), waves,
                           2 * p.volumes[src] / (128 * workers), a.replica_bytes,
                           group > 1, a.channel_teams > 1, p.nodes[src].kind == Op::pool}.cycles(profile);
      if (filters.op[i].prefetched && group > 1) cycles -= seed_cycles(a.replica_bytes, group, profile);
    } else if (a.local_residual) {
      const Count chunks = 8 * round_up_div(2 * p.volumes[i], 8 * 128 * workers);
      const auto& next = a.replica_for < 0 ? a : p.actions[a.replica_for];
      cycles = residual(chunks, next.replica_bytes, next.channel_teams, profile);
    } else if (RgbStem::selected(p, i)) {
      // Charge the mutable BF16 image read and one setup per stem wave.
      const Count read = images * 3 * 224 * 224 * 2 / (8 * (pipeline ? 40 : 48));
      const Count work = peak_rows * (RgbStem::stem_width / 8) * RgbStem::pooled_mma;
      cycles = read + passes * (pipeline ? 11700 + 6 * work : 10240 + 8 * work);
    } else if (p.nodes[i].kind == Op::pool) {
      constexpr Count pairs = round_up_div(peak_rows, 2);
      cycles = passes * (pipeline ? 2700 + 4300 * pairs : 1000 + 4800 * pairs);
    } else if (a.spatial_mean_tile) {
      cycles = (pipeline ? 68 : 44) * op.max_mma_per_core;
    } else if (op.mma) {
      cycles = classifier(op.max_mma_per_core, p.width(a.args[0]), p.width(i), images / 8, profile);
    }
    result.total += cycles;
  }
  return result;
}

}  // namespace sonic::blackhole::folded_cost
