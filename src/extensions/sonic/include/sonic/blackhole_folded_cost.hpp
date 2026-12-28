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
  Count handoff_chunks{};
  bool prepared{}, local_samples{};

  constexpr Count cycles(Profile profile = Profile::original) const {
    const Count depth = channels / 16 * taps;
    const Count output = peak_mma / depth;
    const Count strips = output / (width / 16);
    const Count input = strips * (channels / 16);
    const Count partials = partial_tiles ? round_up_div(depth, partial_tiles) : 0;
    Count cost = 2 * peak_mma;
    if (profile == Profile::pipeline) {
      // Fit the dispatch and pack work left exposed by the paired
      // epilogue. Charge the grouped seed here. The scheduler removes
      // that term when its producer overlaps the seed transfer.
      // Splitting bias and final packing hides two cycles per output.
      // A producer that owns the halo still packs on the unpack hart.
      cost += 4500 * waves + (handoff_chunks ? 8 : 6) * output + 13 * partials * output / 3;
      if (planar) cost += 3 * output;
      if (handoff_chunks) cost += 1050 + 10 * handoff_chunks;
      if (multicast)
        cost += 2070 + 68 * round_up_div(replica_bytes, 4096 * 10) + 920 + replica_bytes / 64;
      if (taps == 9) {
        cost += (3 + 18 * stride * stride) * input;
        // A ready halo saves its expansion and the grid rendezvous.
        if (prepared) cost -= std::min(cost - 2 * peak_mma, 3080 + source_chunks);
        else cost += 10 * source_chunks;
        if (bfp_reduction_step(3, stride, channels, partial_tiles) == 32) cost += 14 * peak_mma / 25;
      } else {
        if (shared_input) cost += 8 * input;
        if (stride == 2) cost += local_samples ? 1700 + 9 * source_chunks : 19 * source_chunks;
      }
      return cost;
    }
    cost += (37 + 7 * partials) * output / 2;
    if (planar) cost += 19 * output;
    if (multicast) cost += 14200 + 3 * replica_bytes / 64;
    if (taps == 9) {
      const Count panels = waves * round_up_div(strips / waves, 8) * (width / columns);
      cost += 31 * source_chunks + (89 + 21 * stride * stride) * input + 512 * panels;
      if (bfp_reduction_step(3, stride, channels, partial_tiles) == 16)
        cost -= std::min(cost - 2 * peak_mma, 4 * peak_mma / 5);
    } else {
      if (shared_input) cost += 26 * input;
      if (stride == 2) cost += 9900 + 10 * source_chunks;
    }
    return cost;
  }
};

constexpr Count residual(Count chunks, Count filter_bytes, unsigned teams, Profile profile = Profile::original) {
  // The next projection's filter arrives concurrently with the add.
  if (profile == Profile::pipeline) {
    const Count transfer = filter_bytes ? 2500 + filter_bytes / 80 : 0;
    return std::max(1000 + 7 * chunks, transfer);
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
  return (profile == Profile::pipeline ? 33 : 47) * peak_mma + std::max(local, owner) / (profile == Profile::pipeline ? 61 : 32) + 340 * groups;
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
      const auto handoff = folded_handoff(images, k.kh, k.sh, p.nodes[i].kind == Op::relu);
      const auto local = k.kh == 1 && k.sh == 2 && ResidualLayout(2 * p.volumes[src] / channels, channels).teams;
      cycles = Convolution{op.max_mma_per_core, channels, width, p.actions[a.args[1]].bfp_columns,
                           bfp_partial_tiles(p, i), unsigned(k.kh * k.kw), unsigned(k.sh), waves,
                           2 * p.volumes[src] / (128 * workers), a.replica_bytes,
                           group > 1, a.channel_teams > 1, p.nodes[src].kind == Op::pool,
                           handoff ? 2 * p.volumes[i] / (128 * workers) : 0,
                           folded_prepared(images, k.kh), local}.cycles(profile);
      if (filters.op[i].prefetched && group > 1) cycles -= seed_cycles(a.replica_bytes, group, profile);
    } else if (a.local_residual) {
      const ResidualLayout layout(2 * p.volumes[i] / p.width(i), p.width(i));
      const Count chunks = layout.teams ? layout.owned(0) : 8 * round_up_div(2 * p.volumes[i], 8 * 128 * workers);
      const auto& next = a.replica_for < 0 ? a : p.actions[a.replica_for];
      cycles = residual(chunks, next.replica_bytes, next.channel_teams, profile);
    } else if (RgbStem::selected(p, i)) {
      // Charge the mutable BF16 image read and one setup per stem wave.
      const Count read = images * 3 * 224 * 224 * 2 / (8 * (pipeline ? 40 : 48));
      const Count work = peak_rows * (RgbStem::stem_width / 8) * RgbStem::pooled_mma;
      cycles = read + passes * (pipeline ? 10500 + 5 * work : 10240 + 8 * work);
    } else if (p.nodes[i].kind == Op::pool) {
      constexpr Count pairs = round_up_div(peak_rows, 2);
      cycles = passes * (pipeline ? 2500 + 2800 * pairs : 1000 + 4800 * pairs);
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
