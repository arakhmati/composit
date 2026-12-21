#pragma once

namespace sonic::blackhole {

// A pair of eight-image tiles fits one FP32 tile's storage after
// packing. Keep an odd tile count on the original uniform schedule.
constexpr unsigned folded_tiles_per_pass(unsigned tiles) {
  return tiles % 2 ? 1 : 2;
}

// Split the widest halo reads and deep, narrow projections into
// two waves. Both reuse the prepared input and private filter. One
// barrier separates their NoC reads from the previous output stores.
constexpr unsigned folded_waves(unsigned batch, unsigned kh, unsigned stride,
                                unsigned channels, unsigned width, unsigned teams) {
  if (batch != 16) return 1;
  if (kh == 3) return channels >= 512 || (stride == 2 && channels >= 256) ? 2 : 1;
  if (channels == 512 && teams == 1) return 2;
  return channels == 1024 && (stride == 2 || width <= 64) ? 2 : 1;
}

// Cut at whole or half SRAM stripe boundaries when the last panel
// also ends on a stripe. Only deep contractions favor whole stripes.
constexpr unsigned folded_strip_step(unsigned rows, unsigned kh, unsigned stride,
                                     unsigned channels, unsigned workers) {
  if (kh != 1 || stride != 1 || rows % 64) return 1;
  // A whole stripe can add four extra strips on the busiest worker.
  // Keep it only when the half-stripe schedule has the same peak.
  const auto half_stripes = (rows / 32 + workers - 1) / workers;
  return channels >= 512 && rows / 64 >= workers && half_stripes % 2 == 0 ? 8 : 4;
}

// The folded emitter and its compile-time layout checks agree on the
// full Blackhole worker grid. Separate readers own disjoint panels.
inline constexpr unsigned folded_workers = 120;
// Number of 144-byte mean tiles served by one classifier SRAM owner.
inline constexpr unsigned folded_mean_stripe = 8;
constexpr unsigned bfp_readers(unsigned kh, unsigned channels) {
  return kh == 1 && channels >= 256 ? 2 : 1;
}

// A single MOP retires both HiFi2 phases of one 16-channel face.
// Pair faces at the narrowest width and for the grouped unpack.
constexpr unsigned bfp_reduction_step(unsigned kh, unsigned channels, unsigned partial_tiles) {
  return kh == 1 || (partial_tiles && channels >= 128 && channels <= 256) ? 16 : 32;
}

// Also overlap a full 3x3x512 filter for a 32-column team.
inline constexpr unsigned folded_alternate_bytes = 9 * 512 * 32 / 16 * 17;

// A prefetch can overlap one operation. The producer's grid barrier
// makes every worker's seed visible before peers read it. The normal
// filter slot is reusable only when the live filter is in the spare
// bank. A residual with a dedicated replica already owns the next slot.
struct FoldedFilter {
  int next{-1};
  bool prefetched{}, alternate{};
};

template <class Plan>
consteval auto folded_filters(const Plan& plan) {
  struct Schedule { FoldedFilter op[Plan::size]{}; } schedule;
  int prev = -1;
  for (int i = 0; i < Plan::size; ++i) {
    if (plan.skip[i]) continue;
    const int from = prev;
    prev = i;
    const auto& consumer = plan.actions[i];
    if (from < 0 || !consumer.stream) continue;
    const auto& producer = plan.actions[from];
    if (!producer.stream && !(producer.local_residual && producer.replica_for < 0)) continue;
    const bool spare = !schedule.op[from].alternate;
    if ((spare && consumer.replica_bytes > folded_alternate_bytes) || !plan.barrier_after(from)) continue;
    schedule.op[from].next = i;
    schedule.op[i].prefetched = true;
    schedule.op[i].alternate = spare;
  }
  return schedule;
}

// Match TTNN ResNet-50 partial storage boundaries. A single K
// block packs the signed BFP8_B result before bias. Multiple blocks
// accumulate their BF16 partials in SRAM. Return the block width in
// 16-channel faces, or zero for the single-block path.
constexpr unsigned bfp_partial_tiles(unsigned kh, unsigned stride, unsigned side,
                                     unsigned channels, unsigned outputs, bool first_window) {
  if (first_window) return 0;
  if (kh == 3) return channels == 512 ? 9 * (64 / 16) : 3 * (channels / 16);
  if (side == 7 || (side == 14 && (stride == 2 || outputs == 512)))
    return channels / (8 * 16);
  return 0;
}

// The final stage consumes all nine taps for each group of 64 input
// channels before advancing to the next group.
constexpr unsigned bfp_slice_depth(unsigned kh, unsigned channels) {
  if (kh == 3 && channels == 512) return 64;
  return channels <= 1024 ? channels : 1024;
}

template <class Plan>
constexpr unsigned bfp_partial_tiles(const Plan& plan, int i) {
  const int input = plan.actions[i].args[0];
  const auto& op = plan.kernel(i);
  const auto source = plan.actions[input].args[0];
  const bool first_window = op.kh == 3 && source >= 0 &&
      plan.nodes[source].kind == decltype(op.kind)::pool;
  return bfp_partial_tiles(op.kh, op.sh, op.dim(1), plan.width(input), plan.width(i), first_window);
}
}  // namespace sonic::blackhole
