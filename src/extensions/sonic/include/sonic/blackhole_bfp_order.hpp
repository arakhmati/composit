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
  if (kh == 3) {
    const bool narrow = channels >= 512 && width < 64;
    return narrow || (stride == 2 && channels == 256) ? 2 : 1;
  }
  return channels == 1024 && (stride == 2 || width <= 64) ? 2 : 1;
}

inline constexpr unsigned folded_workers = 120;

// Keep a complete residual block where its expansion was computed.
// Both paired stages split 64-pixel blocks in the same 6/7 ratio.
// A worker owns [block][channel panel][eight 8x16 chunks]. At 56x56
// the next 1x1 reads this directly. At 28x28 it gathers four pieces.
struct ResidualLayout {
  unsigned teams, members, panels, blocks, extra;
  constexpr ResidualLayout(unsigned pixels, unsigned channels)
      : teams(pixels == 16 * 56 * 56 && channels == 256 ? 1 :
              pixels == 16 * 28 * 28 && channels == 512 ? 4 : 0),
        members(teams ? folded_workers / teams : 0), panels(teams ? channels / 16 / teams : 0),
        blocks(pixels / 64), extra(teams ? blocks % members : 0) {}

  constexpr unsigned first_block(unsigned rank) const {
    return rank * 6 + (rank < extra ? rank : extra);
  }
  constexpr unsigned owned(unsigned worker) const {
    return (6 + (worker % members < extra)) * panels * 8;
  }
  struct Address { unsigned owner, chunk; };
  constexpr Address locate(unsigned block, unsigned panel) const {
    const unsigned cut = extra * 7;
    const auto rank = block < cut ? block / 7 : extra + (block - cut) / 6;
    const auto at = block < cut ? block % 7 : (block - cut) % 6;
    return {panel / panels * members + rank, (at * panels + panel % panels) * 8};
  }
};

// Cut at whole or half SRAM stripe boundaries when the last panel
// also ends on a stripe. Only deep contractions favor whole stripes.
constexpr unsigned folded_strip_step(unsigned rows, unsigned kh, unsigned stride,
                                     unsigned channels, unsigned workers, unsigned outputs) {
  if (kh == 1 && (ResidualLayout(rows, outputs).teams ||
                  (stride == 1 && ResidualLayout(rows, channels).teams == 1))) return 8;
  // All stride-one windows span 1, 2, 4 or 8 rows per 56 pixels.
  // A complete row can use a burst in place of one unpack per pixel.
  if (kh == 3 && stride == 1 && rows % 56 == 0) return 7;
  if (kh != 1 || stride != 1 || rows % 64) return 1;
  // A whole stripe can add four extra strips on the busiest worker.
  // Keep it only when the half-stripe schedule has the same peak.
  const auto half_stripes = (rows / 32 + workers - 1) / workers;
  return channels >= 512 && rows / 64 >= workers && half_stripes % 2 == 0 ? 8 : 4;
}

// A grouped peer exchange has one channel team. Image::split gives
// each block to one of the first workers when the grid is underfilled.
// Later workers still send seeds, but have no first unpack to drain ID 12.
constexpr unsigned folded_peer_blocks(unsigned batch, unsigned rows, unsigned kh, unsigned stride,
                                      unsigned channels, unsigned outputs) {
  const auto waves = folded_waves(batch, kh, stride, channels, outputs, 1);
  const auto step = folded_strip_step(rows / waves, kh, stride, channels, folded_workers, outputs);
  return rows / waves / (8 * step);
}

// The validated block has exactly one rectified 1x1 reduction
// immediately before each 3x3. Paired batches can publish its
// rounded panels directly to the padded spatial input banks.
constexpr bool folded_handoff(unsigned batch, unsigned kh, unsigned stride, bool relu) {
  return batch == 16 && kh == 1 && stride == 1 && relu;
}
constexpr bool folded_prepared(unsigned batch, unsigned kh) {
  return batch == 16 && kh == 3;
}

// Number of 144-byte mean tiles served by one classifier SRAM owner.
inline constexpr unsigned folded_mean_stripe = 8;
constexpr unsigned bfp_readers(unsigned kh, unsigned channels) {
  return kh == 1 && channels >= 256 ? 2 : 1;
}

// A single MOP retires both HiFi2 phases of one 16-channel face.
// At depth 512 the stride-one windows use this order. The other
// grouped filters keep pairs of faces to preserve validation accuracy.
constexpr unsigned bfp_reduction_step(unsigned kh, unsigned stride, unsigned channels, unsigned partial_tiles) {
  if (kh == 1) return 16;
  if (!partial_tiles || channels < 128) return 32;
  return channels <= 256 || (channels == 512 && stride == 1) ? 16 : 32;
}

// A 32-column 3x3x512 filter fits the alternate slot. The paired
// spatial schedule uses the larger primary slot for 64 columns.
inline constexpr unsigned folded_alternate_bytes = 9 * 512 * 32 / 16 * 17;

// A prefetch can overlap one operation. The producer's grid barrier
// makes every worker's seed visible before peers read it. The normal
// filter slot is reusable only when the live filter is in the spare
// bank. A residual with a dedicated replica already owns the next slot.
struct FoldedFilter {
  int next{-1};
  bool prefetched{}, alternate{}, direct{};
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
    if (producer.local_residual && producer.replica_for == i) {
      schedule.op[i].direct = true;
      continue;
    }
    if (!producer.stream && !producer.local_residual) continue;
    if (!plan.barrier_after(from)) continue;
    // A direct replica (including a residual's preload) can use the
    // alternate slot, leaving the primary slot for a wider successor.
    if (producer.stream && !schedule.op[from].prefetched && producer.replica_bytes <= folded_alternate_bytes &&
        consumer.replica_bytes > folded_alternate_bytes)
      schedule.op[from].alternate = true;
    const bool spare = !schedule.op[from].alternate;
    if (spare && consumer.replica_bytes > folded_alternate_bytes) continue;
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
