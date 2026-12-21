#pragma once

namespace sonic::blackhole {

// The folded emitter and its compile-time layout checks agree on the
// full Blackhole worker grid. Separate readers own disjoint panels.
inline constexpr unsigned folded_workers = 120;
constexpr unsigned bfp_readers(unsigned kh, unsigned channels) {
  return kh == 1 && channels >= 256 ? 2 : 1;
}

// Also overlap a full 3x3x512 filter for a 32-column team.
inline constexpr unsigned folded_alternate_bytes = 9 * 512 * 32 / 16 * 17;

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
