#pragma once

#include "blackhole_split.hpp"

namespace sonic::blackhole {

// One call per block on TRISC1 and TRISC2. TRISC0 supplies slice_tiles
// K tiles at a time (the last slice may be shorter), low 64 columns
// before high columns in each slice. Up to eight 8-row strips and eight
// 16-column panels fit the two BF16 Dst halves. The caller waits
// for both pipes before reusing Dst or switching the accumulator format.
// The folded K=32 path pairs consecutive faces. Both K counts must be even.
extern "C" void bh_bfp_reduce_math(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles);
// Complete both HiFi2 phases on each 16-channel face before advancing K.
// The 256-column single-slice schedule retains two adjacent 64-column
// groups in each Dst half. Only bh_staged_bias consumes that layout.
extern "C" void bh_bfp_reduce_math_k16(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles);

extern "C" void bh_bfp_reduce_pack(float* out, unsigned columns, unsigned strips);

// Same ordering as bh_bfp_reduce_math_k16. Nonzero block reuses
// TRISC1's recorded panel and matrix address modes from block zero.
extern "C" void bh_bfp_reduce_stream(unsigned tiles, unsigned columns, unsigned strips,
                                     unsigned slice_tiles, unsigned block);

}  // namespace sonic::blackhole
