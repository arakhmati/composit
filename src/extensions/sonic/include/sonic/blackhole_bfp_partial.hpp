#pragma once

#include "blackhole_split.hpp"

namespace sonic::blackhole {

// TRISC1 consumes the same SrcA / SrcB stream as bh_bfp_reduce_math.
// A slice controls input order. A partial controls BF16 rounding and
// L1 accumulation, independently of the slice size. Both count K/16
// tiles. The final slice and partial may be shorter. All counts are
// positive, with up to eight strips and eight 16-column panels.
// Supply 256 bytes per panel and strip, aligned to 16 bytes. Each 8x16 result
// is contiguous, in panel then strip order. TRISC0 can call
// bh_partial_bias after unpack and math return.
// The folded K=32 path pairs consecutive faces. All three K counts must be even.
extern "C" void bh_partial_math(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles,
                                unsigned partial_tiles, float* partial);
// Complete both HiFi2 phases on each 16-channel face before advancing K.
extern "C" void bh_partial_math_k16(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles,
                                    unsigned partial_tiles, float* partial);

// Like the standalone variants, but reuse TRISC1's instructions
// and address modes within a sequence of blocks with the same K order.
extern "C" void bh_partial_stream(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles,
                                  unsigned partial_tiles, float* partial, unsigned block);
extern "C" void bh_partial_stream_k16(unsigned tiles, unsigned columns, unsigned strips, unsigned slice_tiles,
                                      unsigned partial_tiles, float* partial, unsigned block);

}  // namespace sonic::blackhole
