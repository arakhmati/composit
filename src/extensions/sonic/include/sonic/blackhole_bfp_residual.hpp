#pragma once

namespace sonic::blackhole {

// Three 16-byte-aligned L1 buffers of packed 8x16 BFP8_B chunks.
// The output may replace either input. Partial overlaps are not supported.
extern "C" void bh_residual_bfp8(const float* lhs, const float* rhs, float* dst, unsigned chunks);

}  // namespace sonic::blackhole
