#pragma once

namespace sonic::blackhole {

// Three 16-byte-aligned L1 buffers of packed 8x16 BFP8_B chunks.
// The output may replace either input. Partial overlaps are not supported.
extern "C" void bh_residual_bfp8(const float* lhs, const float* rhs, float* dst, unsigned chunks);

// Run on TRISCs 0, 1 and 2 respectively for a resident residual.
// Supply 1..1820 local chunks. The launch must start with both Dst
// semaphores empty and ends when all three functions return.
extern "C" void bh_add_read(const float* lhs, unsigned chunks);
extern "C" void bh_add_math(const float* rhs, unsigned chunks);
extern "C" void bh_add_pack(float* output, unsigned chunks);

}  // namespace sonic::blackhole
