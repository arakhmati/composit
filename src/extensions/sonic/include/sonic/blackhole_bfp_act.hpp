#pragma once

namespace sonic::blackhole {

// Expand contiguous 8x16 chunks in L1. BFP8_B, BF16 and FP32 chunks use
// 144, 256 and 512 bytes respectively. Buffers must be 16-byte aligned
// and either disjoint or identical, with room for the expanded result.
extern "C" void bh_expand_bfp8(const float* src, float* dst, unsigned chunks);
extern "C" void bh_expand_bf16(const float* src, float* dst, unsigned chunks);
extern "C" void bh_bfp8_to_bf16(const float* src, float* dst, unsigned chunks);

// Replay the disjoint case for a spatial convolution. The source is
// preserved. The expanded bank stays live through halo assembly.
extern "C" void bh_halo_expand(const float* input, float* expanded, unsigned count);

}  // namespace sonic::blackhole
