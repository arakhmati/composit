#pragma once

namespace sonic::blackhole {

// Expand contiguous 8x16 chunks in L1. BFP8_B, BF16 and FP32 chunks use
// 144, 256 and 512 bytes respectively. Buffers must be 16-byte aligned
// and either disjoint or identical, with room for the expanded result.
extern "C" void bh_expand_bfp8(const float* src, float* dst, unsigned chunks);
extern "C" void bh_expand_bf16(const float* src, float* dst, unsigned chunks);
extern "C" void bh_bfp8_to_bf16(const float* src, float* dst, unsigned chunks);

}  // namespace sonic::blackhole
