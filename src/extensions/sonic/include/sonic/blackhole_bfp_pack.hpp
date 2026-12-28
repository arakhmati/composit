#pragma once

namespace sonic::blackhole {

// Compress contiguous 8x16 FP32 chunks in L1. Each 144-byte BFP8_B
// chunk starts with eight row exponents and eight padding bytes,
// followed by 128 sign/magnitude bytes in the original order.
// Buffers must be 16-byte aligned and either disjoint or identical.
extern "C" void bh_compress_bfp8(const float* src, float* dst, unsigned chunks);

}  // namespace sonic::blackhole
