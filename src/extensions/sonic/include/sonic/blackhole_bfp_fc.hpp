#pragma once

namespace sonic::blackhole {

// One 8x16 classifier panel. Each K chunk pairs an 8x16 BFP8_B
// activation (144 bytes) with a 16x16 BF16 weight (512 bytes).
// Add a row of 16 BF16 biases and write one BFP8_B activation.
// Uses a 256-byte BF16 partial on the BRISC stack for L1 accumulation.
// All addresses are 16-byte aligned in L1. Run on BRISC after bh_init.
extern "C" void bh_bfp_fc(const float* lhs, const float* rhs, const float* bias, float* dst, unsigned k_chunks);

}  // namespace sonic::blackhole
