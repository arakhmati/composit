#pragma once

namespace sonic::blackhole {

// Call on TRISC0 after bh_bfp_reduce_math on TRISC1. Keep TRISC1/2
// idle until this returns. Consume both ready Dst halves as needed.
// Both L1 addresses are 16-byte aligned. Bias stores one exponent per
// group of 16 channels, padded to 16 bytes, followed by nc BFP8_B codes.
// Output is [nc / 16, strips, 144 bytes], one 8x16 chunk per strip.
// nc is a multiple of 16 in [16, 128], strips is in [1, 8].
extern "C" void bh_bias_bfp8(float* output, const float* bias, unsigned nc, bool relu, unsigned strips);

}  // namespace sonic::blackhole
