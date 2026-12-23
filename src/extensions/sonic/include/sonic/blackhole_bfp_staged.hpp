#pragma once

namespace sonic::blackhole {

// TRISC0 epilogues after the final unpack. Bias is one padded
// exponent header plus nc codes. The other buffers are [nc/16, strips]
// chunks of 8x16, with distinct 16-byte-aligned bases. nc is a multiple
// of 16 in [16, 128], strips is in [1, 8]. Output is 144 bytes per chunk.

// Consume the Dst semaphores and quantize the signed sums to BFP8_B
// before adding bias. The temporary uses a single 16-byte-aligned
// exponent prefix (eight bytes per chunk, rounded up once) followed
// by 128 mantissa bytes per chunk. A 144-byte chunk budget suffices.
// This entry also accepts nc=256 for a pair of 128-channel blocks.
// Its two bias headers and payloads are consecutive 144-byte records.
extern "C" void bh_staged_bias(float* output, const float* bias, unsigned nc, bool relu, unsigned strips,
                               float* partial);

// The split entry points have the same rounding boundary. TRISC2
// captures both Dst halves as they become ready. TRISC0 finishes only
// after signed capture and math have both drained for this block.
extern "C" void bh_staged_capture(float* partial, unsigned nc, unsigned strips);
extern "C" void bh_staged_finish(float* output, const float* bias, unsigned nc, bool relu,
                                 unsigned strips, const float* partial);

// Read completed BF16 partials (256 bytes per chunk) directly from L1.
// No Dst semaphores are involved.
extern "C" void bh_partial_bias(float* output, const float* bias, unsigned nc, bool relu, unsigned strips,
                                const float* partial);

}  // namespace sonic::blackhole
