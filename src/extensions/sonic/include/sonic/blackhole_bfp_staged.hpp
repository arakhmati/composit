#pragma once

namespace sonic::blackhole {

// TRISC0 epilogues after both unpack and math finish. Bias is one padded
// exponent header plus nc codes. The other buffers are [nc/16, strips]
// chunks of 8x16, with distinct 16-byte-aligned bases. nc is a multiple
// of 16 in [16, 128], strips is in [1, 8]. Output is 144 bytes per chunk.

// Consume the Dst semaphores and quantize the signed sums to BFP8_B
// before adding bias. The temporary also needs 144 bytes per chunk.
extern "C" void bh_staged_bias(float* output, const float* bias, unsigned nc, bool relu, unsigned strips,
                               float* partial);

// Read completed BF16 partials (256 bytes per chunk) directly from L1.
// No Dst semaphores are involved.
extern "C" void bh_partial_bias(float* output, const float* bias, unsigned nc, bool relu, unsigned strips,
                                const float* partial);

}  // namespace sonic::blackhole
