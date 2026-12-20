#pragma once

namespace sonic::blackhole {

// Multiply [8, 16 * tiles] by [16 * tiles, 16] in L1. Both inputs
// have a leading K-tile axis [tiles, 8, 16] and [tiles, 16, 16].
// The result is a single [8, 16] block. Align buffers to 64 bytes.
extern "C" void bh_tile(const float* lhs, const float* rhs, float* out, unsigned tiles);

// Fill a positive number of aligned 8x16 FP32 tiles in private L1.
extern "C" void bh_zero_tiles(float* out, unsigned tiles);

// The same product with the LHS already in eight row-major L1 rows.
// pitch is the LHS stride in floats, a multiple of 16 in [tiles * 16, 4080].
// out_pitch is the L1 output row stride, also a positive multiple of 16.
// Set accumulate to 0 for the first K slice and 1 to add later slices in L1.
extern "C" void bh_tile_rows(const float* lhs, const float* rhs, float* out,
                             unsigned tiles, unsigned pitch, unsigned accumulate, unsigned out_pitch);

// Fill a complete eight-row strip with out_pitch / 16 adjacent results.
// Each 16-column RHS panel starts at rhs + column * depth. Its padded
// depth is a multiple of 16 and out_pitch * depth must fit 64 K floats.
extern "C" void bh_tile_panel(const float* lhs, const float* rhs, float* out,
                              unsigned tiles, unsigned pitch, unsigned accumulate, unsigned out_pitch,
                              unsigned depth);

// A single input row is broadcast by MVMUL. Only 16 FP32 results are packed.
extern "C" void bh_tile_row(const float* lhs, const float* rhs, float* out,
                            unsigned tiles, unsigned accumulate);

}  // namespace sonic::blackhole
