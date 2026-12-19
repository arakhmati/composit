#pragma once

namespace sonic::blackhole {

// Multiply [8, 16 * tiles] by [16 * tiles, 16] in L1. Both inputs
// have a leading K-tile axis [tiles, 8, 16] and [tiles, 16, 16].
// The result is a single [8, 16] block. Align buffers to 64 bytes.
extern "C" void bh_tile(const float* lhs, const float* rhs, float* out, unsigned tiles);

// The same product with the LHS already in eight row-major L1 rows.
// pitch is the row stride in floats (a multiple of 16, at least tiles * 16).
// Set accumulate to 0 for the first K slice and 1 to add later slices in L1.
extern "C" void bh_tile_rows(const float* lhs, const float* rhs, float* out,
                             unsigned tiles, unsigned pitch, unsigned accumulate);

}  // namespace sonic::blackhole
