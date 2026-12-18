#pragma once

namespace sonic::blackhole {

// Multiply [8, 16 * tiles] by [16 * tiles, 16] in L1. Both inputs
// have a leading K-tile axis [tiles, 8, 16] and [tiles, 16, 16].
// The result is a single [8, 16] block. Align buffers to 64 bytes.
extern "C" void bh_tile(const float* lhs, const float* rhs, float* out, unsigned tiles);

}  // namespace sonic::blackhole
