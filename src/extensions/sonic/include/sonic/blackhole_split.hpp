#pragma once

namespace sonic::blackhole {

// BRISC initializes one semaphore for each half of Dst. The three
// TRISCs stream matching groups of up to four 16-column panels.
// Unpack and math alternate the two banks of each source. Math and
// pack alternate Dst halves. Join all three before running an epilogue
// or another kernel that uses these units.
extern "C" void bh_split_init();

// Same L1 layout as bh_tile_panel, with pitch and depth in FP32 elements.
// Each call covers one to eight strips of eight rows. Pitch and depth
// are multiples of 16, with their tile counts held in eight-bit fields.
// The L1 inputs may be reused as soon as unpack returns. Consecutive
// slices of one block can retain REPLAY and MOP setup. Use a zero-based
// slice index and start again at zero after any other kernel or change
// of strips or columns. Only the last slice may have fewer K tiles.
// For a padded seven-pixel row, pitch[31:16] holds the one-based
// starting column for REPLAY. Dense layouts leave these bits zero.
extern "C" void bh_split_unpack(const float* lhs, const float* rhs, unsigned tiles, unsigned pitch,
                                unsigned columns, unsigned depth, unsigned strips = 1, unsigned slice = 0);
// SONIC_BFP8_WEIGHTS keeps the LHS and math/pack interface unchanged.
// Each 16-byte-aligned RHS slice holds groups of up to four panels.
// For P panels, store P * depth shared exponents followed by P * depth
// rows of 16 sign/magnitude bytes, both ordered by panel then K.
// Depth is the physical K extent of each panel in elements.
extern "C" void bh_split_unpack_bfp8(const float* lhs, const void* rhs, unsigned tiles, unsigned pitch,
                                     unsigned columns, unsigned depth, unsigned strips = 1, unsigned slice = 0);
extern "C" void bh_split_math(unsigned tiles, unsigned columns, unsigned strips = 1, unsigned slice = 0);
extern "C" void bh_split_pack(float* out, unsigned accumulate, unsigned columns, unsigned strips = 1, unsigned slice = 0);

}  // namespace sonic::blackhole
