#pragma once

namespace sonic::blackhole {

// After BRISC initializes semaphore 0, each TRISC streams the same sequence
// of 16-column panels. Unpack and math exchange the two Src banks.
// Math and pack exchange Dst using the semaphore. Join all three harts
// before running an epilogue or another kernel that uses the same units.
extern "C" void bh_split_init();

// Same L1 layout as bh_tile_panel, with pitch and depth in FP32 elements.
// Each call covers one to eight consecutive strips of eight rows. The
// L1 input panel may be reused as soon as unpack returns.
extern "C" void bh_split_unpack(const float* lhs, const float* rhs, unsigned tiles, unsigned pitch,
                                unsigned columns, unsigned depth, unsigned strips = 1);
extern "C" void bh_split_math(unsigned tiles, unsigned columns, unsigned strips = 1);
extern "C" void bh_split_pack(float* out, unsigned accumulate, unsigned columns, unsigned strips = 1);

}  // namespace sonic::blackhole
