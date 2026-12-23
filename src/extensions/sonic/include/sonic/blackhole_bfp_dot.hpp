#pragma once

namespace sonic::blackhole {

// TRISC0 feeds all K tiles of one 1x1 projection without expanding in L1.
// lhs[tiles][strips][144] stores one 8x16 BFP8_B chunk per strip (eight
// exponents, eight pad bytes, then 128 row-major sign/magnitude bytes).
// rhs is packed as for bh_split_unpack_bfp8, in slices of slice_tiles
// 16-channel tiles, with an exact final slice. Both bases are 16B-aligned.
// A slice has 1..64 tiles, a block has 1..8 strips and 1..8 panels.
// A single-slice 256-column projection pairs two 8-panel blocks in
// one call to either dense unpacker and bh_bfp_reduce_math_k16.
// Math consumes slice, panel group (up to 64 columns), then K tile.
extern "C" void bh_bfp_dot_unpack(const void* lhs, const void* rhs, unsigned tiles, unsigned columns,
                                  unsigned strips, unsigned slice_tiles);

// Same reduction, with BF16 lhs[tiles][strips][8][16].
extern "C" void bh_bf16_dot_unpack(const void* lhs, const void* rhs, unsigned tiles, unsigned columns,
                                   unsigned strips, unsigned slice_tiles);

// One sampled 1x1 projection. lhs[0] is the sole panel base. For each
// channel panel successive pixels are step BF16 vectors apart. Panels
// are panel_pixels vectors apart, independent of the K slice depth.
extern "C" void bh_bf16_sample_unpack(const void* const* lhs, const void* rhs, unsigned tiles,
                                      unsigned columns, unsigned strips, unsigned slice_tiles,
                                      unsigned panel_pixels, unsigned step);

// One 3x3 window. lhs points to nine tap bases in filter order. Starting
// at each base, consecutive output pixels read BF16 vectors of 16 channels
// step pixels apart. Successive channel panels are panel_pixels apart.
// Pass tiles = slice_tiles = input channels / 16, step = 1 or 2, and
// panel_pixels <= 255 for step 2 or <= 4095 for step 1 (same for
// sampled 1x1). Math consumes 9 * tiles in total.
extern "C" void bh_bf16_spatial_unpack(const void* const* lhs, const void* rhs, unsigned tiles,
                                       unsigned columns, unsigned strips, unsigned slice_tiles,
                                       unsigned panel_pixels, unsigned step);

// At width 56 one complete row fits into SrcB. Both operands
// have 64 channels. Consecutive pixel starts are 16 BF16 values
// apart in each of four channel panels, padded to a pitch of 57.
extern "C" void bh_bf16_row56_unpack(const void* lhs, const void* rhs, unsigned panel_pixels);

// Nine overlapping taps backed by one BF16 window. Each base points
// to its first pixel. Consecutive 16-channel panels are panel_pixels
// vectors apart. Rows have one trailing zero and images are separated
// by one zero row. width_step = input_width | (stride << 16), with
// square images of width 7, 14, 28 or 56, and stride 1 or 2 (even
// widths only for stride 2). start is the first output pixel index
// modulo the number of output pixels in one image. One K slice per tap.
extern "C" void bh_bf16_window_unpack(const void* const* lhs, const void* rhs, unsigned tiles,
                                      unsigned columns, unsigned strips, unsigned panel_pixels,
                                      unsigned width_step, unsigned start);

// Same window, with the nine taps repeated for every four K tiles.
// Pass the nine bases for the first group and the total channel count
// divided by 16 as tiles (a multiple of four). RHS is packed in group,
// tap, then 64-channel slice order. Math consumes 9 * tiles in total.
extern "C" void bh_bf16_grouped_unpack(const void* const* lhs, const void* rhs, unsigned tiles,
                                       unsigned columns, unsigned strips, unsigned panel_pixels,
                                       unsigned width_step, unsigned start);

// Consecutive blocks in one stream retain TRISC0's unpack REPLAY.
// Pass block=0 after any other use of that thread's replay buffer.
extern "C" void bh_bfp_dot_stream(const void* lhs, const void* rhs, unsigned tiles, unsigned columns,
                                  unsigned strips, unsigned slice_tiles, unsigned block);

}  // namespace sonic::blackhole
