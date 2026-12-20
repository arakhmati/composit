#pragma once

namespace sonic::blackhole {

// Host and device share the bank geometry. A read may cross one 4 KiB
// page per segment. Never wrap an eight-bit outstanding request count.
struct StreamLayout {
  // A 104 KiB result bank holds 208 complete 8x16 outputs. It
  // doubles as two 64x128 panels for the pipelined fallback.
  static constexpr unsigned output_tiles = 208;
  static constexpr unsigned rows = 64, columns = 128, depth = 128;

  static constexpr bool fits(unsigned block_rows, unsigned row_words, unsigned kh, unsigned pitch) {
    // An aligned segment contains at least 16 words. If every kernel
    // row is a multiple of the pitch a group never crosses a row.
    const unsigned extra = (pitch - 16 + row_words - 1) / row_words;
    const unsigned segments = row_words % pitch ? (extra < kh ? extra + 1 : kh) : 1;
    return block_rows * segments * 2 < 256;
  }

  // Transfer a group of K slices together. Groups end on a reduction
  // boundary, except when one group covers the entire kernel.
  static constexpr unsigned input_pitch(unsigned block_rows, unsigned channels, unsigned kh, unsigned kw) {
    const unsigned row_words = kw * channels, k = kh * row_words;
    const unsigned limit = rows / block_rows * depth;
    const unsigned pitch = k < limit ? k : limit;
    return fits(block_rows, row_words, kh, pitch) ? pitch : depth;
  }
};
}  // namespace sonic::blackhole
