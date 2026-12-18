#pragma once

#include <algorithm>
#include <cstdint>

namespace sonic::blackhole::blocking {

struct Block {
  unsigned rows, columns, depth;
};

// Keep the K slice fixed so changing the output block never changes the
// order of FP32 accumulation. Index zero is the original traversal.
inline constexpr unsigned count = 4;
constexpr Block block(unsigned index, bool convolution) {
  constexpr Block product[count] = {{128, 32, 256}, {32, 32, 256}, {8, 32, 256}, {256, 16, 256}};
  constexpr Block image[count] = {{96, 64, 128}, {32, 80, 128}, {16, 96, 128}, {256, 32, 128}};
  return convolution ? image[index] : product[index];
}

struct Reads {
  std::uint64_t lhs, rhs;
};

// Operand bytes for one local product, before mapping each operand to
// SRAM or DRAM. For convolution, m counts pixels and k includes the taps
// of the implicit patch (including any zero padding).
constexpr Reads reads(unsigned m, unsigned k, unsigned n, unsigned workers, bool convolution, unsigned index) {
  using U = std::uint64_t;
  if (!m || !n || !workers) return {};
  const auto b = block(index, convolution);
  const U mt = (U(m) + 7) / 8, nt = (U(n) + 15) / 16;
  const U height = std::min<U>(mt, b.rows / 8), width = b.columns / 16;
  const U active = std::min<U>(workers, mt * nt);
  const U share = mt * nt / active, extra = mt * nt % active;
  const U pitch = U(k) * sizeof(float);
  if (active == mt * nt) return {nt * m * pitch, mt * n * pitch};

  // Start with the single-worker traversal. Insert the worker cuts from
  // left to right in the same column-major tile order as BlockedProduct.
  // Only the band containing each cut can lose any operand reuse.
  const U band = height * nt, bands = (mt + height - 1) / height;
  const U last = (bands - 1) * band, tail = m - (bands - 1) * b.rows;
  auto panels = [width](U cols) { return (cols + width - 1) / width; };
  U rows = panels(nt) * m, columns = bands * n, cut = 0;
  for (U i = 0; i + 1 < active; ++i) {
    const U previous = cut;
    cut += share + (i < extra);
    const U pos = cut % band;
    if (!pos) continue;
    const U start = cut - pos, pixels = start == last ? tail : b.rows;
    const U h = (pixels + 7) / 8, col = pos / h;
    const bool partial = pos % h != 0;
    if (partial) columns += std::min<U>(16, n - col * 16);

    // A column cut through its middle needs two RHS reads. Its two LHS
    // fragments together read exactly one full column's worth of rows.
    // Repack the complete columns on either side into independent panels.
    const U first = previous > start ? (previous - start + h - 1) / h : 0;
    if (first > col || width == 1) continue;  // No complete columns lost.
    const U split = panels(col - first) + partial + panels(nt - col - partial);
    rows += (split - panels(nt - first)) * pixels;
  }
  return {rows * pitch, columns * pitch};
}

}  // namespace sonic::blackhole::blocking
