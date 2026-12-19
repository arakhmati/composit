#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace sonic::blackhole::blocking {

struct Block {
  unsigned rows, columns, depth;
};

// Keep the K slice fixed so changing the output block never changes the
// order of FP32 accumulation. Index zero is the original traversal.
// A packed RHS can spend more L1 on columns. Shallow bands let a
// worker reuse the same eight input rows across a wide output panel.
inline constexpr unsigned ordinary_count = 4, count = 7;
constexpr Block block(unsigned index, bool convolution) {
  constexpr Block product[count] = {{128, 32, 256}, {32, 32, 256}, {8, 32, 256}, {256, 16, 256},
                                     {8, 64, 256}, {8, 128, 256}, {24, 80, 256}};
  constexpr Block image[count] = {{96, 64, 128}, {32, 80, 128}, {16, 96, 128}, {256, 32, 128},
                                   {8, 128, 128}, {64, 128, 128}, {24, 80, 128}};
  return convolution ? image[index] : product[index];
}

// A sharded image and every worker interval begin on an eight-pixel
// boundary. Whole strips must also fit inside a single image row.
constexpr unsigned patch_pixels(unsigned index, bool row_input) {
  return block(index, true).rows / 8 * (row_input ? 10 : 8);
}

constexpr unsigned patch_channels(const auto& plan, int i, unsigned index, bool row_input) {
  const auto& op = plan.nodes[i];
  const auto& a = plan.actions[i];
  if (!a.packed_rhs || op.kh != 3 || op.kw != 3 || op.sh != 1 || op.sw != 1 ||
      op.ph != 1 || op.pw != 1 || op.dim(2) % 8)
    return 0;
  const auto channels = plan.width(a.args[0]);
  if (channels != 128 && channels != 256 && !(row_input && channels == 512)) return 0;
  return patch_pixels(index, row_input) * channels * 4 <= 96 * 1024 ? channels : 0;
}

struct Reads {
  std::uint64_t lhs, rhs, joined_tiles, lhs_strips, rhs_panels;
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
  if (active == mt * nt) return {nt * m * pitch, mt * n * pitch, 0, mt * nt, mt * nt};

  // Start with the single-worker traversal. Insert the worker cuts from
  // left to right in the same column-major tile order as BlockedProduct.
  // Only the band containing each cut can lose any operand reuse.
  const U band = height * nt, bands = (mt + height - 1) / height;
  const U last = (bands - 1) * band, tail = m - (bands - 1) * b.rows;
  auto panels = [width](U cols) { return (cols + width - 1) / width; };
  // Only multi-tile panels need a strided pack. Count whole physical
  // tiles even when the last eight-row strip is only partly populated.
  auto joined = [&](U cols) { return width == 1 ? 0 : cols - (cols % width == 1); };
  U joined_tiles = joined(nt) * mt, strips = panels(nt) * mt, rhs_panels = bands * nt;
  U rows = panels(nt) * m, columns = bands * n, cut = 0;
  for (U i = 0; i + 1 < active; ++i) {
    const U previous = cut;
    cut += share + (i < extra);
    const U pos = cut % band;
    if (!pos) continue;
    const U start = cut - pos, pixels = start == last ? tail : b.rows;
    const U h = (pixels + 7) / 8, col = pos / h;
    const bool partial = pos % h != 0;
    if (partial) {
      columns += std::min<U>(16, n - col * 16);
      ++rhs_panels;
    }

    // A column cut through its middle needs two RHS reads. Its two LHS
    // fragments together read exactly one full column's worth of rows.
    // Repack the complete columns on either side into independent panels.
    const U first = previous > start ? (previous - start + h - 1) / h : 0;
    if (first > col || width == 1) continue;  // No complete columns lost.
    const U split = panels(col - first) + partial + panels(nt - col - partial);
    rows += (split - panels(nt - first)) * pixels;
    strips += (split - panels(nt - first)) * h;
    joined_tiles -= joined(nt - first) * h;
    joined_tiles += (joined(col - first) + joined(nt - col - partial)) * h;
  }
  return {rows * pitch, columns * pitch, joined_tiles, strips, rhs_panels};
}

// Repeated projections and residual blocks share worker cuts, even when
// their depths differ. Cache the per-depth traffic only during constant
// evaluation. No lookup table survives in the graph or device program.
class Footprints {
  struct Entry {
    unsigned rows, columns, workers;
    bool image;
    Reads by_block[count]{};
  };
  std::vector<Entry> entries;

 public:
  constexpr const Reads* lookup(unsigned m, unsigned n, unsigned workers, bool image, unsigned blocks) {
    for (auto& entry : entries)
      if (entry.rows == m && entry.columns == n && entry.workers == workers && entry.image == image)
        return fill(entry, blocks);
    return fill(entries.emplace_back(Entry{m, n, workers, image}), blocks);
  }

 private:
  static constexpr const Reads* fill(Entry& entry, unsigned blocks) {
    for (unsigned b = 0; b < blocks; ++b)
      if (!entry.by_block[b].lhs)
        entry.by_block[b] = reads(entry.rows, 1, entry.columns, entry.workers, entry.image, b);
    return entry.by_block;
  }
};

}  // namespace sonic::blackhole::blocking
