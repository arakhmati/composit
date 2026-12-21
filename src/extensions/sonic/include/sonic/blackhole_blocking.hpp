#pragma once

#include "blackhole_cost.hpp"
#include "blackhole_stream_layout.hpp"
#include "graph_op.hpp"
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
inline constexpr unsigned ordinary_count = 4, packed_count = 7, count = 9;
constexpr Block block(unsigned index, bool convolution) {
  constexpr Block product[packed_count] = {{128, 32, 256}, {32, 32, 256}, {8, 32, 256}, {256, 16, 256},
                                     {8, 64, 256}, {8, 128, 256}, {24, 80, 256}};
  constexpr Block image[count] = {{96, 64, 128}, {32, 80, 128}, {16, 96, 128}, {256, 32, 128},
                                   {8, 128, 128}, {64, 128, 128}, {24, 80, 128}, {16, 128, 128}, {32, 128, 128}};
  return convolution ? image[index] : product[index];
}

// A shifted activation occupies both the LHS and the unused RHS
// slot. Round its spatial extent down to complete eight-pixel strips.
constexpr Block team_block(const auto& plan, int i, unsigned index, unsigned teams) {
  auto b = block(index, true);
  const auto channels = plan.width(plan.actions[i].args[0]);
  const auto& op = plan.kernel(i);
  b.columns = plan.width(i) / teams;
  if (StreamLayout::shift_window(channels, op, b.columns))
    b.rows = std::min(b.rows, StreamLayout::window_rows(channels, op.sw, b.columns));
  return b;
}

// Each strip starts at a multiple of eight flattened pixels. The row
// unpacker can repair a seam between two image rows in the same window.
constexpr unsigned patch_pixels(unsigned index, bool row_input) {
  return block(index, true).rows / 8 * (row_input ? 10 : 8);
}

constexpr unsigned patch_width(const auto& plan, int i, bool row_input) {
  const auto& op = plan.kernel(i);
  const auto& a = plan.actions[i];
  if (!a.packed_rhs || op.kh != 3 || op.kw != 3 || op.sh != 1 || op.sw != 1 ||
      op.ph != 1 || op.pw != 1 || op.dim(2) < 8 || (!row_input && op.dim(2) % 8))
    return 0;
  const auto channels = plan.width(a.args[0]);
  if (channels != 128 && channels != 256 && !(row_input && channels == 512)) return 0;
  return channels;
}

constexpr bool patch_fits(unsigned index, bool row_input, unsigned channels) {
  return patch_pixels(index, row_input) * channels * 4 <= 96 * 1024;
}

constexpr unsigned patch_channels(const auto& plan, int i, unsigned index, bool row_input) {
  if (plan.actions[i].channel_teams > 1) return 0;
  const unsigned channels = patch_width(plan, i, row_input);
  return patch_fits(index, row_input, channels) ? channels : 0;
}

// A worker can retain at most one 8-row strip per output tile
// assigned to it. A short interval still traverses the original band.
// The same bound sizes the actual window storage and the report.
constexpr unsigned patch_strips(const auto& plan, int i) {
  const auto& a = plan.actions[i];
  const auto height = block(a.blocking, true).rows / 8;
  const auto rows = a.split ? plan.row_cut(i, 1) : plan.volumes[i] / plan.width(i);
  const auto tiles = round_up_div(rows, 8) * round_up_div(plan.width(i), 16);
  return std::min<Count>(height, round_up_div(tiles, a.workers));
}

// Count the reads and packer fills for sliding 10-pixel L1 windows.
// Flat strips can cut a row at any of eight phases. Group equivalent
// rows and batches, so the evaluation cost is independent of image size.
struct WindowTraffic {
  Count pixels{}, padding{};

  constexpr void repeat(WindowTraffic span, Count copies) {
    pixels += span.pixels * copies;
    padding += span.padding * copies;
  }
};

// Channel teams partition complete eight-pixel strips. At most two
// distinct team sizes occur, including uneven splits of the grid.
constexpr Count halo_pixels(unsigned workers, unsigned teams, Count strips, unsigned block_rows,
                            unsigned width, bool staged) {
  Count total = 0;
  for (unsigned extra : {0u, 1u}) {
    const unsigned size = workers / teams + extra;
    const unsigned copies = extra ? workers % teams : teams - workers % teams;
    if (!copies) continue;
    Count first = 0;
    for (unsigned rank = 0; rank < size; ++rank) {
      const Count end = first + 8 * (strips / size + (rank < strips % size));
      for (Count row = first; row < end; row += block_rows) {
        const Count begin = row / width, past = round_up_div(std::min(end, row + block_rows), width);
        if (staged) {
          // Three 14-pixel rows per output row, including zero rows
          // copied from firmware, and one reusable zero at column 0.
          total += copies * 43 * (past - begin);
        } else {
          // Read each row once plus two vertical halos per image.
          // A top or bottom padding row uses the local NoC endpoint.
          const auto images = (past - 1) / width - begin / width + 1;
          total += copies * width * (past - begin + 2 * images);
        }
      }
      first = end;
    }
  }
  return total;
}

constexpr WindowTraffic window_traffic(Count batch, Count height, Count width) {
  if (width % 8 == 0) {
    const Count reads = batch * (3 * height - 2) * (width + 2 * (width / 8 - 1));
    return {reads, batch * height * (width / 8) * 30 - reads};
  }
  const Count rows = batch * height, strips = round_up_div(rows * width, 8);
  Count reads = 0, writes = strips * 30;  // Three vertical taps.
  for (Count b = 0; b < std::min(8ull, batch); ++b) {
    const Count copies = round_up_div(batch - b, 8);
    for (Count y = 0; y < std::min(8ull, height); ++y) {
      const Count offset = (b * height + y) * width % 8;
      const Count taps = copies * (3 * round_up_div(height - y, 8) - (y == 0) - (y == (height - 1) % 8));
      // Internal strip boundaries repeat two halo pixels. A seam
      // inside a strip instead requires one slot update on either side.
      reads += taps * (width + 2 * ((offset + width - 1) / 8));
      writes += taps * ((offset != 0) + ((offset + width) % 8 != 0));
    }
  }
  // The tail of the final image has no following row to mask.
  if (rows * width % 8) writes -= height == 1 ? 1 : 2;
  return {reads, writes - reads};
}

// All ranks cut equal, row-aligned bands identically. Only the first
// and last rank lose a vertical tap. In a single-chip graph, account
// for the two image rows (or batches) on either side of a strip seam.
struct WindowLayout {
  unsigned batch{}, height{}, width{}, channels{}, chips{};
  constexpr bool operator==(const WindowLayout&) const = default;

  constexpr WindowTraffic band(Count first, Count strips) const {
    WindowTraffic result;
    const Count rows = height / chips;
    auto taps = [&](Count row) { return 3 * chips - (row % rows == 0) - (row % rows == rows - 1); };
    for (Count i = first; i < first + strips; ++i) {
      const Count y = i * 8 / width, x = i * 8 % width, n = width - x;
      const auto left = taps(y);
      Count reads, writes = 30 * chips;
      if (n < 8 && y + 1 < batch * rows) {
        const auto right = taps(y + 1);
        reads = (n + 1) * left + (9 - n) * right;
        writes += left + right;
      } else {
        reads = (std::min(n, 8ull) + (x != 0) + (n > 8)) * left;
      }
      result.pixels += reads;
      result.padding += writes - reads;
    }
    return result;
  }
};

constexpr WindowLayout window_layout(const auto& p, int i) {
  const auto& op = p.kernel(i);
  if (op.kind != graph::Op::convolution) return {};
  const auto channels = patch_width(p, i, true);
  if (!channels) return {};
  const unsigned chips = p.shard_count(i);
  if (chips > 1 && (op.dim(0) != 1 || op.dim(1) % chips || op.dim(2) % 8)) return {};
  return {unsigned(op.dim(0)), unsigned(op.dim(1)), unsigned(op.dim(2)), channels, chips};
}

// Width-sensitive work after the worker cuts. Five to eight column
// tiles need a second SrcB group. Two, four and eight tiles can keep
// the normalization vectors in SFPU registers. Widths are in tiles.
struct PanelCounts {
  std::uint64_t wide_strips{}, wide_blocks{}, register_tiles{};

  constexpr PanelCounts operator+(PanelCounts rhs) const {
    return {wide_strips + rhs.wide_strips, wide_blocks + rhs.wide_blocks, register_tiles + rhs.register_tiles};
  }
  constexpr PanelCounts operator-(PanelCounts rhs) const {
    return {wide_strips - rhs.wide_strips, wide_blocks - rhs.wide_blocks, register_tiles - rhs.register_tiles};
  }
};

constexpr PanelCounts panel_counts(std::uint64_t columns, std::uint64_t width,
                                   std::uint64_t strips, std::uint64_t blocks) {
  const auto tail = columns % width;
  const auto wide = (width > 4 ? columns / width : 0) + (tail > 4);
  const auto full = width == 2 || width == 4 || width == 8 ? columns - tail : 0;
  const auto kept = full + (tail == 2 || tail == 4 ? tail : 0);
  return {wide * strips, wide * blocks, kept * strips};
}

struct Reads {
  std::uint64_t lhs, rhs, joined_tiles, lhs_strips, rhs_panels;
  WindowTraffic windows{};
  std::uint64_t blocks{};
  // When all of K fits in one activation bank, consecutive column
  // panels of the same row interval need only one gather.
  std::uint64_t input_rows{}, input_strips{}, input_blocks{};
  PanelCounts panels{};
};

// Operand bytes for one local product, before mapping each operand to
// SRAM or DRAM. For convolution, m counts pixels and k includes the taps
// of the implicit patch (including any zero padding).
constexpr Reads reads(unsigned m, unsigned k, unsigned n, unsigned workers, bool convolution, unsigned index,
                      WindowLayout layout = {}, unsigned cut_strips = 1) {
  using U = std::uint64_t;
  if (!m || !n || !workers) return {};
  const auto b = block(index, convolution);
  const U mt = (U(m) + 7) / 8, nt = (U(n) + 15) / 16;
  const U height = std::min<U>(mt, b.rows / 8), width = b.columns / 16;
  const U units = mt / cut_strips * nt;
  const U active = std::min<U>(workers, units);
  const U share = units / active, extra = units % active;
  const U pitch = U(k) * sizeof(float);
  WindowTraffic windows;
  const bool cached = layout.channels && patch_fits(index, true, layout.channels);
  if (cached)
    windows.repeat(window_traffic(layout.batch, layout.height, layout.width),
                   active == mt * nt ? nt : (nt + width - 1) / width);
  if (active == mt * nt) return {nt * m * pitch, mt * n * pitch, 0, mt * nt, mt * nt, windows, mt * nt};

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
  U blocks = bands * panels(nt);
  auto shape = convolution ? panel_counts(nt, width, mt, bands) : PanelCounts{};
  U input_rows = m, input_strips = mt, input_blocks = bands;
  U last_band = ~0ull;
  WindowTraffic current;
  for (U i = 0; i + 1 < active; ++i) {
    const U previous = cut;
    cut += (share + (i < extra)) * cut_strips;
    const U pos = cut % band;
    if (!pos) continue;
    const U start = cut - pos, pixels = start == last ? tail : b.rows;
    const U h = (pixels + 7) / 8, col = pos / h;
    const bool partial = pos % h != 0;
    if (partial) {
      columns += std::min<U>(16, n - col * 16);
      ++rhs_panels;
      ++input_blocks;
      // A split column has two blocks sharing the same strips.
      ++blocks;
    }

    // A column cut through its middle needs two RHS reads. Its two LHS
    // fragments together read exactly one full column's worth of rows.
    // Repack the complete columns on either side into independent panels.
    const U first = previous > start ? (previous - start + h - 1) / h : 0;
    if (first > col || width == 1) continue;  // No complete columns lost.
    // Count gathers with unbounded panel width as well. Two
    // fragments of one column read disjoint parts of the same band.
    const U extra_inputs = U(first < col) + partial + (col + partial < nt) - (first < nt);
    input_rows += extra_inputs * pixels;
    input_strips += extra_inputs * h;
    input_blocks += extra_inputs;
    const U split = panels(col - first) + partial + panels(nt - col - partial);
    const U extra_panels = split - panels(nt - first);
    blocks += extra_panels;
    rows += extra_panels * pixels;
    strips += extra_panels * h;
    if (cached && extra_panels) {
      // Repeated panels cover this entire band. A split column's two
      // fragments visit disjoint strips, so count their union once.
      if (start != last_band) {
        current = layout.band(start / nt, h);
        last_band = start;
      }
      windows.repeat(current, extra_panels);
    }
    if (convolution) {
      // An isolated partial column uses neither wide nor register work.
      shape = shape - panel_counts(nt - first, width, h, 1)
                    + panel_counts(col - first, width, h, 1)
                    + panel_counts(nt - col - partial, width, h, 1);
    }
    joined_tiles -= joined(nt - first) * h;
    joined_tiles += (joined(col - first) + joined(nt - col - partial)) * h;
  }
  return {rows * pitch, columns * pitch, joined_tiles, strips, rhs_panels, windows, blocks,
          input_rows, input_strips, input_blocks, shape};
}

// Repeated projections and residual blocks share worker cuts, even when
// their depths differ. Cache the per-depth traffic only during constant
// evaluation. No lookup table survives in the graph or device program.
class Footprints {
  struct Entry {
    unsigned rows, columns, workers;
    bool image;
    WindowLayout layout;
    Reads by_block[count]{};
  };
  std::vector<Entry> entries;

 public:
  constexpr const Reads* lookup(unsigned m, unsigned n, unsigned workers, bool image, unsigned blocks,
                                WindowLayout layout) {
    for (auto& entry : entries)
      if (entry.rows == m && entry.columns == n && entry.workers == workers && entry.image == image &&
          entry.layout == layout)
        return fill(entry, blocks);
    return fill(entries.emplace_back(Entry{m, n, workers, image, layout}), blocks);
  }

 private:
  static constexpr const Reads* fill(Entry& entry, unsigned blocks) {
    for (unsigned b = 0; b < blocks; ++b)
      if (!entry.by_block[b].lhs)
        entry.by_block[b] = reads(entry.rows, 1, entry.columns, entry.workers, entry.image, b, entry.layout);
    return entry.by_block;
  }
};

}  // namespace sonic::blackhole::blocking
