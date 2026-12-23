#pragma once

namespace sonic::blackhole {

// Workers in one team cover the entire spatial extent of one
// contiguous range of output channels. Teams differ by at most one
// worker. The compiler and all members of the team use the same cuts.
struct ChannelTeam {
  unsigned id, first, end;
  static constexpr unsigned boundary(unsigned team, unsigned workers, unsigned teams) {
    return (team * workers + teams - 1) / teams;
  }
  constexpr ChannelTeam(unsigned worker, unsigned workers, unsigned teams)
      : id(worker * teams / workers), first(boundary(id, workers, teams)),
        end(boundary(id + 1, workers, teams)) {}
};

// A single translated column contains ten consecutive workers. Split
// it at channel-team boundaries so no filter crosses into another team.
// NoC1 moves toward decreasing logical Y. Only the last (highest Y)
// worker in each interval reads the original filter and broadcasts.
template <unsigned Workers>
struct FilterColumns {
  unsigned char copies[Workers]{};
  unsigned senders{}, broadcasts{};
  constexpr explicit FilterColumns(unsigned teams) {
    for (unsigned i = 0; i < Workers;) {
      const ChannelTeam team(i, Workers, teams);
      const unsigned stop = i / 10 * 10 + 10;
      const unsigned end = team.end < stop ? team.end : stop;
      copies[end - 1] = end - i;
      ++senders;
      broadcasts += end > i + 1;
      i = end;
    }
  }

  // The 3x3x128 filter has a pointwise producer long enough to
  // overlap both the distributed seed read and all nine peer writes.
  // A short residual only hides the first read of its 1x1x512 filter.
  static constexpr bool push(unsigned teams, unsigned bytes) {
    return teams == 1 && bytes == 9 * 128 * 128 / 16 * 17;
  }

  // A single wide filter concentrates all column senders on the same
  // SRAM owners. Keep independent, disjoint seeds on that schedule.
  static constexpr bool selected(unsigned teams, unsigned bytes) {
    return teams > 1 || bytes < 64 * 1024;
  }
};

// Host and device share the bank geometry. A read may cross one 4 KiB
// page per segment. Never wrap an eight-bit outstanding request count.
struct StreamLayout {
  // A spatial cut partitions strips before visiting output columns.
  // Ordinary cut sizes are at most rows / 8. Zero selects rectangles.
  static constexpr unsigned spatial_cut = ~0u;

  // Small full replicas concentrate all readers on a handful of SRAM
  // owners. Divide these reads across groups of ten adjacent workers.
  static constexpr unsigned replica_group(unsigned workers, unsigned teams, unsigned bytes) {
    return workers >= 80 && workers % 10 == 0 && teams == 1 && bytes >= 16384 && bytes <= 262144 ? 10 : 1;
  }

  // Blackhole has sixteen transaction counters. Give each slot its
  // own ID so a consumer can wait while the next fill is in flight.
  static constexpr unsigned rhs_id(unsigned seq) { return 2 * (seq & 1); }
  static constexpr unsigned lhs_id(unsigned seq) { return 2 * (seq & 1) + 1; }
  static constexpr unsigned out_id(unsigned block) { return 4 + (block & 1); }

  // A 104 KiB result bank holds 208 complete 8x16 outputs. It
  // doubles as two 64x128 panels for the pipelined fallback.
  static constexpr unsigned output_tiles = 208;
  static constexpr unsigned rows = 64, columns = 128, depth = 128;
  // A 64 KiB activation bank holds up to 128 rows of one K slice.
  // Single-page rows allow up to sixteen pixels per bank. A full
  // strip of two-page rows still fits if it is gathered as one run.
  static constexpr unsigned lhs_words = 16384, max_pitch = 1024;

  static constexpr bool fits(unsigned block_rows, unsigned row_words, unsigned kh, unsigned pitch) {
    // An aligned segment contains at least 16 words. If every kernel
    // row is a multiple of the pitch a group never crosses a row.
    const unsigned extra = (pitch - 16 + row_words - 1) / row_words;
    const unsigned segments = row_words % pitch ? (extra < kh ? extra + 1 : kh) : 1;
    return block_rows * segments * 2 < 256;
  }

  // One horizontal tap per activation group. With a resident filter
  // each activation bank can borrow the following RHS slot for two
  // halo pixels. The unpacker must preserve the order of K tiles.
  static constexpr bool shift_window(unsigned channels, unsigned kh, unsigned kw,
                                     unsigned sh, unsigned sw, unsigned ph, unsigned pw, unsigned width) {
    // A stride-two row loads both left and center. At 128 input
    // channels, amortize these bursts over four output tiles.
    if (kh != 3 || kw != 3 || ph != 1 || pw != 1 || sh != sw || (sw != 1 && sw != 2)) return false;
    // A 64-channel tap is half a math slice. The unpacker can
    // deliver consecutive halves only when all output panels fit
    // one SrcA group. Math and pack retain 128-element reductions.
    if (channels == 64) return sw == 1 && width <= 64;
    if (channels == 128) return sw == 1 || width == 64;
    return channels == 256 || channels == 512;
  }
  static constexpr bool shift_window(unsigned channels, const auto& op, unsigned width) {
    return shift_window(channels, op.kh, op.kw, op.sh, op.sw, op.ph, op.pw, width);
  }

  // Deep stride-two filters can use both operand banks for one
  // activation window. Stage alternating RHS slices in the unused
  // result tail. One full block per worker leaves this tail free.
  static constexpr unsigned staged_columns = 32;
  static constexpr bool staged_filter(unsigned channels, unsigned step, unsigned width) {
    return channels == 512 && step == 2 && width == staged_columns;
  }
  // The staged filter leaves room for eight 16-pixel rows. The
  // leading pixel is zero and the final pixel is skipped by REPLAY.
  static constexpr bool staged_halo(unsigned h, unsigned w, unsigned pixels, unsigned block_rows) {
    return h == 14 && w == 14 && pixels % 8 == 0 && block_rows <= 56;
  }
  static_assert((rows + 2 * depth) * staged_columns <= output_tiles * 128);

  // A strip of R pixels spans (R-1)*step + 3 input pixels.
  static constexpr unsigned window_rows(unsigned channels, unsigned step, unsigned width) {
    const unsigned banks = staged_filter(channels, step, width) ? 2 : 1;
    const auto pixels = banks * (lhs_words + columns * depth) / channels;
    return ((pixels - 3) / step + 1) / 8 * 8;
  }

  // A private filter leaves both operand banks free. Sliding by two
  // rows and two pixels must stay within the contiguous allocation.
  static constexpr bool vertical_window(unsigned channels, unsigned step, unsigned width, unsigned block_rows) {
    return step == 1 && width >= 3 && width <= block_rows / 2 &&
           (block_rows + 2 * width + 2) * channels <= 2 * (lhs_words + columns * depth);
  }

  // The padded row REPLAY supports seven or fourteen pixels, and at
  // most two RHS panels. Each supported row contains 3,584 words.
  static constexpr bool halo_window(unsigned channels, unsigned height, unsigned width, unsigned pixels,
                                    unsigned block_rows, unsigned block_columns) {
    if (height != width || pixels % 8) return false;
    return (channels == 512 && width == 7 && block_columns == 16 && block_rows <= 56) ||
           (channels == 256 && width == 14 && block_columns == 32 && block_rows <= rows);
  }

  static constexpr unsigned halo_seams(unsigned width) {
    // Up to nine (six) rows intersect a block of 56 (64) pixels. Allow
    // two extra vertical neighbors and one final shared zero pixel.
    return width == 7 ? 12 : 9;
  }

  // Transfer a group of K slices together. Groups end on a reduction
  // boundary, except when one group covers the entire kernel.
  static constexpr unsigned input_pitch(unsigned block_rows, unsigned channels, unsigned kh, unsigned kw,
                                        bool tiled = false) {
    // A 32- or 64-row tiled projection has four to eight pages per
    // depth panel. Start unpacking that panel while the next fills the
    // other bank. Shorter strips need wider bursts to amortize setup.
    if (tiled && block_rows >= 32 && channels >= 4 * depth) return depth;
    // For a deep 1x1 contraction one 8x2048 strip fills the bank.
    // Its row stride of 128 tiles fits the unpacker's eight-bit field.
    if (kh == 1 && kw == 1 && channels == 2 * max_pitch && block_rows == 8)
      return channels;
    const unsigned row_words = kw * channels, k = kh * row_words;
    const unsigned available = lhs_words / (block_rows * depth) * depth;
    const unsigned limit = available < max_pitch ? available : max_pitch;
    const unsigned pitch = k < limit ? k : limit;
    return fits(block_rows, row_words, kh, pitch) ? pitch : depth;
  }
};
}  // namespace sonic::blackhole
