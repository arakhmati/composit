#pragma once

#include "blackhole_epilogue.hpp"
#include "blackhole_product.hpp"

namespace sonic::blackhole {

// One normalized 7x7 RGB stem with stride two and padding three. Keep
// seven input rows per worker. Sixteen zero words on either side cover
// the horizontal halo and keep every row aligned for a direct DMA.
struct RgbStem {
  static constexpr unsigned max_width = 224, row_words = max_width * 3 + 32;
  static constexpr unsigned strips = 12, channels = 64;
  alignas(64) float ring[7][row_words];
  alignas(64) float filter[4][128 * 16], last[4][32 * 16];
  alignas(64) float lhs[8 * 128], tail[8][32];
  alignas(64) float sums[strips * 8 * channels], params[4 * channels];

  static constexpr bool eligible(const auto& plan, int i, unsigned block, bool row_input, unsigned workers) {
    const auto& a = plan.actions[i];
    if (block != 0 || !row_input || a.convolution < 0 || !a.packed_rhs || a.split ||
        plan.stages != 1 || workers != plan.workers[a.stage] || a.address < plan.local) return false;
    const auto& op = plan.kernel(i);
    if (op.kh != 7 || op.kw != 7 || op.sh != 2 || op.sw != 2 || op.ph != 3 || op.pw != 3 ||
        plan.width(a.args[0]) != 3 || plan.width(i) != channels || op.dim(2) % 8 ||
        plan.nodes[a.args[0]].dim(2) > max_width || plan.volumes[i] < workers * 8 * channels) return false;
    for (int id : a.args) if (id < 0 || plan.actions[id].address < plan.local) return false;
    return true;
  }

  static constexpr bool selected(const auto& plan, int i) {
    const auto& a = plan.actions[i];
    return eligible(plan, i, a.blocking, a.row_input, a.workers);
  }

  // Each worker retains complete convolution rows until its neighbors
  // have read their pooling halos. Fuse only private, adjacent results on
  // a full grid, with one or more complete rows per worker per wave.
  static constexpr unsigned stem_width = 112;
#ifdef SONIC_BFP8_FOLDED
  // The folded scratch overlays ConvStream. A full pair of image
  // tiles can use the same private bank and one set of pool halos.
  static constexpr unsigned pooled_rows = (16 * stem_width + 119) / 120;
#else
  static constexpr unsigned pooled_rows = 7;
#endif
#ifdef SONIC_BF16_INPUT
  static constexpr unsigned planar_sample_bytes = 2;
#else
  static constexpr unsigned planar_sample_bytes = sizeof(float);
#endif
#ifdef SONIC_BFP8_FOLDED
  // 4x4 folded taps, each a padded 2x2 RGB patch. The eighth row
  // participates in the shared exponent even though its weights are zero.
  static constexpr unsigned tail_rows = 3, pooled_pitch = 4 * 4 * 16;
#else
  static constexpr unsigned tail_rows = 2, pooled_pitch = 160;
#endif
  static constexpr unsigned lines = 2 * pooled_rows + 3 + tail_rows;
  static constexpr unsigned pooled_mma = (pooled_pitch / 16) * (channels / 16);
#ifdef SONIC_BFP8_WEIGHTS
  // The four panels share an exponent prefix. Both exponents and
  // sign/magnitude rows include the zero-padded K entries.
  static constexpr unsigned pooled_filter_bytes = pooled_pitch * (channels / 16) * 17;
  static constexpr unsigned pooled_load_bytes = pooled_filter_bytes;
#else
  static constexpr unsigned pooled_filter_bytes = pooled_pitch * channels * sizeof(float);
  static constexpr unsigned pooled_load_bytes = 147 * channels * sizeof(float);
#endif
#ifdef SONIC_BFP8_FOLDED
  static constexpr unsigned pooled_param_bytes = 16 + channels;  // Shared exponent prefix and four bias rows.
  static constexpr unsigned gather_harts = 5;
  static constexpr unsigned pool_sample_bytes = 2;
#else
  static constexpr unsigned pooled_param_bytes = 4 * channels * sizeof(float);
  static constexpr unsigned gather_harts = 2;
  static constexpr unsigned pool_sample_bytes = sizeof(float);
#endif
  static constexpr unsigned multicast_bytes = pooled_filter_bytes + pooled_param_bytes;
#ifdef SONIC_BFP8_FOLDED
  static constexpr unsigned pooled_cache_bytes = 3 * ((lines + 1) * max_width * planar_sample_bytes + 128);
#else
  static constexpr unsigned pooled_cache_bytes = (lines + 1) * row_words * sizeof(float);
#endif
  // Split only at image boundaries. Two balanced waves let the RGB
  // stem keep its small private scratch even for an uneven batch. The
  // first wave must finish all halo reads before the second reuses it.
  static constexpr unsigned first_wave(unsigned images, unsigned workers) {
    return images * stem_width <= pooled_rows * workers ? images : images / 2;
  }

  static constexpr bool pairable(const auto& plan, int i, unsigned workers) {
    if (i + 1 >= plan.size || plan.skip[i + 1] || !plan.pool_strip(i + 1) ||
        !plan.private_result(i) || plan.nodes[i].kind != decltype(plan.nodes[i].kind)::relu) return false;
    const auto& pool = plan.actions[i + 1];
    const auto& op = plan.nodes[i];
    const auto& src = plan.nodes[plan.actions[i].args[0]];
    const auto rows = op.dim(0) * stem_width;
    return pool.args[0] == i && pool.workers == workers && pool.address >= plan.local &&
           src.dim(1) == max_width && src.dim(2) == max_width &&
           op.dim(1) == stem_width && op.dim(2) == stem_width &&
           plan.nodes[i + 1].dim(1) == stem_width / 2 && plan.nodes[i + 1].dim(2) == stem_width / 2 &&
           workers <= rows && op.dim(0) <= 2 * (pooled_rows * workers / stem_width) &&
           (rows <= pooled_rows * workers || workers >= stem_width);
  }

  static constexpr bool pooled(const auto& plan, int i) {
    return selected(plan, i) && pairable(plan, i, plan.actions[i].workers);
  }

  // Called only for a paired stem. Read a private NCHW transpose
  // directly from the immutable DRAM input range. Two output rows per
  // worker guarantee its preceding neighbor can supply all three halo rows.
  static constexpr int planar_source(const auto& plan, int i, unsigned workers) {
    const int transpose = plan.actions[i].args[0];
    if (plan.interleave(transpose) != 3 || !plan.private_result(transpose) ||
        plan.slots[transpose].last_use != unsigned(i) || plan.nodes[transpose].axes.begin()[3] != 1 ||
        plan.nodes[i].dim(0) * stem_width < workers * 2) return -1;
    const int source = plan.actions[transpose].args[0];
    const auto& a = plan.actions[source];
    if (plan.nodes[source].kind != decltype(plan.nodes[source].kind)::Input ||
        a.preload || a.address >= plan.local || a.address % 64) return -1;
    return source;
  }

  static constexpr auto range(unsigned count, unsigned index, unsigned workers) {
    return BlockedProduct<96, 64, 128>::split(count, index, workers);
  }

  template <class IO>
  void convolution(IO& io, unsigned mean, unsigned inverse, unsigned gain, unsigned bias, bool relu,
                   unsigned input, unsigned weight, unsigned output, unsigned batch, unsigned height,
                   unsigned width, unsigned, unsigned oh, unsigned ow, unsigned, unsigned, unsigned,
                   unsigned, unsigned, unsigned, unsigned, unsigned index, unsigned workers) {
    const auto [first, end] = range(batch * oh * ow / 8, index, workers);
    // Preserve both the FP32 accumulation order and the 128 + 19
    // depth split. Zero the two final tiles' padding just once.
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned addr = weight + j * 147 * 64;
      io.read(addr, filter[j], 128 * 64);
      io.read(addr + 128 * 64, last[j], 19 * 64);
      for (unsigned k = 19 * 16; k < 32 * 16; ++k) last[j][k] = 0;
    }
    ConvEpilogue norm{params};
    norm.load(io, mean, inverse, gain, bias, 0, channels);
    for (auto& row : tail)
      for (unsigned c = 19; c < 32; ++c) row[c] = 0;
    unsigned tags[7], previous = ~0u;
    const float* rows[7];
    for (unsigned d = 0; d < 7; ++d) {
      tags[d] = 1;  // Neither an aligned input address nor the padding sentinel.
      for (unsigned j = 0; j < 16; ++j) {
        ring[d][j] = 0;
        ring[d][16 + width * 3 + j] = 0;
      }
    }
    for (unsigned b = first; b < end; b += strips) {
      const unsigned nr = end - b < strips ? end - b : strips;
      for (unsigned i = 0; i < nr; ++i) {
        const unsigned pixel = (b + i) * 8;
        const unsigned row = pixel / ow, x = (pixel % ow) * 6;
        if (row != previous) {
          previous = row;
          const unsigned image = row / oh, y = row % oh * 2;
          // Five of seven lines survive each vertical stride. Tag by
          // absolute address so a strip crossing batches cannot alias.
          for (unsigned dy = 0; dy < 7; ++dy) {
            const unsigned iy = y + dy - 3, slot = (y + dy) % 7;
            auto* line = ring[slot] + 16;
            const unsigned address = iy < height ? input + (image * height + iy) * width * 12 : ~0u;
            if (tags[slot] != address) {
              tags[slot] = address;
              if (iy < height) io.read(address, line, width * 12);
              else {
#pragma GCC unroll 8
                for (unsigned k = 0; k < width * 3; ++k) line[k] = 0;
              }
            }
            rows[dy] = line - 9;
          }
        }
        for (unsigned dy = 0; dy < 6; ++dy)
          for (unsigned j = 0; j < 8; ++j) {
            auto* destination = lhs + j * 128 + dy * 21;
            const auto* source = rows[dy] + x + j * 6;
#pragma GCC unroll 21
            for (unsigned c = 0; c < 21; ++c)
              destination[c] = source[c];
          }
        for (unsigned j = 0; j < 8; ++j) {
          const auto* src = rows[6] + x + j * 6;
          lhs[j * 128 + 126] = src[0];
          lhs[j * 128 + 127] = src[1];
#pragma GCC unroll 19
          for (unsigned c = 0; c < 19; ++c) tail[j][c] = src[c + 2];
        }
        auto* result = sums + i * 8 * channels;
        bh_tile_panel(lhs, filter[0], result, 8, 128, 0, channels, 128);
        bh_tile_panel(tail[0], last[0], result, 2, 32, 1, channels, 32);
        io.mma(40);
      }
      norm.apply(sums, channels, relu, nr);
      io.write(output + b * 8 * channels * 4, sums, nr * 8 * channels * 4);
    }
  }
};
static_assert(sizeof(RgbStem) <= 96 * 1024);

}  // namespace sonic::blackhole
