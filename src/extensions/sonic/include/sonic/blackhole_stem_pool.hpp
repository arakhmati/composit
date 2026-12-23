#pragma once

#ifdef SONIC_BFP8_ACTIVATIONS
#include "blackhole_bfp_act.hpp"
#endif
#ifdef SONIC_BFP8_FOLDED
#include "blackhole_bfp_staged.hpp"
#include "blackhole_bfp_reduce.hpp"
#endif
#include "blackhole_harts.hpp"
#include "blackhole_io.hpp"
#include "blackhole_split.hpp"
#include "blackhole_sram_port.hpp"
#include "blackhole_stem.hpp"

asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_STEM_POOL, 1");
#ifdef SONIC_BFP8_FOLDED
// Seven pixels of 64 channels occupy 28 consecutive Dst rows.
// Advance one pixel in Z after every fourth row. BF16 to BF16
// packs have no conversion tail, so each panel is exactly 56 pixels.
asm(R"(
.equ SONIC_STEM_FOLDED, 1
# WRCFG selects the next row base. SETADC Y separates it from
# UNPACR and places that row at the current Dst half's row 0, 60 or 120.
.macro bh_stem_pool_load id
    .ttinsn (0xb000004c | (\id << 16))
    .ttinsn (0x50340000 | \id)
    bh_vector_unpack
.endm
.macro bh_stem_pool_pack
    .rept 6
        .rept 3
            .ttinsn 0x41000101
        .endr
        .ttinsn 0x41008101
    .endr
    .rept 3
        .ttinsn 0x41000101
    .endr
    .ttinsn 0x41018101
.endm
)");
#endif

#ifdef SONIC_BFP8_ACTIVATIONS
// ReLU produces nonnegative values and canonical NaNs. BFP8_B maps
// either signed zero to +0. SFPSWAP therefore orders every decoded
// value correctly, including +NaN above +Inf, without a lane mask.
// Use two registers per 64-channel pixel to interleave the two halves.
// A stride-two window shares its last column with the next window.
// Reduce that column into LRegs 4/5 and save the pair before SFPSWAP
// replaces it with the smaller values. LRegs 0/1 carry the left column.
asm(R"(
.macro bh_pool_bfp8_strip format, outputs=4
    .set row_pitch, (2 * \outputs + 1) * 4
    # Interleave the upper, center and lower reads of the next
    # strip with the current SFPU work. Skip all three on the last.
    .if \format == 2
        li t3, 1
        beq a4, t3, 3f
        bh_stem_pool_load 0
3:
    .endif
    .ttinsn 0x8a00300a
    .ttinsn ((\format << 16) | 0x70000000)
    .ttinsn ((\format << 16) | 0x70100002)
    .irp delta, row_pitch, (2*row_pitch)
        .ttinsn ((\format << 16) | 0x70200000 | \delta)
        .ttinsn ((\format << 16) | 0x70300002 | \delta)
        .ttinsn 0x92000209
        .ttinsn 0x92000319
    .endr
    .set x_offset, 0
    .rept \outputs
        .if (\format == 2) && ((x_offset == 16) || (x_offset == 32))
            beq a4, t3, 3f
            bh_stem_pool_load (x_offset/16)
3:
        .endif
        .irp delta, 4, (row_pitch+4), (2*row_pitch+4)
            .ttinsn ((\format << 16) | 0x70200000 | (x_offset + \delta))
            .ttinsn ((\format << 16) | 0x70300002 | (x_offset + \delta))
            .ttinsn 0x92000209
            .ttinsn 0x92000319
        .endr
        .ttinsn ((\format << 16) | 0x70400000 | (x_offset + 8))
        .ttinsn ((\format << 16) | 0x70500002 | (x_offset + 8))
        .irp delta, (row_pitch+8), (2*row_pitch+8)
            .ttinsn ((\format << 16) | 0x70200000 | (x_offset + \delta))
            .ttinsn ((\format << 16) | 0x70300002 | (x_offset + \delta))
            .ttinsn 0x92000249
            .ttinsn 0x92000359
        .endr
        .if x_offset + 8 < \outputs * 8
            .ttinsn 0x7c000420
            .ttinsn 0x7c000530
        .endif
        .ttinsn 0x92000409
        .ttinsn 0x92000519
        .ttinsn ((\format << 16) | 0x72000000 | (x_offset / 2))
        .ttinsn ((\format << 16) | 0x72100002 | (x_offset / 2))
        .if x_offset + 8 < \outputs * 8
            .ttinsn 0x7c000200
            .ttinsn 0x7c000310
        .endif
        .set x_offset, x_offset + 8
    .endr
.endm
)");
#endif

namespace sonic::blackhole {

extern "C" void bh_pool_rows(const float* upper, const float* center, const float* lower, float* dest, unsigned strips);
#ifdef SONIC_BFP8_FOLDED
extern "C" void bh_stem_quantize(const float* input, float* output, unsigned rows);
extern "C" void bh_stem_unpack(const void* patch, const float* filter);
extern "C" void bh_stem_bias(float* panels, const float* bias, float* partial);
extern "C" void bh_stem_expand(const float* panels, float* pixels);
#endif

// A worker owns complete output rows from convolution through pooling.
// The only activation exchange between those kernels is a one-row halo
// at a worker cut. Reuse retired input space as receive buffers.
struct alignas(64) StemPool {
  static constexpr unsigned channels = RgbStem::channels, width = RgbStem::stem_width;
  static constexpr unsigned rows = RgbStem::pooled_rows, pixels = width / 2, strips = pixels / 8;
  // Use 32-bit DMA words throughout. The folded path decodes two
  // BF16 samples per word for the SFPU and for neighboring halos.
  static constexpr unsigned pixel_words = channels * RgbStem::pool_sample_bytes / sizeof(float);
  static constexpr unsigned stride = (width + 1) * pixel_words;
  static constexpr unsigned line_words = RgbStem::row_words, lines = RgbStem::lines;
  static constexpr unsigned pitch = RgbStem::pooled_pitch;
  static constexpr unsigned load_id = 6;
  static constexpr unsigned store_id(unsigned slot) { return 6 + slot; }
  static constexpr unsigned side = RgbStem::max_width;
  // Direct NCHW input stays in its original format during both DRAM
  // and neighbor transfers. Keep all DMA offsets in 32-bit words.
  static constexpr unsigned sample_bytes = RgbStem::planar_sample_bytes;
  static constexpr unsigned packing = sizeof(float) / sample_bytes;
  static constexpr unsigned row_bytes = side * sample_bytes;
  static constexpr unsigned row_words = row_bytes / sizeof(float);
  static constexpr unsigned plane = (lines + 1) * row_words + 32;
  static constexpr unsigned gatherers = RgbStem::gather_harts;
#ifdef SONIC_BFP8_FOLDED
  using Sample [[gnu::may_alias]] = unsigned short;
  static_assert(sample_bytes == sizeof(Sample));
#else
  using Sample = float;
#endif
  static_assert(row_bytes % 64 == 0 && plane % 16 == 0);
#ifdef SONIC_BFP8_FOLDED
  // TTNN folds a padded NCHW input into 2x2 groups with four
  // channels per pixel, including one zero channel. Store three
  // more folded rows per image segment for the overlapping 4x4
  // receptive fields. A worker can cross at most one image cut.
  static constexpr unsigned fold_width = width + 4;
  static constexpr unsigned fold_words = fold_width * 8;
  static constexpr unsigned fold_capacity = rows + 6;
  static constexpr unsigned cache_words = 3 * plane;
  static constexpr unsigned fold_offset = cache_words;
  static constexpr unsigned quantized_offset = fold_offset + fold_capacity * fold_words;
  static constexpr unsigned panel_words = 1024 / sizeof(float);
  static constexpr unsigned image_words = quantized_offset + fold_capacity * 2 * panel_words;
  static constexpr bool planar = true;  // Required by folded graph validation.
#else
  // The planar cache leaves room for two sliding 56-pixel panels.
  // Interleaved input keeps the original fixed panels at the end.
  static constexpr unsigned cache_words = (lines + 1) * line_words;
  static constexpr unsigned step = 2 * 7 * 3;
  static constexpr unsigned panel_words = pixels * pitch;
  static constexpr unsigned extra = (step * (rows - 1) + 15) & ~15u;
  static constexpr unsigned image_words = cache_words + 2 * panel_words;
  static_assert(3 * plane + 2 * extra <= cache_words);
  static_assert(step % 4 == 2 && pitch % 4 == 0);
#endif
  static_assert(image_words >= 2 * stride);
  alignas(64) float image[image_words];
  // Broadcast the contiguous filter and normalization or folded bias.
  // Reserve separate banks for signed and biased results.
  // After their last use this allocation holds two pool output rows.
  static constexpr unsigned operand_words = RgbStem::multicast_bytes / sizeof(float);
#ifdef SONIC_BFP8_FOLDED
  static constexpr unsigned pool_outputs = 7;
  // One padded exponent header and 56 mantissa rows per panel.
  static constexpr unsigned packed_bytes = (channels / 16) * (((pixels + 15) & ~15u) + pixels * 16);
  static_assert(packed_bytes == 4 * 960 && pixels % pool_outputs == 0);
#else
  static constexpr unsigned pool_outputs = 4;
  static constexpr unsigned packed_bytes = 0;
#endif
  static constexpr unsigned conv_words = operand_words + 2 * packed_bytes / sizeof(float);
  static constexpr unsigned result_words = 2 * pixels * pixel_words;
  alignas(64) float filter[conv_words > result_words ? conv_words : result_words];
  float* params() { return filter + RgbStem::pooled_filter_bytes / sizeof(float); }
  alignas(64) float sums[rows][stride];
  unsigned start, count;

#ifdef SONIC_BFP8_FOLDED
  // The raw and folded lines are dead by the time the halos arrive.
  float* panel_input(unsigned slot, unsigned) { return image + slot * stride; }
#else
  bool planar;
  // The next output row shares five of seven RGB rows. Moving each
  // patch forward by 42 samples preserves all 105 values. The new tail
  // overwrites only the next patch's retired prefix after release.
  float* panel_input(unsigned slot, unsigned row) {
    if (!planar) return image + cache_words + slot * panel_words;
    return image + 3 * plane + slot * (panel_words + extra) + step * row * sizeof(Sample) / sizeof(float);
  }

  template <bool Planar>
  auto* patch(unsigned slot, unsigned row) {
    if constexpr (Planar) return reinterpret_cast<Sample*>(panel_input(slot, row));
    else return panel_input(slot, row);
  }

#endif

  struct Signal {
    volatile unsigned value;
    void publish(unsigned n) {
      harts::fence();
      value = n;
    }
    void wait(unsigned n) const {
      while (value < n) harts::pause();
      harts::fence();
    }
  } ready[gatherers], released, math, packed, norm, finished[4];

#ifndef SONIC_BFP8_FOLDED
  // Seven consecutive windows share 57 source words. Keep the entire
  // group visible to the compiler to fold overlapping RGB loads.
  [[gnu::noinline, gnu::optimize("O3")]]
  static void expand(float* __restrict out, const float* __restrict source) {
#pragma GCC unroll 7
    for (unsigned j = 0; j < 7; ++j) {
#pragma GCC unroll 21
      for (unsigned c = 0; c < 21; ++c) out[j * pitch + c] = source[j * 6 + c];
    }
  }

  // Widen adjacent samples from a shared word using a shift or mask.
  static Sample planar_sample(const float* source, int offset) {
    if constexpr (packing == 1) {
      return source[offset];
    } else {
      const auto pair = __builtin_bit_cast(unsigned, source[offset >> 1]);
      return __builtin_bit_cast(float, (offset & 1) ? pair & 0xffff0000u : pair << 16);
    }
  }

  // Assemble the same [ky, kx, RGB] reduction order from three planes.
  // Consecutive patches overlap by five columns, exactly as in NHWC.
  [[gnu::noinline, gnu::optimize("O3")]]
  static void expand_planes(Sample* __restrict out, const float* __restrict source) {
#pragma GCC unroll 3
    for (unsigned channel = 0; channel < 3; ++channel)
#pragma GCC unroll 7
      for (unsigned j = 0; j < 7; ++j)
#pragma GCC unroll 7
        for (unsigned c = 0; c < 7; ++c)
          out[j * pitch + 3 * c + channel] = planar_sample(source + channel * plane, int(j * 2 + c) - 3);
  }

  // Assign complete groups of seven windows to BRISC and NCRISC.
  // Mask y within each image even when a worker crosses a batch boundary.
  template <bool Planar>
  void gather(unsigned lane) {
    constexpr auto share = (pixels / 7 + gatherers - 1) / gatherers * 7;
    const unsigned begin_x = lane * share;
    const unsigned extent = pixels - begin_x < share ? pixels - begin_x : share;
    for (unsigned panel = 0; panel < 2 * count; ++panel) {
      if (panel >= 2) released.wait(panel - 1);
      const unsigned row = panel / 2, y = (start + row) % width;
      const unsigned x = (panel & 1) * pixels + begin_x;
      auto* data = patch<Planar>(panel & 1, row) + begin_x * pitch;
      // Rebuild on the first local row and at image boundaries.
      const unsigned begin = Planar && row && y ? 5 : 0;
      for (unsigned dy = begin; dy < 7; ++dy) {
        const unsigned line = 2 * y + dy - 3 < RgbStem::max_width ? 2 * row + dy : lines;
        if constexpr (Planar) {
          const auto* source = image + line * row_words + 16 + 2 * x / packing;
          auto* dest = data + dy * 21;
          for (unsigned j = 0; j < extent; j += 7)
            expand_planes(dest + j * pitch, source + j * 2 / packing);
          // The planes have contiguous rows. Remove the previous/next
          // row's pixels from the two leftmost and one rightmost patch.
          if (x == 0) {
#pragma GCC unroll 9
            for (unsigned c = 0; c < 9; ++c) dest[c] = 0;
#pragma GCC unroll 3
            for (unsigned c = 0; c < 3; ++c) dest[pitch + c] = 0;
          }
          if (x + extent == width) {
#pragma GCC unroll 6
            for (unsigned c = 15; c < 21; ++c) dest[(extent - 1) * pitch + c] = 0;
          }
        } else {
          const auto* source = image + line * line_words + 16 - 3 * 3 + 6 * x;
          for (unsigned j = 0; j < extent; j += 7)
            expand(data + j * pitch + dy * 21, source + j * 6);
        }
      }
      // The 13 zeros move with the window. Keep NaNs from the next
      // patch out of the two K-tail tiles even under a zero filter.
      if (Planar && row)
        for (unsigned r = 0; r < extent; ++r)
#pragma GCC unroll 16
          for (unsigned c = 147; c < pitch; ++c) data[r * pitch + c] = 0;
      ready[lane].publish(panel + 1);
    }
  }

#else
  unsigned fold_rows() const { return count + (start % width + count > width ? 6 : 3); }

  // Pair the BF16 red and green channels in one word. Writing blue
  // in the low half of the next word also clears the padding lane.
  [[gnu::noinline, gnu::optimize("O3")]]
  void fold_input(unsigned lane) {
    using Word [[gnu::may_alias]] = unsigned;
    constexpr unsigned share = fold_width / gatherers;
    const unsigned first = lane * share;
    const unsigned last = lane + 1 == gatherers ? fold_width : first + share;
    const unsigned boundary = width - start % width + 3;
    auto* out = reinterpret_cast<Word*>(image + fold_offset);
    for (unsigned i = 0; i < fold_rows(); ++i) {
      const unsigned y = i < boundary ? start % width + i : i - boundary;
      const unsigned line = i < boundary ? i * 2 : (i - 3) * 2;
      for (unsigned dy = 0; dy < 2; ++dy) {
        auto* dest = out + i * fold_width * 8 + dy * 4;
        const auto clear = [&](unsigned x) {
          for (unsigned k = 0; k < 4; ++k) dest[x * 8 + k] = 0;
        };
        if (2 * y + dy - 3 >= side) {
          for (unsigned x = first; x < last; ++x) clear(x);
          continue;
        }
        const auto* src = reinterpret_cast<const Sample*>(image + (line + dy) * row_words + 16);
        const auto pixel = [&](unsigned x, unsigned dx, unsigned col) {
          dest[x * 8 + dx * 2] = src[col] | (unsigned(src[col + plane * 2]) << 16);
          dest[x * 8 + dx * 2 + 1] = src[col + plane * 4];
        };
        // Only the edge harts touch padding. The interior spans
        // odd/even pairs from (1,2) through (221,222).
        if (!first) {
          clear(0);
          clear(1);
          pixel(1, 1, 0);
        }
        if (last == fold_width) {
          clear(width + 1);
          pixel(width + 1, 0, side - 1);
          clear(width + 2);
          clear(width + 3);
        }
#pragma GCC unroll 4
        for (unsigned x = first ? first : 2; x < (last == fold_width ? width + 1 : last); ++x) {
          pixel(x, 0, x * 2 - 3);
          pixel(x, 1, x * 2 - 2);
        }
      }
      ready[lane].publish(i + 1);
    }
  }
#endif

#ifdef SONIC_BFP8_FOLDED
  // TRISC0 converts the folded rows to BFP8_B before the first MMA.
  // It later packs signed sums before adding the bias and ReLU.
  template <unsigned Role>
  void compute() {
    // BRISC, NCRISC and TRISC2 fold disjoint columns concurrently
    // with TRISC0 and TRISC1 processing the first ready windows.
    if constexpr (Role == 2) return fold_input(2);
    unsigned quantized = 0;
    for (unsigned panel = 0; panel < 2 * count; ++panel) {
      const auto seq = panel + 1;
      if constexpr (Role == 0) {
        const unsigned row = panel / 2 + (start % width + panel / 2 >= width ? 3 : 0);
        if (row + 4 > quantized) {
          // Quantize four rows initially, then up to three at a
          // time. A new image needs a fresh four-row window.
          const unsigned next = quantized + 3;
          const unsigned through = row + 4 > next ? row + 4 : next < fold_rows() ? next : fold_rows();
          for (const auto& signal : ready) signal.wait(through);
          bh_stem_quantize(image + fold_offset + quantized * fold_words,
                           image + quantized_offset + quantized * 2 * panel_words, through - quantized);
          quantized = through;
        }
        packed.publish(seq);
        bh_stem_unpack(image + quantized_offset + (2 * row + (panel & 1)) * panel_words, filter);
        auto* packed_panel = filter + operand_words;
        bh_stem_bias(packed_panel, params(), packed_panel + packed_bytes / sizeof(float));
        bh_stem_expand(packed_panel, sums[panel / 2] + (1 + (panel & 1) * pixels) * pixel_words);
      } else {
        packed.wait(seq);
        bh_bfp_reduce_math(pitch / 16, channels, strips, pitch / 16);
      }
    }
  }
#else
  // Preserve the FP32 rounding point after depth 128. The 19 remaining
  // elements occupy two tiles with zeroed tails. A panel's seven
  // independent accumulators share each input filter tile.
  template <unsigned Role>
  void compute() {
    for (unsigned r = 0; r < count; ++r) {
      float* out = sums[r] + channels;
      for (unsigned p = 0; p < 2; ++p) {
        const unsigned panel = r * 2 + p;
        if constexpr (Role == 0) {
          ready[0].wait(panel + 1);
          ready[1].wait(panel + 1);
          auto* data = panel_input(p, r);
          // Stream the entire contiguous 10-tile K. Keep the same
          // FP32 rounding boundary in math and pack after tile eight.
#ifdef SONIC_BFP8_WEIGHTS
          bh_split_unpack_bfp8(data, filter, 10, pitch, channels, pitch, strips, p);
#else
          bh_split_unpack(data, filter, 10, pitch, channels, pitch, strips, p);
#endif
          released.publish(panel + 1);
        } else if constexpr (Role == 1) {
          bh_split_math(8, channels, strips, 2 * p);
          bh_split_math(2, channels, strips, 1);
        } else {
          bh_split_pack(out + p * pixels * channels, 0, channels, strips, 2 * p);
          bh_split_pack(out + p * pixels * channels, 1, channels, strips, 1);
        }
      }
      // TRISC0 may borrow the other units only after math and pack
      // drain. Both must wait until it restores their configuration.
      if constexpr (Role == 0) {
        math.wait(r + 1);
        packed.wait(r + 1);
#ifdef SONIC_BFP8_ACTIVATIONS
        // Pooling compares pixels whose groups of 16 channels can
        // have different shared exponents. Round each group before
        // selecting the maximum. One in-place pass over a complete
        // row also covers the halo supplied to neighboring workers.
        constexpr unsigned chunks = width * channels / 128;
        static_assert(width * channels % 128 == 0);
        bh_conv_epilogue_bfp8(out, params(), channels, true, 2 * strips, channels);
        bh_expand_bfp8(out, out, chunks);
#else
        bh_conv_epilogue(out, params(), channels, true, 2 * strips, channels);
#endif
        norm.publish(r + 1);
      } else {
        (Role == 1 ? math : packed).publish(r + 1);
        norm.wait(r + 1);
      }
    }
  }

#endif

  void gather_inputs(unsigned lane) {
#ifdef SONIC_BFP8_FOLDED
    fold_input(lane);
#else
    planar ? gather<true>(lane) : gather<false>(lane);
#endif
  }

  [[noreturn]] void worker(unsigned role) {
    if (role == 0) compute<0>();
    if (role == 1) compute<1>();
    if (role == 2) compute<2>();
    if (role == 3) gather_inputs(1);
    finished[role].publish(1);
    for (;;) harts::pause();
  }

  static void halo(unsigned index, float* dest, const float* src) {
    for (unsigned offset = 0; offset < stride; offset += noc::max_transfer / 4) {
      const unsigned n = (stride - offset) * 4;
      noc::transfer<false>(grid::tile(index), reinterpret_cast<__UINTPTR_TYPE__>(dest + offset),
                           reinterpret_cast<__UINTPTR_TYPE__>(src + offset), n < noc::max_transfer ? n : noc::max_transfer);
    }
  }

  // Broadcast down one physical column, clipped to the active grid.
  // Keep this transaction separate from the asynchronous reads and
  // wait for one nonposted write acknowledgement per destination.
  void broadcast(unsigned index, unsigned workers) {
    constexpr unsigned bytes = RgbStem::multicast_bytes;
    const unsigned peers = workers - index > 10 ? 9 : workers - index - 1;
    const unsigned tile = grid::coord(index);
    const unsigned targets = ((tile + (1 << 6)) << 12) | (tile + (peers << 6));
    noc::broadcast(noc::Broadcast::column, tile, targets, peers, reinterpret_cast<__UINTPTR_TYPE__>(filter), bytes);
  }

  template <class IO>
  void run(IO& io, unsigned mean, unsigned inverse, unsigned gain, unsigned bias, unsigned source, unsigned weight,
           unsigned output, unsigned batch, unsigned index, unsigned workers, grid::Grid& grid,
           [[maybe_unused]] unsigned total_pixels = 0) {
    const auto split = [&](unsigned worker) { return RgbStem::range(batch * width, worker, workers); };
    const auto [first, end] = split(index);
    start = first;
    count = end - first;
    // Each planar band splits at most once at an image boundary and
    // once per piece at a bank boundary. The interleaved case has
    // up to 19 two-page rows. Those plus four four-page panels and
    // four two-page vectors fit the eight-bit transaction counter.
    static_assert(2 * lines + 4 * 4 + 4 * 2 < 256);
    const SramSpace space(io);
    SramPort port(space, 0);
    port.select(load_id);
#ifndef SONIC_BFP8_FOLDED
    planar = source < DeviceIO::sram_base;
#endif
    if (planar) {
      // Each worker reads only its two input rows per output row.
      // Neighbor halos are available once the weight broadcast drains.
      auto* cmd = port.cmd;
      cmd[5] = port.tile;
      cmd[7] = 0x2090;
      for (unsigned c = 0; c < 3; ++c) {
        auto* dest = image + c * plane + 16;
        const unsigned end_row = 2 * end;
        for (unsigned row = 2 * first; row < end_row;) {
          const unsigned left = side - row % side;
          const unsigned n = end_row - row < left ? end_row - row : left;
          const unsigned channel = row / side * 3 + c;
          const unsigned offset = (channel * side + row % side) * row_bytes;
          DeviceIO::dram<false>(source + offset, dest + (row - 2 * first + 3) * row_words,
              n * row_bytes, channel & 1, noc::max_transfer,
              [&](unsigned target, unsigned address, float* ptr, unsigned size) {
                cmd[0] = address;
                cmd[2] = target;
                cmd[3] = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
                cmd[8] = size;
                cmd[16] = 1;
                while (cmd[16]) {}
              });
          row += n;
        }
        // Guard the overreads of the three edge patches, including
        // those on the all-zero padding row. Halos arrive afterward.
        auto* first_pixel = dest + (first % width ? 0 : 3) * row_words;
        auto* past = dest + (2 * count + 3 + (end % width ? RgbStem::tail_rows : 0)) * row_words;
        for (int j = 0; j < 3; ++j) first_pixel[-1 - j] = past[j] = 0;
#pragma GCC unroll 16
        for (unsigned j = 0; j < row_words + 6; ++j) dest[lines * row_words + j - 3] = 0;
      }
    } else {
      for (unsigned i = 0; i < 2 * count + 5; ++i) {
        const unsigned row = 2 * first + i - 3;
        if (row >= batch * RgbStem::max_width) continue;
        float* data = image + i * line_words;
        port.read(source + row * RgbStem::max_width * 12, data + 16, RgbStem::max_width * 12);
#pragma GCC unroll 16
        for (unsigned j = 0; j < 16; ++j) data[j] = data[line_words - 16 + j] = 0;
      }
#pragma GCC unroll 16
      for (unsigned j = 0; j < line_words; ++j) image[lines * line_words + j] = 0;
    }
    // Only the top tile in each physical column loads weights and
    // normalization parameters. Read the panels directly to the
    // padded K pitch, then broadcast all four and the vectors at once.
    const bool sender = index % 10 == 0;
    if (sender) {
#ifdef SONIC_BFP8_WEIGHTS
      port.read(weight, filter, RgbStem::pooled_load_bytes);
#else
      for (unsigned j = 0; j < 4; ++j) {
        float* rhs = filter + j * pitch * 16;
        port.read(weight + j * 147 * 64, rhs, 147 * 64);
#pragma GCC unroll 16
        for (unsigned i = 147 * 16; i < pitch * 16; ++i) rhs[i] = 0;
      }
#endif
#ifdef SONIC_BFP8_FOLDED
      port.read(bias, params(), RgbStem::pooled_param_bytes);
#else
      port.read(mean, params(), channels * 4);
      port.read(inverse, params() + channels, channels * 4);
      port.read(gain, params() + 2 * channels, channels * 4);
      port.read(bias, params() + 3 * channels, channels * 4);
#endif
    }
    port.select(0);
#ifndef SONIC_BFP8_FOLDED
    const auto clear_tail = [](auto* bank) {
      for (unsigned r = 0; r < pixels; ++r)
#pragma GCC unroll 16
        for (unsigned c = 147; c < pitch; ++c) bank[r * pitch + c] = 0;
    };
    for (unsigned slot = 0; slot < 2; ++slot) {
      if (planar) clear_tail(patch<true>(slot, 0));
      else clear_tail(patch<false>(slot, 0));
    }
#endif
    for (auto& signal : ready) signal.value = 0;
    for (auto& signal : finished) signal.value = 0;
    released.value = 0;
    math.value = 0;
    packed.value = 0;
    norm.value = 0;
    port.wait(load_id);
    if (sender && index + 1 < workers) broadcast(index, workers);
    grid.barrier();
    if (planar) {
      // Fetch all three planes on one tag. Drain only after issuing
      // every read of the three preceding and the following lines.
      // A cut exactly between images needs no halo in either direction.
      port.select(load_id);
      for (unsigned c = 0; c < 3; ++c) {
        auto* dest = image + c * plane + 16;
        if (first % width) {
          const auto previous = split(index - 1);
          const auto* head = dest + 2 * (previous.last - previous.first) * row_words;
          port.template transfer<false>(grid::tile(index - 1), reinterpret_cast<__UINTPTR_TYPE__>(head),
                                        reinterpret_cast<__UINTPTR_TYPE__>(dest), 3 * row_bytes);
        }
        if (end % width) {
          auto* tail = dest + (2 * count + 3) * row_words;
          port.template transfer<false>(grid::tile(index + 1), reinterpret_cast<__UINTPTR_TYPE__>(dest + 3 * row_words),
                                        reinterpret_cast<__UINTPTR_TYPE__>(tail), RgbStem::tail_rows * row_bytes);
        }
      }
      port.wait(load_id);
      port.select(0);
    }
    bh_split_init();
    harts::start();
    gather_inputs(0);
    for (auto& signal : finished) signal.wait(1);
    harts::stop();
    io.mma(count * 2 * strips * RgbStem::pooled_mma);

    // Replicate the first valid pixel/row so the first tap always
    // supplies the original sign when all nine ReLU outputs are zero.
    for (unsigned r = 0; r < count; ++r)
#pragma GCC unroll 16
      for (unsigned c = 0; c < pixel_words; ++c) sums[r][c] = sums[r][pixel_words + c];
    grid.barrier();
    if (first % 2 == 0 && first % width) {
      const auto previous = split(index - 1);
      halo(index - 1, panel_input(0, 0), sums[previous.last - previous.first - 1]);
    }
    if (end % 2) halo(index + 1, panel_input(1, 0), sums[0]);
    unsigned written = 0;
    for (unsigned row = first + (first & 1); row < end; row += 2) {
      const auto* center = sums[row - first];
      const auto* upper = row == first ? panel_input(0, 0) : sums[row - first - 1];
      const auto* lower = row + 1 == end ? panel_input(1, 0) : sums[row - first + 1];
      // The filter is dead. Reuse its space for two rows so NoC
      // can write one while the SFPU reduces the other.
      const unsigned slot = written++ & 1;
      if (written > 2) port.wait(store_id(slot));
      auto* results = filter + slot * pixels * pixel_words;
      bh_pool_rows(row % width ? upper : center, center, lower, results, pixels / pool_outputs);
      harts::fence();
      port.select(store_id(slot));
#ifdef SONIC_BFP8_FOLDED
      // PACR writes four contiguous BF16 panels, one per 16 channels.
      // Keep each panel contiguous across image waves in striped L1.
      for (unsigned c = 0; c < channels / 16; ++c) {
        const unsigned offset = c * total_pixels + row / 2 * pixels;
        port.template copy<true>(output + offset * 32, results + c * pixels * 8, pixels * 32);
      }
#else
      port.template copy<true>(output + row / 2 * pixels * channels * 4, results, pixels * channels * 4);
#endif
    }
    if (written) port.wait(store_id(0));
    if (written > 1) port.wait(store_id(1));
    port.select(0);
  }
};
static_assert(RgbStem::pooled_filter_bytes % 64 == 0 && RgbStem::multicast_bytes <= sizeof(StemPool::filter));
static_assert(StemPool::result_words * sizeof(float) <= sizeof(StemPool::filter));
#ifndef SONIC_BFP8_FOLDED
static_assert(sizeof(StemPool) <= 372864);
#endif
static_assert(StemPool::cache_words * sizeof(float) == RgbStem::pooled_cache_bytes);
}  // namespace sonic::blackhole
