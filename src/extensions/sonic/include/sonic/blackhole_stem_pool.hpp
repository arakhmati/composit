#pragma once

#ifdef SONIC_BFP8_ACTIVATIONS
#include "blackhole_bfp_act.hpp"
#endif
#include "blackhole_harts.hpp"
#include "blackhole_io.hpp"
#include "blackhole_split.hpp"
#include "blackhole_sram_port.hpp"
#include "blackhole_stem.hpp"

asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_STEM_POOL, 1");

namespace sonic::blackhole {

extern "C" void bh_pool_rows(const float* upper, const float* center, const float* lower, float* dest, unsigned strips);

// A worker owns complete output rows from convolution through pooling.
// The only activation exchange between those kernels is a one-row halo
// at a worker cut. The two patch banks become the receive buffers.
struct alignas(64) StemPool {
  static constexpr unsigned channels = RgbStem::channels, width = RgbStem::stem_width;
  static constexpr unsigned rows = RgbStem::pooled_rows, pixels = width / 2, strips = pixels / 8;
  static constexpr unsigned stride = (width + 1) * channels;
  static constexpr unsigned line_words = RgbStem::row_words, lines = RgbStem::lines;
  static constexpr unsigned pitch = RgbStem::pooled_pitch;
  static constexpr unsigned load_id = 6;
  static constexpr unsigned store_id(unsigned slot) { return 6 + slot; }
  // The planar cache leaves room for two sliding 56-pixel panels.
  // Interleaved input keeps the original fixed panels at the end.
  static constexpr unsigned cache_words = (lines + 1) * line_words;
  static constexpr unsigned step = 2 * 7 * 3;
  static constexpr unsigned panel_words = pixels * pitch;
  static constexpr unsigned extra = (step * (rows - 1) + 15) & ~15u;
  alignas(64) float image[cache_words + 2 * panel_words];
  // Broadcast one contiguous filter and four FP32 vectors. After
  // their last use this allocation holds two FP32 pool output rows.
  static constexpr unsigned operand_words = RgbStem::multicast_bytes / sizeof(float);
  static constexpr unsigned result_words = 2 * pixels * channels;
  alignas(64) float filter[operand_words > result_words ? operand_words : result_words];
  float* params() { return filter + RgbStem::pooled_filter_bytes / sizeof(float); }
  alignas(64) float sums[rows][stride];
  static constexpr unsigned side = RgbStem::max_width;
  // Direct NCHW input stays in its original format during both DRAM
  // and neighbor transfers. Keep all DMA offsets in 32-bit words.
  static constexpr unsigned sample_bytes = RgbStem::planar_sample_bytes;
  static constexpr unsigned packing = sizeof(float) / sample_bytes;
  static constexpr unsigned row_bytes = side * sample_bytes;
  static constexpr unsigned row_words = row_bytes / sizeof(float);
  static constexpr unsigned plane = (lines + 1) * row_words + 32;
  static_assert(row_bytes % 64 == 0 && plane % 16 == 0);
  static_assert(3 * plane + 2 * extra <= cache_words);
  static_assert(step % 4 == 2 && pitch % 4 == 0);
  unsigned start, count;
  bool planar;

  // The next output row shares five of seven RGB rows. Moving each
  // patch forward by 42 words preserves all 105 values. The new tail
  // overwrites only the next patch's retired prefix after release.
  float* panel_input(unsigned slot, unsigned row) {
    if (!planar) return image + cache_words + slot * panel_words;
    return image + 3 * plane + slot * (panel_words + extra) + step * row;
  }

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
  } ready[2], released, math, packed, norm, finished[4];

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

  // Expand packed little-endian BF16 at the first FP32 consumer.
  // Adjacent samples share an aligned word. A shift or mask preserves
  // all input bits without FP arithmetic, including the left halo.
  static float planar_sample(const float* source, int offset) {
    if constexpr (packing == 1) return source[offset];
    const auto pair = __builtin_bit_cast(unsigned, source[offset >> 1]);
    return __builtin_bit_cast(float, (offset & 1) ? pair & 0xffff0000u : pair << 16);
  }

  // Assemble the same [ky, kx, RGB] reduction order from three planes.
  // Consecutive patches overlap by five columns, exactly as in NHWC.
  [[gnu::noinline, gnu::optimize("O3")]]
  static void expand_planes(float* __restrict out, const float* __restrict source) {
#pragma GCC unroll 3
    for (unsigned channel = 0; channel < 3; ++channel)
#pragma GCC unroll 7
      for (unsigned j = 0; j < 7; ++j)
#pragma GCC unroll 7
        for (unsigned c = 0; c < 7; ++c)
          out[j * pitch + 3 * c + channel] = planar_sample(source + channel * plane, int(j * 2 + c) - 3);
  }

  // BRISC and NCRISC each fill half of a 56-pixel panel while the
  // TRISCs consume the previous one. Mask y within each image even
  // when the worker's flat range crosses a batch boundary.
  template <bool Planar>
  void gather(unsigned half) {
    for (unsigned panel = 0; panel < 2 * count; ++panel) {
      if (panel >= 2) released.wait(panel - 1);
      const unsigned row = panel / 2, y = (start + row) % width;
      const unsigned x = (panel & 1) * pixels + half * (pixels / 2);
      auto* data = panel_input(panel & 1, row) + half * (pixels / 2) * pitch;
      // Rebuild on the first local row and at image boundaries.
      const unsigned begin = Planar && row && y ? 5 : 0;
      for (unsigned dy = begin; dy < 7; ++dy) {
        const unsigned line = 2 * y + dy - 3 < RgbStem::max_width ? 2 * row + dy : lines;
        if constexpr (Planar) {
          const auto* source = image + line * row_words + 16 + 2 * x / packing;
          auto* dest = data + dy * 21;
          for (unsigned j = 0; j < pixels / 2; j += 7)
            expand_planes(dest + j * pitch, source + j * 2 / packing);
          // The planes have contiguous rows. Remove the previous/next
          // row's pixels from the two leftmost and one rightmost patch.
          if (x == 0) {
#pragma GCC unroll 9
            for (unsigned c = 0; c < 9; ++c) dest[c] = 0;
#pragma GCC unroll 3
            for (unsigned c = 0; c < 3; ++c) dest[pitch + c] = 0;
          }
          if (x + pixels / 2 == width) {
#pragma GCC unroll 6
            for (unsigned c = 15; c < 21; ++c) dest[(pixels / 2 - 1) * pitch + c] = 0;
          }
        } else {
          const auto* source = image + line * line_words + 16 - 3 * 3 + 6 * x;
          for (unsigned j = 0; j < pixels / 2; j += 7)
            expand(data + j * pitch + dy * 21, source + j * 6);
        }
      }
      // The 13 zeros move with the window. Keep NaNs from the next
      // patch out of the two K-tail tiles even under a zero filter.
      if (Planar && row)
        for (unsigned r = 0; r < pixels / 2; ++r)
#pragma GCC unroll 16
          for (unsigned c = 147; c < pitch; ++c) data[r * pitch + c] = 0;
      ready[half].publish(panel + 1);
    }
  }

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

  [[noreturn]] void worker(unsigned role) {
    if (role == 0) compute<0>();
    if (role == 1) compute<1>();
    if (role == 2) compute<2>();
    if (role == 3) planar ? gather<true>(1) : gather<false>(1);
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
           unsigned output, unsigned batch, unsigned index, unsigned workers, grid::Grid& grid) {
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
    planar = source < DeviceIO::sram_base;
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
        auto* past = dest + (2 * count + 3 + (end % width ? 2 : 0)) * row_words;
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
      port.read(mean, params(), channels * 4);
      port.read(inverse, params() + channels, channels * 4);
      port.read(gain, params() + 2 * channels, channels * 4);
      port.read(bias, params() + 3 * channels, channels * 4);
    }
    port.select(0);
    for (unsigned slot = 0; slot < 2; ++slot) {
      auto* bank = panel_input(slot, 0);
      for (unsigned r = 0; r < pixels; ++r)
#pragma GCC unroll 16
        for (unsigned c = 147; c < pitch; ++c) bank[r * pitch + c] = 0;
    }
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
      // Stride two consumes three preceding and two following lines.
      // A cut exactly between images needs no halo in either direction.
      for (unsigned c = 0; c < 3; ++c) {
        auto* dest = image + c * plane + 16;
        if (first % width) {
          const auto previous = split(index - 1);
          noc::transfer<false>(grid::tile(index - 1), reinterpret_cast<__UINTPTR_TYPE__>(dest),
              reinterpret_cast<__UINTPTR_TYPE__>(dest + 2 * (previous.last - previous.first) * row_words), 3 * row_bytes);
        }
        if (end % width) {
          noc::transfer<false>(grid::tile(index + 1), reinterpret_cast<__UINTPTR_TYPE__>(dest + (2 * count + 3) * row_words),
              reinterpret_cast<__UINTPTR_TYPE__>(dest + 3 * row_words), 2 * row_bytes);
        }
      }
    }
    bh_split_init();
    harts::start();
    planar ? gather<true>(0) : gather<false>(0);
    for (auto& signal : finished) signal.wait(1);
    harts::stop();
    io.mma(count * 2 * strips * 40);

    // Replicate the first valid pixel/row so the first tap always
    // supplies the original sign when all nine ReLU outputs are zero.
    for (unsigned r = 0; r < count; ++r)
#pragma GCC unroll 16
      for (unsigned c = 0; c < channels; ++c) sums[r][c] = sums[r][channels + c];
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
      auto* results = filter + slot * pixels * channels;
      bh_pool_rows(row % width ? upper : center, center, lower, results, width / 8);
      harts::fence();
      port.select(store_id(slot));
      port.template copy<true>(output + row / 2 * pixels * channels * 4, results, pixels * channels * 4);
    }
    if (written) port.wait(store_id(0));
    if (written > 1) port.wait(store_id(1));
    port.select(0);
  }
};
static_assert(RgbStem::pooled_filter_bytes % 64 == 0 && RgbStem::multicast_bytes <= sizeof(StemPool::filter));
static_assert(2 * StemPool::pixels * StemPool::channels * sizeof(float) <= sizeof(StemPool::filter));
static_assert(sizeof(StemPool) <= 372864);
static_assert(StemPool::cache_words * sizeof(float) == RgbStem::pooled_cache_bytes);
}  // namespace sonic::blackhole
