#pragma once

#include "blackhole_harts.hpp"
#include "blackhole_io.hpp"
#include "blackhole_multicast.hpp"
#include "blackhole_split.hpp"
#include "blackhole_stem.hpp"

asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_STEM_POOL, 1");

namespace sonic::blackhole {

extern "C" void bh_pool_rows(const float* upper, const float* center, const float* lower, float* dest);

// A worker owns complete output rows from convolution through pooling.
// The only activation exchange between those kernels is a one-row halo
// at a worker cut. The two patch banks become the receive buffers.
struct alignas(64) StemPool {
  static constexpr unsigned channels = RgbStem::channels, width = RgbStem::stem_width;
  static constexpr unsigned rows = RgbStem::pooled_rows, pixels = width / 2, strips = pixels / 8;
  static constexpr unsigned stride = (width + 1) * channels;
  static constexpr unsigned line_words = RgbStem::row_words, lines = RgbStem::lines;
  static constexpr unsigned pitch = 160;
  alignas(64) float image[lines + 1][line_words];  // Last line is entirely padding.
  alignas(64) float filter[4 * pitch * 16], params[4 * channels];
  alignas(64) float input[2][pixels * pitch];
  alignas(64) float sums[rows][stride];
  unsigned start, count;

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

  // BRISC and NCRISC each fill half of a 56-pixel panel while the
  // TRISCs consume the previous one. Mask y within each image even
  // when the worker's flat range crosses a batch boundary.
  void gather(unsigned half) {
    for (unsigned panel = 0; panel < 2 * count; ++panel) {
      if (panel >= 2) released.wait(panel - 1);
      const unsigned row = panel / 2, y = (start + row) % width;
      const unsigned x = (panel & 1) * pixels + half * (pixels / 2);
      auto* data = input[panel & 1] + half * (pixels / 2) * pitch;
      for (unsigned dy = 0; dy < 7; ++dy) {
        const unsigned line = 2 * y + dy - 3 < RgbStem::max_width ? 2 * row + dy : lines;
        const auto* source = image[line] + 16 - 3 * 3 + 6 * x;
        for (unsigned j = 0; j < pixels / 2; j += 7)
          expand(data + j * pitch + dy * 21, source + j * 6);
      }
      ready[half].publish(panel + 1);
    }
  }

  // Preserve the FP32 rounding point after depth 128. The 19 remaining
  // elements occupy two tiles with pre-zeroed tails. A panel's seven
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
          bh_split_unpack(input[p], filter, 8, pitch, channels, pitch, strips);
          bh_split_unpack(input[p] + 128, filter + 128 * 16, 2, pitch, channels, pitch, strips);
          released.publish(panel + 1);
        } else if constexpr (Role == 1) {
          bh_split_math(8, channels, strips);
          bh_split_math(2, channels, strips);
        } else {
          bh_split_pack(out + p * pixels * channels, 0, channels, strips);
          bh_split_pack(out + p * pixels * channels, 1, channels, strips);
        }
      }
      // TRISC0 may borrow the other units only after math and pack
      // drain. Both must wait until it restores their configuration.
      if constexpr (Role == 0) {
        math.wait(r + 1);
        packed.wait(r + 1);
        bh_conv_epilogue(out, params, channels, true, 2 * strips, channels);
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
    if (role == 3) gather(1);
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

  template <class IO>
  void run(IO& io, unsigned mean, unsigned inverse, unsigned gain, unsigned bias, unsigned source, unsigned weight,
           unsigned output, unsigned batch, unsigned index, unsigned workers, grid::Grid& grid) {
    const auto split = [&](unsigned worker) { return RgbStem::range(batch * width, worker, workers); };
    const auto [first, end] = split(index);
    start = first;
    count = end - first;
    // One sender per physical column broadcasts directly into each
    // padded filter panel, leaving the host's packed layout unchanged.
    for (unsigned j = 0; j < 4; ++j) {
      float* rhs = filter + j * pitch * 16;
      replicate_filter(io, grid, weight + j * 147 * 64, rhs, 147 * 64);
#pragma GCC unroll 16
      for (unsigned i = 147 * 16; i < pitch * 16; ++i) rhs[i] = 0;
    }
    ConvEpilogue{params}.load(io, mean, inverse, gain, bias, 0, channels);
    for (unsigned i = 0; i < 2 * count + 5; ++i) {
      const unsigned row = 2 * first + i - 3;
      if (row >= batch * RgbStem::max_width) continue;
      float* data = image[i];
      io.read(source + row * RgbStem::max_width * 12, data + 16, RgbStem::max_width * 12);
#pragma GCC unroll 16
      for (unsigned j = 0; j < 16; ++j) data[j] = data[line_words - 16 + j] = 0;
    }
#pragma GCC unroll 16
    for (float& x : image[lines]) x = 0;
    for (auto& bank : input)
      for (unsigned r = 0; r < pixels; ++r)
#pragma GCC unroll 16
        for (unsigned c = 147; c < pitch; ++c) bank[r * pitch + c] = 0;
    for (auto& signal : ready) signal.value = 0;
    for (auto& signal : finished) signal.value = 0;
    released.value = 0;
    math.value = 0;
    packed.value = 0;
    norm.value = 0;
    bh_split_init();
    harts::start();
    gather(0);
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
      halo(index - 1, input[0], sums[previous.last - previous.first - 1]);
    }
    if (end % 2) halo(index + 1, input[1], sums[0]);
    for (unsigned row = first + (first & 1); row < end; row += 2) {
      const auto* center = sums[row - first];
      const auto* upper = row == first ? input[0] : sums[row - first - 1];
      const auto* lower = row + 1 == end ? input[1] : sums[row - first + 1];
      // The filter is dead. Reuse its space for one row of packed results.
      for (unsigned x = 0; x < width; x += 8) {
        const unsigned c = x * channels;
        bh_pool_rows((row % width ? upper : center) + c, center + c, lower + c, filter + c / 2);
      }
      io.write(output + row / 2 * pixels * channels * 4, filter, pixels * channels * 4);
    }
  }
};
static_assert(sizeof(StemPool) <= 372864);
static_assert(sizeof(StemPool::image) == RgbStem::pooled_cache_bytes);
}  // namespace sonic::blackhole
