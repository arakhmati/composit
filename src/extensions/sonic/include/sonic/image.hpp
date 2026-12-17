#pragma once

#include "lazy_computation.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>

namespace sonic::image {

// Pointer-backed Sonic tensors keep both activations and results in the caller's buffers.
template <std::size_t... Dims>
auto view(auto* storage) {
  return lazy_computation::as_lazy_computation<float, shape::shape_t<Dims...>>(storage)();
}

template <int64_t N, int64_t H, int64_t W, int64_t C>
void nearest_2x(const float* input, float* output) {
  auto source = view<N, H, W, C>(input);
  auto dest = view<N, 2 * H, 2 * W, C>(output);
  for (int64_t row = 0; row < N * 2 * H; ++row) {
    for (int64_t x = 0; x < 2 * W; ++x) {
      std::copy_n(&source[((row / 2) * W + x / 2) * C], C, &dest[(row * 2 * W + x) * C]);
    }
  }
}

template <int64_t OC>
inline constexpr int64_t block = OC % 32 == 0 ? 2 * simd::max_lanes :
                                 OC % 16 == 0 ? 16 : OC % 8 == 0 ? 8 : 1;

// Each worker can stream the same immutable K x Block panels. Dynamic
// filters instead transpose one block at a time into private scratch.
template <int64_t OC, int64_t K>
void prepare(const float* weights, float* output) {
  using namespace lazy_computation;
  constexpr int64_t Block = block<OC>;
  for (int64_t oc = 0; oc < OC; oc += Block) {
    auto filters = as_lazy_computation<float, shape::shape_t<Block, K>>(weights + oc * K);
    evaluate_to(transpose<order_t<1, 0>>(filters), output + oc * K);
  }
}

template <int64_t N, int64_t H, int64_t W, int64_t C,
          int64_t KH, int64_t KW, int64_t SH, int64_t SW, int64_t PH, int64_t PW>
struct window {
  static constexpr int64_t OH = (H + 2 * PH - KH) / SH + 1;
  static constexpr int64_t OW = (W + 2 * PW - KW) / SW + 1;

  template <int64_t OC>
  static constexpr bool tiled = simd::max_lanes == 16 && OH * OW >= 4096 && KH == 3 && KW == 3 &&
                                SH == 1 && SW == 1 && C % 128 == 0 && OC % 128 == 0;

  template <int64_t OC>
  static constexpr int64_t panels = tiled<OC> ? (OC % 256 == 0 ? 256 : 128) : block<OC>;

  template <int64_t OC>
  using filter_panel = tensor::aligned_array<float, KH * KW * C * panels<OC>>;

  static void max_pool(const float* input, float* output) {
    const auto source = view<N, H, W, C>(input);
    auto dest = view<N, OH, OW, C>(output);
    for (int64_t row = 0; row < N * OH; ++row) {
      for (int64_t ox = 0; ox < OW; ++ox) {
        const int64_t offset = (row * OW + ox) * C;
        std::fill_n(&dest[offset], C, -std::numeric_limits<float>::infinity());
        for (int64_t ky = 0; ky < KH; ++ky) {
          const int64_t y = (row % OH) * SH + ky - PH;
          if (y < 0 || y >= H) continue;
          for (int64_t kx = 0; kx < KW; ++kx) {
            const int64_t x = ox * SW + kx - PW;
            if (x < 0 || x >= W) continue;
            const int64_t pixel = ((row / OH * H + y) * W + x) * C;
            for (int64_t c = 0; c < C; ++c) {
              const float value = source[pixel + c];
              if (std::isnan(value) || value > dest[offset + c]) dest[offset + c] = value;
            }
          }
        }
      }
    }
  }

  // The six-pixel by four-vector microkernel uses 24 accumulator registers.
  // Keep a 128-channel slice of the filters (32 KiB) hot across four microtiles.
  template <int64_t OC, bool WithBias>
  static void tiled_convolution(const float* input,
                                const float* weights,
                                float* output,
                                int64_t begin,
                                int64_t end,
                                filter_panel<OC>& scratch,
                                const float* bias) {
    using namespace lazy_computation;
    using Compute = simd::fp32<simd::max_lanes>;
    using Value = typename Compute::value;
    constexpr int64_t Pixels = 6, Vectors = 4, Lanes = simd::max_lanes;
    constexpr int64_t Block = Vectors * Lanes, Chunk = 128;
    constexpr int64_t Width = 4 * Pixels, Rows = 4;
    constexpr int64_t K = KH * KW * C;
    constexpr int64_t Group = panels<OC>;
    auto source = view<N, H, W, C>(input);
    auto dest = view<N, OH, OW, OC>(output);
    static constexpr float zero[Chunk] = {};

    auto update = [&](const float* panel, int64_t row, int64_t oc, int64_t bx,
                      int64_t y, int64_t ky, int64_t kx, int64_t start) {
      const auto* tile = panel + ((ky * KW + kx) * C + start) * Block;
      const bool initial = ky == 0 && kx == 0 && start == 0;
      [[maybe_unused]] const bool final = ky + 1 == KH && kx + 1 == KW && start + Chunk == C;
      for (int64_t ox = bx; ox < std::min(OW, bx + Width); ox += Pixels) {
        float* out = &dest[(row * OW + ox) * OC + oc];
        Value sums[Pixels][Vectors] = {};
        if (!initial) {
          for (int64_t p = 0; p < Pixels && ox + p < OW; ++p)
            for (int64_t j = 0; j < Vectors; ++j)
              sums[p][j] = Compute::load(out + p * OC + j * Lanes);
        }
        const float* pixels[Pixels];
        for (int64_t p = 0; p < Pixels; ++p) {
          const int64_t x = ox + p + kx - PW;
          pixels[p] = y < 0 || y >= H || x < 0 || x >= W
                          ? zero : &source[((row / OH * H + y) * W + x) * C + start];
        }
        for (int64_t ic = 0; ic < Chunk; ++ic) {
          Value filters[Vectors];
          simd::unroll<Vectors>([&](auto j) {
            filters[j] = Compute::load(tile + ic * Block + j * Lanes);
          });
          simd::unroll<Pixels>([&](auto p) {
            const float x = pixels[p][ic];
            simd::unroll<Vectors>([&](auto j) {
              sums[p][j] = Compute::fmadd(x, filters[j], sums[p][j]);
            });
          });
        }
        for (int64_t p = 0; p < Pixels && ox + p < OW; ++p) {
          for (int64_t j = 0; j < Vectors; ++j) {
            if constexpr (WithBias) {
              if (final) sums[p][j] += Compute::load(bias + oc + j * Lanes);
            }
            Compute::store(out + p * OC + j * Lanes, sums[p][j]);
          }
        }
      }
    };

    for (int64_t group = 0; group < OC; group += Group) {
      // Pack dynamic OHWI filters once, then cycle through the channel blocks
      // while the input stripe is still in cache.
      for (int64_t first = 0; first < Group; first += Block) {
        auto filters = as_lazy_computation<float, shape::shape_t<Block, K>>(weights + (group + first) * K);
        evaluate_to(transpose<order_t<1, 0>>(filters), scratch.data() + first * K);
      }
      for (int64_t stripe = begin; stripe < end; stripe += Rows) {
        for (int64_t first = 0; first < Group; first += Block) {
          const auto* panel = scratch.data() + first * K;
          const int64_t oc = group + first;
          for (int64_t row = stripe; row < std::min(end, stripe + Rows); ++row) {
            for (int64_t bx = 0; bx < OW; bx += Width) {
              for (int64_t ky = 0; ky < KH; ++ky) {
                const int64_t y = row % OH + ky - PH;
                for (int64_t kx = 0; kx < KW; ++kx) {
                  for (int64_t start = 0; start < C; start += Chunk) {
                    update(panel, row, oc, bx, y, ky, kx, start);
                  }
                }
              }
            }
          }
        }
      }
    }
  }

  // Each worker owns [begin, end) rows of the flattened (batch, output height) axis.
  template <int64_t OC, bool WithBias, bool Packed>
  static void convolution(const float* input,
                          const float* weights,
                          float* output,
                          int64_t begin,
                          int64_t end,
                          filter_panel<OC>* scratch,
                          const float* bias = nullptr) {
    if constexpr (tiled<OC>) {
      static_assert(!Packed);
      return tiled_convolution<OC, WithBias>(input, weights, output, begin, end, *scratch, bias);
    }
    constexpr int64_t K = KH * KW * C;
    constexpr int64_t Block = block<OC>;
    constexpr int64_t Lanes = Block == 32 ? 16 : Block == 1 ? 1 : 8;
    constexpr int64_t Pixels = Lanes == 16 ? 8 : 4;
    constexpr int64_t Vectors = Block / Lanes;
    using Compute = simd::fp32<Lanes>;
    using Value = typename Compute::value;
    auto source = view<N, H, W, C>(input);
    auto dest = view<N, OH, OW, OC>(output);
    static constexpr float zero[C] = {};

    // Transpose a block of OHWI filters so adjacent lanes compute different
    // output channels. The dot products retain the original HWC summation order.
    for (int64_t oc = 0; oc < OC; oc += Block) {
      const float* panel = weights + oc * K;
      if constexpr (!Packed) {
        prepare<Block, K>(panel, scratch->data());
        panel = scratch->data();
      }
      Value offsets[Vectors];
      if constexpr (WithBias) {
        auto channels = view<OC>(bias);
        for (int64_t j = 0; j < Vectors; ++j) {
          offsets[j] = Compute::load(&channels[oc + j * Lanes]);
        }
      }
      for (int64_t row = begin; row < end; ++row) {
        for (int64_t ox = 0; ox < OW; ox += Pixels) {
          Value sums[Pixels][Vectors] = {};
          for (int64_t ky = 0; ky < KH; ++ky) {
            const int64_t y = row % OH * SH + ky - PH;
            if (y < 0 || y >= H) continue;
            for (int64_t kx = 0; kx < KW; ++kx) {
              const float* pixels[Pixels];
              for (int64_t p = 0; p < Pixels; ++p) {
                const int64_t x = (ox + p) * SW + kx - PW;
                pixels[p] = x < 0 || x >= W ? zero : &source[((row / OH * H + y) * W + x) * C];
              }
              for (int64_t ic = 0; ic < C; ++ic) {
                for (int64_t j = 0; j < Vectors; ++j) {
                  const auto filter = Compute::load(panel + ((ky * KW + kx) * C + ic) * Block + j * Lanes);
                  for (int64_t p = 0; p < Pixels; ++p) {
                    sums[p][j] = Compute::fmadd(pixels[p][ic], filter, sums[p][j]);
                  }
                }
              }
            }
          }
          for (int64_t p = 0; p < Pixels && ox + p < OW; ++p) {
            for (int64_t j = 0; j < Vectors; ++j) {
              // Add bias after the dot product so fusion preserves FP32 rounding.
              if constexpr (WithBias) sums[p][j] += offsets[j];
              Compute::store(&dest[(row * OW + ox + p) * OC + oc + j * Lanes], sums[p][j]);
            }
          }
        }
      }
    }
  }
};

}  // namespace sonic::image
