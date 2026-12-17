#pragma once

#include "lazy_computation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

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

template <int64_t N, int64_t H, int64_t W, int64_t C,
          int64_t KH, int64_t KW, int64_t SH, int64_t SW, int64_t PH, int64_t PW>
struct window {
  static constexpr int64_t OH = (H + 2 * PH - KH) / SH + 1;
  static constexpr int64_t OW = (W + 2 * PW - KW) / SW + 1;

  template <int64_t OC>
  static constexpr int64_t block = OC % 16 == 0 ? 16 : OC % 8 == 0 ? 8 : 1;

  template <int64_t OC>
  using filter_panel = tensor::aligned_array<float, KH * KW * C * block<OC>>;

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

  // Each worker owns [begin, end) rows of the flattened (batch, output height) axis.
  template <int64_t OC, bool WithBias = false>
  static void convolution(const float* input,
                          const float* weights,
                          float* output,
                          int64_t begin,
                          int64_t end,
                          filter_panel<OC>& scratch,
                          const float* bias = nullptr) {
    using namespace lazy_computation;
    constexpr int64_t K = KH * KW * C;
    constexpr int64_t Pixels = 4;
    constexpr int64_t Block = block<OC>;
    constexpr int64_t Lanes = Block == 1 ? 1 : tensor::vector8_float32::size;
    constexpr int64_t Vectors = Block / Lanes;
    using Compute = std::conditional_t<Lanes == 8, tensor::vector8_float32, float>;
    auto source = view<N, H, W, C>(input);
    auto dest = view<N, OH, OW, OC>(output);
    static constexpr float zero[C] = {};

    // Transpose a block of OHWI filters so adjacent lanes compute different
    // output channels. The dot products retain the original HWC summation order.
    const auto panel = view<K, Block>(scratch.data());
    auto load = [&](int64_t i) { return panel.template load<Compute>(i); };
    using Value = decltype(load(0));
    for (int64_t oc = 0; oc < OC; oc += Block) {
      auto filters = as_lazy_computation<float, shape::shape_t<Block, K>>(weights + oc * K);
      evaluate_to(transpose<order_t<1, 0>>(filters), scratch.data());
      Value offsets[Vectors];
      if constexpr (WithBias) {
        const auto channels = view<OC>(bias);
        for (int64_t j = 0; j < Vectors; ++j) {
          offsets[j] = channels.template load<Compute>(oc + j * Lanes);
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
                  const auto filter = load(((ky * KW + kx) * C + ic) * Block + j * Lanes);
                  for (int64_t p = 0; p < Pixels; ++p) {
                    if constexpr (Lanes == 8) {
                      sums[p][j] = _mm256_fmadd_ps(filter, _mm256_set1_ps(pixels[p][ic]), sums[p][j]);
                    } else {
                      sums[p][j] += filter * pixels[p][ic];
                    }
                  }
                }
              }
            }
          }
          for (int64_t p = 0; p < Pixels && ox + p < OW; ++p) {
            for (int64_t j = 0; j < Vectors; ++j) {
              // Add bias after the dot product so fusion preserves FP32 rounding.
              if constexpr (WithBias) {
                if constexpr (Lanes == 8) {
                  sums[p][j] = _mm256_add_ps(sums[p][j], offsets[j]);
                } else {
                  sums[p][j] += offsets[j];
                }
              }
              dest.template store<Compute>((row * OW + ox + p) * OC + oc + j * Lanes, sums[p][j]);
            }
          }
        }
      }
    }
  }
};

}  // namespace sonic::image
