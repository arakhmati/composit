#pragma once

#include "pointwise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sonic::normalization {

template <bool Silu>
inline auto affine(auto input, auto mean, auto deviation, auto scale, auto bias) {
  const auto value = ((input - mean) / deviation) * scale + bias;
  if constexpr (Silu) return pointwise::silu(value);
  else return value;
}

// LayerNorm over the last axis and channels-first GroupNorm both have
// contiguous reductions. A worker computes all three passes for each row.
template <int64_t Rows, int64_t Groups, int64_t Channels, int64_t Spatial, bool Silu>
void row_norm(const float* input, const float* scale, const float* bias, float epsilon,
              float* output, const auto& dispatch) {
  constexpr int64_t Width = Channels * Spatial;
  dispatch(Rows, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const float* source = input + row * Width;
      float* dest = output + row * Width;
      // Accumulate independent FP64 lanes. Subtract the rounded FP32 mean
      // before squaring, just as in the unfused variance expression.
      const auto average = [&]<bool Variance>(float mean) {
        constexpr int64_t full = Width - Width % 8;
        double sum = 0;
        if constexpr (full) {
          auto low = _mm256_setzero_pd(), high = _mm256_setzero_pd();
          for (int64_t i = 0; i < full; i += 8) {
            auto values = _mm256_loadu_ps(source + i);
            if constexpr (Variance) {
              values -= _mm256_set1_ps(mean);
              values *= values;
            }
            low += _mm256_cvtps_pd(_mm256_castps256_ps128(values));
            high += _mm256_cvtps_pd(_mm256_extractf128_ps(values, 1));
          }
          const auto partials = low + high;
          for (int lane = 0; lane < 4; ++lane) sum += partials[lane];
        }
        for (int64_t i = full; i < Width; ++i) {
          const float centered = source[i] - mean;
          sum += Variance ? centered * centered : source[i];
        }
        return static_cast<float>(sum / Width);
      };
      const float mean = average.template operator()<false>(0.0f);
      const float deviation = std::sqrt(average.template operator()<true>(mean) + epsilon);
      for (int64_t i = 0; i < Width; ++i) {
        const auto c = (row % Groups) * Channels + i / Spatial;
        dest[i] = affine<Silu>(source[i], mean, deviation, scale[c], bias[c]);
      }
    }
  });
}

// NHWC GroupNorm. Split spatially so each worker reads consecutive pixels
// and accumulates all channels in parallel. Fixed partitions give the same
// reductions at every thread count, including a single-threaded forward.
template <int64_t Batch, int64_t Pixels, int64_t Channels, int64_t Groups, bool Silu>
void group_norm(const float* input, const float* scale, const float* bias, float epsilon,
                float* output, const auto& dispatch) {
  static_assert(Channels % Groups == 0);
  constexpr int64_t Width = Channels / Groups;
  constexpr int64_t Volume = Pixels * Channels;
  constexpr int64_t Blocks = std::min<int64_t>({Pixels, (Volume + 8191) / 8192, 16, 16384 / Channels});
  static_assert(Blocks > 0);
  alignas(64) double partials[Blocks][Channels];
  alignas(64) float mean[Channels], deviation[Channels];
  for (int64_t n = 0; n < Batch; ++n) {
    const float* source = input + n * Volume;
    const auto reduce = [&]<bool Variance>(float* result) {
      dispatch(Blocks, [&](int64_t begin, int64_t end) {
        for (int64_t block = begin; block < end; ++block) {
          double* totals = partials[block];
          std::fill_n(totals, Channels, 0.0);
          const int64_t stop = (block + 1) * Pixels / Blocks;
          for (int64_t p = block * Pixels / Blocks; p < stop; ++p) {
            const float* pixel = source + p * Channels;
            for (int64_t c = 0; c < Channels; ++c) {
              if constexpr (Variance) {
                const float centered = pixel[c] - mean[c];
                totals[c] += centered * centered;
              } else {
                totals[c] += pixel[c];
              }
            }
          }
        }
      });
      for (int64_t g = 0; g < Groups; ++g) {
        double total = 0;
        for (int64_t block = 0; block < Blocks; ++block)
          for (int64_t c = 0; c < Width; ++c)
            total += partials[block][g * Width + c];
        float value = static_cast<float>(total / (Pixels * Width));
        if constexpr (Variance) value = std::sqrt(value + epsilon);
        std::fill_n(result + g * Width, Width, value);
      }
    };
    reduce.template operator()<false>(mean);
    reduce.template operator()<true>(deviation);

    dispatch(Pixels, [&](int64_t begin, int64_t end) {
      for (int64_t p = begin; p < end; ++p) {
        const float* pixel = source + p * Channels;
        float* dest = output + n * Volume + p * Channels;
        int64_t c = 0;
#ifdef __AVX512F__
        for (; c + 16 <= Channels; c += 16)
          _mm512_storeu_ps(dest + c, affine<Silu>(_mm512_loadu_ps(pixel + c), _mm512_loadu_ps(mean + c),
                                                _mm512_loadu_ps(deviation + c), _mm512_loadu_ps(scale + c),
                                                _mm512_loadu_ps(bias + c)));
#endif
        for (; c + 8 <= Channels; c += 8)
          _mm256_storeu_ps(dest + c, affine<Silu>(_mm256_loadu_ps(pixel + c), _mm256_loadu_ps(mean + c),
                                                _mm256_loadu_ps(deviation + c), _mm256_loadu_ps(scale + c),
                                                _mm256_loadu_ps(bias + c)));
        for (; c < Channels; ++c)
          dest[c] = affine<Silu>(pixel[c], mean[c], deviation[c], scale[c], bias[c]);
      }
    });
  }
}

}  // namespace sonic::normalization
