#pragma once

#include "simd.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <new>

namespace sonic::winograd {

// F(2x2, 3x3) computes four adjacent convolution outputs from a 4x4 patch.
// The separable transforms below are applied first vertically, then horizontally.
template <int In, int Out, typename T>
inline void transform(const T (&src)[In][In], T (&dst)[Out][Out], auto op) {
  T tmp[In][Out];
  for (int i = 0; i < In; ++i) {
    T column[In];
    for (int j = 0; j < In; ++j) column[j] = src[j][i];
    op(column, tmp[i]);
  }
  for (int i = 0; i < Out; ++i) {
    T row[In];
    for (int j = 0; j < In; ++j) row[j] = tmp[j][i];
    op(row, dst[i]);
  }
}

// Transform and pack the frozen OHWI filters just once at model construction.
// Each plane contains contiguous C x 32 panels for the register kernel.
template <int C, int OC>
void prepare(const float* filters, float* packed) {
  for (int o = 0; o < OC; ++o) {
    for (int c = 0; c < C; ++c) {
      float f[3][3], g[4][4];
      for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) f[y][x] = filters[((o * 3 + y) * 3 + x) * C + c];
      transform(f, g, [](const auto& a, auto& b) {
        b[0] = a[0];
        b[1] = (a[0] + a[1] + a[2]) * 0.5f;
        b[2] = (a[0] - a[1] + a[2]) * 0.5f;
        b[3] = a[2];
      });
      for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
          packed[((y * 4 + x) * OC + o / 32 * 32) * C + c * 32 + o % 32] = g[y][x];
    }
  }
}

template <int N, int H, int W, int C, int OC, bool Bias>
struct convolution {
  static_assert(H % 2 == 0 && W % 2 == 0 && C % 32 == 0 && OC % 32 == 0);
  static constexpr int Lanes = simd::max_lanes;
  using Compute = simd::fp32<Lanes>;
  using Value = typename Compute::value;
  static constexpr int Rows = Lanes == 16 ? 12 : 4;
  static constexpr int Block = 96;
  static constexpr int Tiles = N * H * W / 4;
  static constexpr int count = (Tiles + Block - 1) / Block;
  struct alignas(64) workspace {
    float input[16][Block][C];
    float product[16][Block][OC];
  };

  static void read(const float* source, workspace& work, int tile, int index) {
    const int x = 2 * (tile % (W / 2)) - 1;
    const int y = 2 * (tile / (W / 2) % (H / 2)) - 1;
    const int batch = tile / (H * W / 4);
    for (int c = 0; c < C; c += Lanes) {
      Value patch[4][4], data[4][4];
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
          const int row = y + i, col = x + j;
          patch[i][j] = row < 0 || row >= H || col < 0 || col >= W
                            ? Value{} : Compute::load(source + ((batch * H + row) * W + col) * C + c);
        }
      }
      transform(patch, data, [](const auto& a, auto& b) {
        b[0] = a[0] - a[2];
        b[1] = a[1] + a[2];
        b[2] = a[2] - a[1];
        b[3] = a[1] - a[3];
      });
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) Compute::store(&work.input[4 * i + j][index][c], data[i][j]);
    }
  }

  static void multiply(const float* packed, workspace& work, int plane, int rows) {
    for (int o = 0; o < OC; o += 2 * Lanes) {
      const auto* panel = packed + (plane * OC + o / 32 * 32) * C + o % 32;
      for (int row = 0; row < rows; row += Rows) {
        Value sums[Rows][2] = {};
        for (int c = 0; c < C; ++c) {
          const auto w0 = Compute::load(panel + c * 32);
          const auto w1 = Compute::load(panel + c * 32 + Lanes);
          simd::unroll<Rows>([&](auto r) __attribute__((always_inline)) {
            const auto x = work.input[plane][row + r][c];
            sums[r][0] = Compute::fmadd(x, w0, sums[r][0]);
            sums[r][1] = Compute::fmadd(x, w1, sums[r][1]);
          });
        }
        simd::unroll<Rows>([&](auto r) __attribute__((always_inline)) {
          Compute::store(&work.product[plane][row + r][o], sums[r][0]);
          Compute::store(&work.product[plane][row + r][o + Lanes], sums[r][1]);
        });
      }
    }
  }

  static void write(const workspace& work, const float* bias, float* dest, int tile, int index) {
    const int pixel = 2 * ((tile / (W / 2)) * W + tile % (W / 2));
    for (int o = 0; o < OC; o += Lanes) {
      Value product[4][4], result[2][2];
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) product[i][j] = Compute::load(&work.product[4 * i + j][index][o]);
      transform(product, result, [](const auto& a, auto& b) {
        b[0] = a[0] + a[1] + a[2];
        b[1] = a[1] - a[2] - a[3];
      });
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          if constexpr (Bias) result[i][j] += Compute::load(bias + o);
          Compute::store(dest + (pixel + i * W + j) * OC + o, result[i][j]);
        }
      }
    }
  }

  static void run(const float* input, const float* filters, const float* bias, float* dest,
                  workspace& work, int begin, int end) {
    for (int block = begin; block < end; ++block) {
      const int start = block * Block;
      const int rows = std::min(Block, Tiles - start);
      for (int i = 0; i < rows; ++i) read(input, work, start + i, i);
      // Pad only the last register tile. Unused lanes never reach the output.
      for (int p = 0; p < 16; ++p) {
        for (int i = rows; i % Rows; ++i) std::fill_n(work.input[p][i], C, 0.0f);
        multiply(filters, work, p, rows);
      }
      for (int i = 0; i < rows; ++i) write(work, bias, dest, start + i, i);
    }
  }
};

}  // namespace sonic::winograd
