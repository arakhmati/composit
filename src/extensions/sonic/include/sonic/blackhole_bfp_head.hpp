#pragma once

#include "blackhole_bfp_act.hpp"
#include "blackhole_bfp_fc.hpp"
#include "blackhole_io.hpp"

namespace sonic::blackhole {

// Reduce 48 pixels per image in three independent 16-pixel groups.
// One shared diagonal tile handles the last pixel from each image.
struct alignas(16) BfpAverage {
  static constexpr unsigned area = 7 * 7, tiles = 8 * 3 + 1;
  unsigned short matrix[tiles][8][16]{};

  consteval BfpAverage() {
    constexpr auto reciprocal = __builtin_bit_cast(unsigned, 1.0f / area) >> 16;
    for (unsigned row = 0; row < 8; ++row) {
      for (unsigned tile = 0; tile < 3; ++tile)
        for (auto& value : matrix[row * 3 + tile][row]) value = reciprocal;
      matrix[tiles - 1][row][row] = reciprocal;
    }
  }
};

extern "C" void bh_avg_bfp8(const float* input, const BfpAverage* scale, float* dst);

// ResNet 7x7 head, batch divisible by eight, up to 2048 channels in
// complete 16-channel panels. All workers participate in the barrier.
// The shared mean is [batch/8, channels/16, 144B], contiguous for FC.
template <class Port>
void bfp_head(Port& port, DeviceIO& io, grid::Grid& grid, float* scratch, unsigned input, unsigned mean,
              unsigned weights, unsigned bias, unsigned output, unsigned pixels, unsigned batch,
              unsigned channels, unsigned classes, unsigned workers) {
  static constexpr BfpAverage scale;
  constexpr unsigned bytes = 144, words = bytes / sizeof(float);
  const unsigned groups = batch / 8, depth = channels / 16;
  const unsigned panels = (classes + 15) / 16;
  auto* pooled = scratch + pixels * words;
  for (unsigned task = grid.index; grid.index < workers && task < groups * depth; task += workers) {
    const unsigned first = ((task % depth) * groups + task / depth) * pixels;
    port.gather(input, scratch, first, pixels);
    bh_avg_bfp8(scratch, &scale, pooled);
    io.mma<1>(scale.tiles);  // LoFi pooling in an otherwise HiFi2 graph
    port.select(0);
    io.write(mean + task * bytes, pooled, bytes);
  }
  grid.barrier();
  if (grid.index >= workers) return;

  // Reuse the spatial scratch for a BF16 weight panel, BFP8_B means,
  // one bias vector and a tile of logits. Only the live columns reach DRAM.
  auto* lhs = scratch + channels * 8;
  auto* offset = lhs + depth * words;
  auto* tile = offset + 8;
  // A single NoC burst can pull all three resident operands into
  // separate buffers before the first K tile runs. The packed input
  // path also supports DRAM, which has different transfer alignment.
  constexpr unsigned sram = DeviceIO::sram_base;
  const bool resident = mean >= sram && weights >= sram && bias >= sram;
  port.select(0);
  unsigned loaded = groups;
  for (unsigned task = grid.index; task < groups * panels; task += workers) {
    const unsigned group = task / panels, col = (task % panels) * 16;
    const unsigned width = classes - col < 16 ? classes - col : 16;
    auto load = [&](auto& source) {
      if (loaded != group) {
        source.read(mean + group * depth * bytes, lhs, depth * bytes);
        loaded = group;
      }
      source.read(weights + col * channels * 2, scratch, channels * 16 * 2);
      source.read(bias + col * 2, offset, width * 2);
    };
    if (resident) {
      load(port);
      Port::wait(0);
    } else load(io);
    for (unsigned i = width / 2; i < 8; ++i) offset[i] = 0;
    bh_bfp_fc(lhs, scratch, offset, tile, depth);
    io.mma(depth);
    bh_bfp8_to_bf16(tile, tile, 1);
    for (unsigned row = 0; row < 8; ++row)
      io.write(output + ((group * 8 + row) * classes + col) * 2, tile + row * 8, width * 2);
  }
}

}  // namespace sonic::blackhole
