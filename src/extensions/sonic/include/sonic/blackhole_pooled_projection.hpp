#pragma once

#include "blackhole_math.hpp"
#include "blackhole_sram_port.hpp"
#include "blackhole_tile.hpp"

namespace sonic::blackhole {

// One spatial average per worker and one 8x16 output per classifier
// worker. Keep the average in a separate L1 strip across the grid
// barrier. The projection can overwrite the pixels while other workers
// are still fetching this strip. Its own barrier retires all readers.
template <unsigned Channels, unsigned Area, unsigned Tile>
struct alignas(64) PooledProjection {
  static constexpr unsigned owners = Channels * 8 / Tile;
  static_assert(Channels <= 2048 && Channels % 256 == 0 && Tile % 16 == 0 && 256 % Tile == 0);
  static_assert(owners <= grid::max_workers && Area <= 64);
  // A read can straddle a page. Both bursts must fit the 8-bit counter.
  static_assert(2 * Area < 256 && owners + Channels * 16 * 4 / DeviceIO::sram_stripe < 256);
  struct Panel {
    float lhs[8 * Channels], rhs[16 * Channels], output[8 * 16];
  };
  float pooled[Tile];
  union {
    float pixels[Area][Tile];
    Panel panel;
  };

  // Fetch the complete spatial strip in one burst. Sum each channel
  // in the original pixel order, including the initial positive zero.
  void mean(DeviceIO& io, unsigned a, unsigned index) {
    const SramSpace space(io);
    SramPort port(space, 0);
    port.select(0);
    const unsigned pos = index * Tile;
    const unsigned begin = (pos / Channels) * Channels * Area + pos % Channels;
    for (unsigned r = 0; r < Area; ++r)
      port.read(a + (begin + r * Channels) * 4, pixels[r], Tile * 4);
    const float factor = reciprocal(static_cast<float>(Area));
    port.wait(0);
    for (unsigned c = 0; c < Tile; ++c) {
      float sum = 0;
#pragma GCC unroll 64
      for (unsigned j = 0; j < Area; ++j) sum += pixels[j][c];
      pooled[c] = sum * factor;
    }
  }

  template <unsigned Width>
  void project(DeviceIO& io, unsigned b, unsigned out, unsigned index) {
    static_assert((Width + 15) / 16 <= owners);
    const SramSpace space(io);
    SramPort port(space, 0);
    port.select(0);
    constexpr unsigned rhs_bytes = Channels * 16 * 4;
    port.read(b + index * rhs_bytes, panel.rhs, rhs_bytes);
    // Rotate the starting owner to distribute demand. Continue the
    // same read burst, with one direct L1 destination per peer.
    auto* cmd = port.cmd;
    cmd[0] = reinterpret_cast<__UINTPTR_TYPE__>(pooled);
    cmd[8] = Tile * 4;
    unsigned peer = index;
    for (unsigned i = 1; i < owners; ++i) {
      if (++peer == owners) peer = 0;
      cmd[2] = grid::tile(peer);
      cmd[3] = reinterpret_cast<__UINTPTR_TYPE__>(panel.lhs + peer * Tile);
      cmd[16] = 1;
      while (cmd[16]) {}
    }
    DeviceIO::move(panel.lhs + index * Tile, pooled, Tile * 4);
    port.wait(0);
    // Match ProductBlock's 256-word PACR accumulation boundaries.
    for (unsigned start = 0; start < Channels; start += 256)
      bh_tile_panel(panel.lhs + start, panel.rhs + start * 16, panel.output, 16, Channels, start != 0, 16, 256);
    io.mma(Channels / 16);
    const unsigned col = index * 16, cols = Width - col < 16 ? Width - col : 16;
    for (unsigned row = 0; row < 8; ++row)
      io.write(out + (row * Width + col) * 4, panel.output + row * 16, cols * 4);
  }
};
}  // namespace sonic::blackhole
