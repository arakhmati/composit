#pragma once

#include "blackhole_grid.hpp"
#include "blackhole_stream_layout.hpp"

namespace sonic::blackhole {

// A sender covers the intersection of its team with one physical
// column. The rectangle never crosses a harvested column or reaches
// another team. Each destination acknowledges the multicast separately.
template <class IO>
[[gnu::noinline]] const float* replicate_filter(IO& io, grid::Grid& grid, unsigned source,
                                               float* replica, unsigned bytes, unsigned teams = 1) {
  const ChannelTeam team(grid.index, grid.count, teams);
  const unsigned top = grid.index / 10 * 10;
  const unsigned last = team.end < top + 10 ? team.end : top + 10;
  const bool sender = grid.index == top || grid.index == team.first;
  const unsigned peers = last - grid.index - 1;
  if (sender) io.read(source + team.id * bytes, replica, bytes);
  if (sender && peers) {
    auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    const unsigned tile = grid::coord(grid.index);
    const unsigned targets = ((tile + (1 << 6)) << 12) | (tile + (peers << 6));
    const auto base = reinterpret_cast<__UINTPTR_TYPE__>(replica);
    asm volatile("fence iorw, iorw" ::: "memory");
    noc[2] = tile;
    noc[5] = targets;
    noc[6] = 15 << 10;
    noc[7] = 0x132;  // nonposted write, multicast, reserve path
    unsigned expected = noc[0x204 / 4];
    for (unsigned offset = 0; offset < bytes; offset += noc::max_transfer) {
      const auto left = bytes - offset;
      noc[0] = base + offset;
      noc[3] = base + offset;
      noc[8] = left < noc::max_transfer ? left : noc::max_transfer;
      noc[16] = 1;
      while (noc[16]) {}
      expected += peers;
      while (noc[0x204 / 4] != expected) {}
    }
    noc[6] = 0;
  }
  grid.barrier();
  return replica;
}
}  // namespace sonic::blackhole
