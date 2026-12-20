#pragma once

#include "blackhole_grid.hpp"

namespace sonic::blackhole {

// Each complete column has one sender, so no two multicast paths share
// links and a harvested column is never inside the destination rectangle.
// The source already has its own copy. Reserve a separate transaction ID
// because a multicast produces nine acknowledgments for one request.
template <class IO>
[[gnu::noinline]] const float* replicate_filter(IO& io, grid::Grid& grid, unsigned source,
                                               float* replica, unsigned bytes) {
  if (grid.index % 10 == 0) {
    io.read(source, replica, bytes);
    auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    const unsigned tile = grid::coord(grid.index);
    const unsigned targets = ((tile + (1 << 6)) << 12) | (tile + (9 << 6));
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
      expected += 9;
      while (noc[0x204 / 4] != expected) {}
    }
    noc[6] = 0;
  }
  grid.barrier();
  return replica;
}
}  // namespace sonic::blackhole
