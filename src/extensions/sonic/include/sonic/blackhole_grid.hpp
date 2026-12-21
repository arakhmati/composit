#pragma once

#include "blackhole_noc.hpp"

namespace sonic::blackhole::grid {

// Active translated columns are 1..7,10..14 (10..15 on Galaxy). Number
// workers down columns, starting with the controller at logical (2,2).
constexpr unsigned coord(unsigned index) {
  const unsigned column = index / 10;
  const unsigned x = column < 2 ? 2 - column : column < 7 ? column + 1 : column + 3;
  return x | ((2 + index % 10) << 6);
}

// The graph may launch any prefix of the translated coordinates.
inline constexpr unsigned max_workers = 130;

constexpr unsigned tile(unsigned peer) {
  struct Tiles {
    unsigned short coords[max_workers];
    consteval Tiles() {
      for (unsigned i = 0; i < max_workers; ++i) coords[i] = coord(i);
    }
  };
  static constexpr Tiles peers;
  return peers.coords[peer];
}

// Only full columns form a rectangle. Columns zero and one are
// reversed, so use the tree until the final worker is rightmost.
// The router skips non-Tensix and harvested columns.
constexpr bool multicast_release(unsigned count) { return count >= 30 && count % 10 == 0; }

// Host initializes index, count and zeroed mailboxes at the same L1 address
// on every tile before launch. Twelve children keep the entire tree within two levels.
struct alignas(64) Grid {
  unsigned index, count;
  unsigned generation;
  static constexpr unsigned fanout = 12;
  volatile unsigned released, arrived[fanout];

  // All releases use the same source. Queue their nonposted writes
  // on NoC0, waiting once for all acknowledgments before reusing it.
  static void release(unsigned first, unsigned end, volatile unsigned& word) {
    const auto addr = reinterpret_cast<__UINTPTR_TYPE__>(&word);
    auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    asm volatile("" ::: "memory");
    noc[0] = addr;
    noc[2] = noc[0x148 / 4] & 0xfff;
    noc[3] = addr;
    noc[7] = 0x12;
    noc[8] = sizeof(unsigned);
#pragma GCC unroll 12
    for (unsigned i = 0; i < fanout; ++i) {
      if (first + i == end) break;
      noc[5] = tile(first + i);
      noc[16] = 1;
      while (noc[16]) {}
    }
    while (noc[0x240 / 4] & 255) {}
  }

  static void wait(const volatile unsigned& slot, unsigned epoch) {
    // Blackhole PAUSE invalidates the BRISC data cache and yields while
    // other workers run. Only local SRAM is polled.
    while (slot != epoch) asm volatile(".word 0x0100000f" ::: "memory");
  }

  // A fence alone drains the BRISC store queue but cannot ensure that
  // L1 has committed the epoch before the NIU reads it. Read back the
  // same word, then wait for the load to retire before programming NoC.
  static void commit(const volatile unsigned& slot) {
    asm volatile("fence iorw, iorw" : : "r"(slot) : "memory");
  }

  static void signal(unsigned peer, volatile unsigned& slot) {
    commit(slot);
    const auto address = reinterpret_cast<__UINTPTR_TYPE__>(&slot);
    noc::transfer<true>(tile(peer), address, address, sizeof(unsigned));
  }

  // ceil(2^11 / 12) = 171, exact quotient throughout the grid.
  static constexpr unsigned parent_of(unsigned child) { return (child * 171) >> 11; }

  // All workers enter once per boundary, even those without assigned work.
  // Fences order local memory and discard cached data from before the
  // rendezvous. Both arrival and release wait for their writes to drain.
  [[gnu::noinline]] void barrier() {
    if (count == 1) return;
    asm volatile("fence iorw, iorw" ::: "memory");
    const unsigned epoch = ++generation;
    const unsigned first = fanout * index + 1;
#pragma GCC unroll 12
    for (unsigned i = 0; i < fanout && first + i < count; ++i) wait(arrived[i], epoch);
    if (index) {
      // All children have arrived. Reuse a local arrival word as the
      // outbound source. No child can overwrite it until released below.
      const unsigned child = index - 1, parent = parent_of(child);
      auto& slot = arrived[child - fanout * parent];
      slot = epoch;
      signal(parent, slot);
      wait(released, epoch);
    } else {
      released = epoch;
      commit(released);
    }
    if (multicast_release(count)) {
      // The tree has drained every arrival. Worker zero already has
      // the epoch and is excluded from its own multicast.
      if (!index) {
        const auto targets = (coord(10) << 12) | tile(count - 1);
        noc::broadcast(noc::Broadcast::grid, coord(0), targets, count - 1,
                       reinterpret_cast<__UINTPTR_TYPE__>(&released), sizeof(unsigned));
      }
    } else if (first < count) {
      release(first, count, released);
    }
    asm volatile("fence iorw, iorw" ::: "memory");
  }
};
static_assert(sizeof(Grid) == 64);
static_assert([] {
  for (unsigned i = 0; i < max_workers; ++i)
    if (Grid::parent_of(i) != i / Grid::fanout) return false;
  return true;
}());
}  // namespace sonic::blackhole::grid
