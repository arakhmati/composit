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

// Host initializes index, count and zeroed mailboxes at the same L1 address
// on every tile before launch. A four-way tree takes at most four levels.
struct alignas(64) Grid {
  unsigned index, count;
  unsigned generation;
  volatile unsigned released, arrived[4];

  static void wait(const volatile unsigned& slot, unsigned epoch) {
    // Blackhole PAUSE invalidates the BRISC data cache and yields while
    // other workers run. Only local SRAM is polled.
    while (slot != epoch) asm volatile(".word 0x0100000f" ::: "memory");
  }

  static void signal(unsigned peer, volatile unsigned& slot) {
    const auto address = reinterpret_cast<__UINTPTR_TYPE__>(&slot);
    noc::transfer<true>(coord(peer), address, address, sizeof(unsigned));
  }

  // All workers enter once per boundary, even those without assigned work.
  // NoC writes are nonposted and complete before transfer() returns. Fences
  // order local memory and discard cached data from before the rendezvous.
  [[gnu::noinline]] void barrier() {
    if (count == 1) return;
    asm volatile("fence iorw, iorw" ::: "memory");
    const unsigned epoch = ++generation;
    const unsigned first = 4 * index + 1;
    for (unsigned i = 0; i < 4 && first + i < count; ++i) wait(arrived[i], epoch);
    if (index) {
      // All children have arrived. Reuse a local arrival word as the
      // outbound source. No child can overwrite it until released below.
      auto& slot = arrived[(index - 1) % 4];
      slot = epoch;
      signal((index - 1) / 4, slot);
      wait(released, epoch);
    } else {
      released = epoch;
    }
    for (unsigned i = 0; i < 4 && first + i < count; ++i) signal(first + i, released);
    asm volatile("fence iorw, iorw" ::: "memory");
  }
};
static_assert(sizeof(Grid) == 64);
}  // namespace sonic::blackhole::grid
