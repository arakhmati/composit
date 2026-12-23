#pragma once

#include "blackhole_grid.hpp"
#include "blackhole_stream_layout.hpp"

namespace sonic::blackhole {

// NoC1 receives filter traffic while the activation readers use NoC0.
// A residual uses neither network. Alternate readers over both for the
// direct residual prefetch to balance the pinned weight owners.
inline volatile unsigned* filter_port(unsigned port = 1) {
#ifdef SONIC_BFP8_FOLDED
  return reinterpret_cast<volatile unsigned*>(0xffb20000u + (port << 16));
#else
  (void)port;
  return reinterpret_cast<volatile unsigned*>(0xffb20000);
#endif
}
inline void finish_filter(unsigned id = 0, unsigned port = 1) {
  auto* const noc = filter_port(port);
  while (noc[0x240 / 4 + id] & 255) {}
  asm volatile("" ::: "memory");
}

// A page belongs to exactly one worker. Rotate the first page to avoid
// directing every worker at the same SRAM endpoint on the first command.
// Async with a group seeds only disjoint ranges. PeersOnly runs the
// second pass after the caller has drained the seeds and synchronized
// the grid. The caller owns the completion tag on both async paths.
template <unsigned Group = 1, bool Async = false, bool PeersOnly = false, class IO>
[[gnu::noinline]] const float* replicate_filter(IO& io, grid::Grid& grid, unsigned source,
                                               float* replica, unsigned bytes, unsigned teams = 1, unsigned port = 1) {
  const ChannelTeam team(grid.index, grid.count, teams);
  const unsigned base = source + team.id * bytes - IO::sram_base;
  auto* const noc = filter_port(port);
#ifdef SONIC_BFP8_FOLDED
  noc[1] = 0;
  noc[4] = 0;
#endif
  asm volatile("" ::: "memory");
  noc[5] = noc[0x148 / 4] & 0xfff;
  noc[7] = 0x2090;
  constexpr unsigned page = IO::sram_stripe;
  const unsigned first = base / page;
  const unsigned pages = (base + bytes - 1) / page + 1 - first;
  // Divide the readers into groups. Each member fetches a disjoint
  // range from the shared source. Once visible these ranges can serve
  // the other group members from independent endpoints.
  const unsigned rank = grid.index % Group;
  const unsigned begin = rank * pages / Group;
  const unsigned end = (rank + 1) * pages / Group;
  unsigned i = Group > 1 ? begin : (grid.index - team.first) % pages;
  static_assert(!PeersOnly || (Async && Group > 1));
  if constexpr (!PeersOnly) {
    for (unsigned n = 0; n < end - begin; ++n) {
      const unsigned p = first + i;
      const unsigned group = io.page_group(p), owner = p - group * grid.count;
      const unsigned offset = i ? p * page - base : 0;
      const unsigned inside = i ? 0 : base % page;
      noc[0] = reinterpret_cast<__UINTPTR_TYPE__>(io.arena) + group * page + inside;
      noc[2] = grid::tile(owner);
      noc[3] = reinterpret_cast<__UINTPTR_TYPE__>(replica) + offset;
      noc[8] = bytes - offset < page - inside ? bytes - offset : page - inside;
      noc[16] = 1;
      while (noc[16]) {}
      if (++i == pages) i = 0;
    }
  }
  if constexpr (!Async) finish_filter(0, port);
  if constexpr (Group > 1 && (!Async || PeersOnly)) {
    if constexpr (!PeersOnly) grid.barrier();
    const unsigned dest = reinterpret_cast<__UINTPTR_TYPE__>(replica);
    noc[5] = noc[0x148 / 4] & 0xfff;
    noc[7] = 0x2090;
    unsigned peer = rank;
    for (unsigned n = 1; n < Group; ++n) {
      if (++peer == Group) peer = 0;
      const unsigned first_page = peer * pages / Group;
      const unsigned last_page = (peer + 1) * pages / Group;
      if (first_page == last_page) continue;
      const unsigned lo = first_page ? first_page * page - base % page : 0;
      const unsigned hi = last_page == pages ? bytes : last_page * page - base % page;
      noc[2] = grid::tile(grid.index - rank + peer);
      for (unsigned offset = lo; offset < hi; offset += noc::max_transfer) {
        noc[0] = dest + offset;
        noc[3] = dest + offset;
        noc[8] = hi - offset < noc::max_transfer ? hi - offset : noc::max_transfer;
        noc[16] = 1;
        while (noc[16]) {}
      }
    }
    if constexpr (!Async) finish_filter(0, port);
  }
  // The consumer barrier also protects every range that peers might
  // still be reading. No worker writes its replica until then.
  return replica;
}
}  // namespace sonic::blackhole
