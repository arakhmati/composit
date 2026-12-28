#pragma once

#include "blackhole_pipeline.hpp"

namespace sonic::blackhole::pipeline {

// Each rank holds a full-row band in its original global address range.
// Pair even edges first, then odd edges, so every controller has at most
// one peer per round. Both directions share the ticket for that port.
template <class IO, unsigned N>
[[gnu::noinline]] void halo(IO& io, const Edge (&routes)[N], unsigned rank, unsigned address,
                           unsigned bytes, unsigned overlap, unsigned& right, unsigned& left) {
  const unsigned begin = address + rank * bytes;
  for (unsigned phase = 0; phase < 2; ++phase) {
    if ((rank & 1) == phase) {
      if (rank == N) continue;
      const unsigned port = routes[rank].parent_port, end = begin + bytes;
      transfer<true>(io, port, end - overlap, overlap, right);
      transfer<false, true>(io, port, end, overlap, right);
    } else if (rank) {
      const unsigned port = routes[rank - 1].child_port;
      transfer<false>(io, port, begin - overlap, overlap, left);
      transfer<true, false>(io, port, begin, overlap, left);
    }
  }
}
}  // namespace sonic::blackhole::pipeline
