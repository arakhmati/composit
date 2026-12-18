#pragma once

#include "blackhole_pipeline.hpp"

namespace sonic::blackhole::pipeline {
struct Band {
  unsigned begin, end;
};

// A chip may own just the tail of one matrix and most of the next. Give
// each head workers in proportion to its local number of 8-row strips.
template <unsigned Rows, unsigned Workers, class Run>
void for_heads(unsigned first, unsigned last, unsigned index, const Run& run) {
  const unsigned strips = (last - first + 7) / 8;
  const unsigned from = first + 8 * (index * strips / Workers);
  for (unsigned head = from / Rows; head * Rows < last; ++head) {
    const unsigned base = head * Rows;
    const unsigned start = first > base ? first : base;
    const unsigned stop = last < base + Rows ? last : base + Rows;
    const unsigned lo = ((start - first) / 8) * Workers / strips;
    const unsigned hi = ((stop - first + 7) / 8) * Workers / strips;
    if (index < lo) break;
    // When there are more heads than workers, one worker covers several.
    if (index == lo || index < hi)
      run(head, start - base, stop - start, index - lo, hi == lo ? 1u : hi - lo);
  }
}

// The two arms of the folded mesh meet at the owner. Each edge carries a
// prefix or suffix of the operand, starting at the outermost byte range.
// This keeps each packet aligned across hops. Interior ranks forward
// through the controller's local packet without staging whole tensors.
template <bool Gather, bool Right, bool Retain = false, class IO, unsigned N>
[[gnu::noinline]] void stream(IO& io, const Edge (&route)[N], unsigned rank, unsigned owner,
                             unsigned address, unsigned size, const Band* bands,
                             unsigned& right, unsigned& left) {
  const unsigned limit = (size + 15) & ~15u;
  auto extent = [&](unsigned r) {
    if (!bands) return limit;  // Broadcast a common right operand.
    if constexpr (Right) return limit - (bands[r].begin & ~15u);
    return (bands[r].end + 15) & ~15u;
  };
  const unsigned inner = rank == owner ? 0 : extent(rank);
  const unsigned outer = Right ? (rank < N ? extent(rank + 1) : 0) : (rank ? extent(rank - 1) : 0);
  const unsigned receive = Gather ? outer : inner;
  const unsigned send = Gather ? inner : outer;
  constexpr bool from_right = Gather == Right;
  Packet packet;
  for (unsigned pos = 0; pos < receive || pos < send; pos += chunk_bytes) {
    auto count = [pos](unsigned end) {
      if (end <= pos) return 0u;
      return end - pos < chunk_bytes ? end - pos : chunk_bytes;
    };
    auto offset = [&](unsigned n) { return Right ? limit - pos - n : pos; };
    const unsigned take = count(receive), put = count(send);
    if (take) {
      const unsigned port = from_right ? route[rank].parent_port : route[rank - 1].child_port;
      packet_exchange<false, from_right>(packet, port, take, from_right ? right : left, pos, pos + take == receive);
      // Halo rows can belong to both this rank and its neighbour. At a
      // partial packet boundary, merge the two pieces in the tensor slot.
      const unsigned start = offset(take);
      if (Retain || take != put || (!Gather && (!bands ||
          (start < bands[rank].end && start + take > bands[rank].begin))))
        io.write(address + start, packet.data, take);
    }
    if (put) {
      if (take != put) io.read(address + offset(put), packet.data, put);
      const unsigned port = from_right ? route[rank - 1].child_port : route[rank].parent_port;
      packet_exchange<true, !from_right>(packet, port, put, from_right ? left : right, pos, pos + put == send);
    }
  }
}

// Each rank already owns its band. Retain incoming prefixes in the
// rightward sweep and incoming suffixes in the leftward sweep. Every
// band crosses each physical edge once and never returns to its source.
template <class IO, unsigned N>
void all_gather(IO& io, const Edge (&route)[N], unsigned rank, unsigned address, unsigned bytes,
                const Band* bands, unsigned& right, unsigned& left) {
  stream<true, false, true>(io, route, rank, N, address, bytes, bands, right, left);
  stream<true, true, true>(io, route, rank, 0, address, bytes, bands, right, left);
}

template <bool Gather, class IO, unsigned N>
void exchange_bands(IO& io, const Edge (&route)[N], unsigned rank, unsigned owner,
                    unsigned address, unsigned bytes, const Band* bands, unsigned& right, unsigned& left) {
  if (rank <= owner) stream<Gather, false>(io, route, rank, owner, address, bytes, bands, right, left);
  if (rank >= owner) stream<Gather, true>(io, route, rank, owner, address, bytes, bands, right, left);
}
}  // namespace sonic::blackhole::pipeline
