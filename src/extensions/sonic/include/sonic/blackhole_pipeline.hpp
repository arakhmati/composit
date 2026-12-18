#pragma once

#include "blackhole_ethernet.hpp"

namespace sonic::blackhole::pipeline {
struct Edge {
  unsigned parent, parent_port, child, child_port;
};

// Adjacent stages use one bidirectional physical link. The stock Galaxy
// folds its rows at the fourth column. Walk alternate rows in reverse.
inline constexpr Edge quietbox[3] = {{0, 8, 1, 3}, {1, 4, 2, 4}, {2, 8, 3, 3}};
inline constexpr Edge galaxy[31] = {
    {0, 4, 1, 2},   {1, 4, 2, 2},   {2, 4, 3, 2},   {3, 4, 27, 4},
    {27, 2, 26, 4}, {26, 2, 25, 4}, {25, 2, 24, 4}, {24, 6, 28, 0},
    {28, 4, 29, 2}, {29, 4, 30, 2}, {30, 4, 31, 2}, {31, 4, 7, 4},
    {7, 2, 6, 4},   {6, 2, 5, 4},   {5, 2, 4, 4},   {4, 6, 12, 6},
    {12, 4, 13, 2}, {13, 4, 14, 2}, {14, 4, 15, 2}, {15, 4, 23, 4},
    {23, 2, 22, 4}, {22, 2, 21, 4}, {21, 2, 20, 4}, {20, 0, 16, 6},
    {16, 4, 17, 2}, {17, 4, 18, 2}, {18, 4, 19, 2}, {19, 4, 11, 4},
    {11, 2, 10, 4}, {10, 2, 9, 4},  {9, 2, 8, 4},
};

template <unsigned N>
consteval bool valid(const Edge (&edges)[N]) {
  unsigned chip = 0, incoming = 12, seen = 1;
  for (auto edge : edges) {
    if (edge.parent != chip || edge.child > N || (seen & (1u << edge.child))) return false;
    if (edge.parent_port == incoming || edge.parent_port >= 12 || edge.child_port >= 12) return false;
    chip = edge.child;
    incoming = edge.child_port;
    seen |= 1u << chip;
  }
  return true;
}
static_assert(valid(quietbox) && valid(galaxy));

// Reserve one independent source/destination slot per outstanding packet
// in Ethernet SRAM. Only the current packet occupies the BRISC stack.
constexpr unsigned chunk_bytes = 8192, window = 32;
constexpr unsigned slot_bytes = ethernet::packet_bytes(chunk_bytes);
static_assert(ethernet::ack_mailbox + 16 + window * slot_bytes <= ethernet::mailbox_end);
struct alignas(64) Packet {
  float data[chunk_bytes / sizeof(float)];
  unsigned trailer[4];
};

// Forward selects the physical port facing the next stage. Both directions
// on a port share a ticket sequence. ACKs have their own local buffer so the
// payload remains available to forward immediately to another neighbour.
template <bool Send, bool Forward>
[[gnu::noinline]] void packet_exchange(Packet& packet, unsigned port, unsigned count, unsigned& ticket,
                                       unsigned position, bool last) {
  struct alignas(16) Ack { unsigned trailer[4]; } ack;
  const unsigned slot = position / chunk_bytes % window;
  const unsigned end = ethernet::mailbox_end - slot * slot_bytes;
  ethernet::exchange<Send, ethernet::Mailbox::attention_input>(port, packet, count, ticket, end);
  // Reads retire in order. Acknowledge the last ticket of a full window
  // or the final partial window before either endpoint can reuse a slot.
  const bool flush = last || slot + 1 == window;
  if (flush) ethernet::exchange<!Send, ethernet::Mailbox::attention_sum>(port, ack, 0, ticket);
  ++ticket;
#ifdef SONIC_PROFILE
  // RX and TX counts differ for grouped ACKs. A port can carry both
  // data and acknowledgments during a single scatter/gather graph.
  struct Link {
    unsigned rx, tx, payload, wire;
  };
  auto& link = reinterpret_cast<volatile Link*>(0xd8)[Forward ? 0 : 1];
  if (!Send || flush) link.rx = ((link.rx & ~255u) + 256) | (port + 1);
  if (Send || flush) {
    link.tx = ((link.tx & ~255u) + 256) | (port + 1);
    const unsigned payload = Send ? count : 0;
    link.payload = link.payload + payload / 16;
    link.wire = link.wire + ethernet::packet_bytes(payload) / 16;
    if constexpr (!Send) {
      auto& acks = reinterpret_cast<volatile unsigned*>(0xf8)[Forward ? 0 : 1];
      acks = acks + 1;
    }
  }
#endif
}

template <bool Send, bool Forward = Send, class IO>
[[gnu::noinline]] void transfer(IO& io, unsigned port, unsigned addr, unsigned bytes, unsigned& ticket) {
  Packet packet;
  for (unsigned pos = 0; pos < bytes; pos += chunk_bytes) {
    const unsigned count = bytes - pos < chunk_bytes ? bytes - pos : chunk_bytes;
    if constexpr (Send) io.read(addr + pos, packet.data, count);
    packet_exchange<Send, Forward>(packet, port, count, ticket, pos, pos + count == bytes);
    if constexpr (!Send) io.write(addr + pos, packet.data, count);
  }
}
}  // namespace sonic::blackhole::pipeline
