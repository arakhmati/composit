#pragma once

namespace sonic::blackhole::noc {
constexpr unsigned max_transfer = 16 * 1024;

// bh_init has already selected transaction ID 0 and cleared the high words.
// Wait for acceptance and completion before reusing either buffer.
template <bool write>
inline void transfer(unsigned target, unsigned local, unsigned remote, unsigned bytes) {
  auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
  const unsigned tile = noc[0x148 / 4] & 0xfff;
  asm volatile("" ::: "memory");
  noc[0] = write ? local : remote;
  noc[2] = write ? tile : target;
  noc[3] = write ? remote : local;
  noc[5] = write ? target : tile;
  noc[7] = write ? 0x12 : 0x2090;
  noc[8] = bytes;
  noc[16] = 1;
  while (noc[16]) {}
  while (noc[0x240 / 4] & 255) {}
  asm volatile("" ::: "memory");
}

// Blackhole can hang on overlapping path reservations. Use
// distinct static broadcast VCs (class 10, buddy bit 13). The grid has
// one sender. Column senders have disjoint routes. Each sender drains
// its transaction before reusing the VC, so no link/VC has competing trees.
enum class Broadcast : unsigned { grid = 0, column = 1 };

// Nonposted multicast to a common L1 offset. ID 15 is reserved for
// multicast. Use WR_ACK_RECEIVED because each request can generate
// several acknowledgments. The caller owns all writers on this NoC.
template <bool Linked>
inline unsigned broadcast_packets(volatile unsigned* noc, Broadcast vc, unsigned tile, unsigned targets,
                                  unsigned peers, unsigned base, unsigned bytes) {
  asm volatile("fence iorw, iorw" ::: "memory");
  noc[2] = tile;
  noc[5] = targets;
  noc[6] = 15 << 10;
  const unsigned command = 0x80b2 | (static_cast<unsigned>(vc) << 13);
  if constexpr (!Linked) noc[7] = command;
  noc[11] = 0;  // No per-request exclusions beyond the firmware's router masks.
  unsigned expected = noc[0x204 / 4];
  for (unsigned offset = 0; offset < bytes; offset += max_transfer) {
    const auto left = bytes - offset;
    // One linked transaction uses one static VC and an invariant
    // rectangle. Issue the unlinked tail before doing anything else.
    if constexpr (Linked) noc[7] = command | (left > max_transfer ? 1u << 6 : 0);
    noc[0] = base + offset;
    noc[3] = base + offset;
    noc[8] = left < max_transfer ? left : max_transfer;
    noc[16] = 1;
    while (noc[16]) {}
    expected += peers;
    if constexpr (!Linked) {
      while (noc[0x204 / 4] != expected) {}
    }
  }
  noc[6] = 0;
  return expected;
}

// NoC0 broadcast shares its ACK counter with all other NoC0 writes.
// BRISC drains unicast before entry and waits here for each packet.
inline void broadcast(Broadcast vc, unsigned tile, unsigned targets, unsigned peers, unsigned base, unsigned bytes) {
  auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
  broadcast_packets<false>(noc, vc, tile, targets, peers, base, bytes);
}

}  // namespace sonic::blackhole::noc
