#pragma once

#include "blackhole_noc.hpp"

namespace sonic::blackhole::ethernet {
// Packets end at a fixed word in each slot so a shorter packet never
// polls stale data from a longer one. Keep ACKs in a separate slot since
// a link can reverse direction before the previous sender reads the ACK.
enum class Mailbox : unsigned { attention_input, attention_sum, expert_input, expert_sum };
constexpr unsigned ack_mailbox = 0x18000;
constexpr unsigned mailbox_end = 0x6f000;
constexpr unsigned packet_bytes(unsigned payload) { return (payload + 16) & ~15u; }

template <bool write>
inline void transfer(unsigned port, unsigned local, unsigned remote, unsigned bytes) {
  noc::transfer<write>((20 + port) | (25 << 6), local, remote, bytes);
}

inline void tx_register(unsigned port, unsigned offset, unsigned value) {
  // Nonposted NoC writes require matching low four address bits.
  alignas(16) unsigned words[4];
  auto& word = words[(offset & 15) / 4];
  word = value;
  transfer<true>(port, reinterpret_cast<unsigned>(&word), 0xffb90000 + offset, sizeof(word));
}

inline void wait_for_tx(unsigned port) {
  // Blackhole TXQ0_STATUS.CMD_ONGOING. The register and NoC destination
  // must have matching low address bits. Acceptance allows us to program
  // the next command, but only a peer ACK releases the payload slot.
  alignas(16) unsigned words[4];
  do {
    transfer<false>(port, reinterpret_cast<unsigned>(&words[2]), 0xffb90008, 4);
  } while (words[2] & (1u << 16));
}

template <bool send, Mailbox slot, class Packet>
void exchange(unsigned port, Packet& packet, unsigned payload, unsigned generation, unsigned end = mailbox_end) {
  constexpr unsigned max_transfer = noc::max_transfer;
  static_assert(alignof(Packet) >= 16 && sizeof(Packet) <= mailbox_end - ack_mailbox - 16);
  const unsigned bytes = packet_bytes(payload);
  const unsigned mailbox = payload ? end - bytes : ack_mailbox;
  const unsigned address = reinterpret_cast<unsigned>(&packet);
  // Nonzero, distinct tickets for every phase, direction and batch.
  const unsigned ticket = (generation << 2) + static_cast<unsigned>(slot) + 1;
  const unsigned tail = bytes - 16;
  auto* const ready = reinterpret_cast<volatile unsigned*>(address + bytes - 4);
  if constexpr (send) {
    for (unsigned i = payload; i < bytes - 4; i += 4)
      *reinterpret_cast<volatile unsigned*>(address + i) = 0;
    *ready = ticket;
  } else {
    for (;;) {
      transfer<false>(port, address + tail, mailbox + tail, 16);
      if (*ready == ticket) break;
      asm volatile(".word 0x0100000f" ::: "memory");  // RV32 PAUSE
    }
  }
  for (unsigned i = 0; i < bytes; i += max_transfer) {
    const unsigned size = bytes - i < max_transfer ? bytes - i : max_transfer;
    transfer<send>(port, address + i, mailbox + i, size);
  }
  if constexpr (send) {
    wait_for_tx(port);
    tx_register(port, 0x14, mailbox);  // Local Ethernet SRAM
    tx_register(port, 0x18, bytes);
    tx_register(port, 0x1c, mailbox);  // Remote Ethernet SRAM
    tx_register(port, 0x04, 2);        // ETH_TXQ_CMD_START_DATA
  }
}
}  // namespace sonic::blackhole::ethernet
