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
}  // namespace sonic::blackhole::noc
