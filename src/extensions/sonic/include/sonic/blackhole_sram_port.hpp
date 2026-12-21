#pragma once

#include "blackhole_io.hpp"

namespace sonic::blackhole {

// A non-streaming kernel can issue a burst to the same striped arena
// without constructing a ConvStream or launching the other harts.
struct SramSpace {
  const float* arena;
  unsigned workers, reciprocal;
  explicit SramSpace(const DeviceIO& io)
      : arena(io.arena), workers(io.core_count), reciprocal(((1u << 24) + workers - 1) / workers) {}
};

// BRISC and NCRISC own independent NoC0 command buffers. Give each
// operand and result bank its own transaction ID so waiting for one
// never drains traffic for the next. No additional L1 is required.
template <class Stream>
struct SramPort {
  static volatile unsigned* registers() { return reinterpret_cast<volatile unsigned*>(0xffb20000); }
  const Stream& stream;
  volatile unsigned* cmd;
  unsigned tile;
  SramPort(const Stream& s, unsigned port)
      : stream(s), cmd(registers() + port * (0x800 / 4)), tile(registers()[0x148 / 4] & 0xfff) {
    cmd[1] = 0;
    cmd[4] = 0;
  }
  void select(unsigned id) { cmd[6] = id << 10; }
  template <bool Write>
  void transfer(unsigned owner, unsigned remote, unsigned data, unsigned bytes) {
    cmd[0] = Write ? data : remote;
    cmd[2] = Write ? tile : owner;
    cmd[3] = Write ? remote : data;
    cmd[5] = Write ? owner : tile;
    cmd[7] = Write ? 0x12 : 0x2090;
    cmd[8] = bytes;
    cmd[16] = 1;
    // Read back CMD_CTRL before reprogramming the initiator or
    // publishing the sequence to another hart.
    while (cmd[16]) {}
  }
  // Read a constant in this worker's own firmware through its local
  // endpoint. The caller must retire the selected transaction ID.
  void read_local(const float* source, float* dest, unsigned bytes) {
    transfer<false>(tile, reinterpret_cast<__UINTPTR_TYPE__>(source), reinterpret_cast<__UINTPTR_TYPE__>(dest), bytes);
  }
  template <bool Write>
  void copy(unsigned address, const float* ptr, unsigned bytes, const float* base = nullptr) {
    unsigned offset = address - DeviceIO::sram_base;
    unsigned data = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
    while (bytes) {
      const unsigned page = offset >> 12, inside = offset & 4095;
      // ceil(2^24 / cores) is exact for every 16-bit page number:
      // rounding error < 1/256, less than the smallest nonzero fraction.
      const unsigned group = (page * stream.reciprocal) >> 24;
      const unsigned owner = grid::tile(page - group * stream.workers);
      const unsigned remote = reinterpret_cast<__UINTPTR_TYPE__>(base ? base : stream.arena) + group * 4096 + inside;
      const unsigned n = bytes < 4096 - inside ? bytes : 4096 - inside;
      transfer<Write>(owner, remote, data, n);
      bytes -= n;
      offset += n;
      data += n;
    }
  }
  void read(unsigned address, float* dest, unsigned bytes) { copy<false>(address, dest, bytes); }
  static void wait(unsigned id) {
    while (registers()[0x240 / 4 + id] & 255) {}
    asm volatile("fence iorw, iorw" ::: "memory");
  }
};

}  // namespace sonic::blackhole
