// Run a long-context attention shard without synthesizing thousands of full decoder steps.
#include "blackhole_cache.hpp"
#include "blackhole_noc.hpp"

using namespace sonic::blackhole;

struct Storage {
  static constexpr unsigned dram = 17 | (12 << 6);
  unsigned tiles = 0;

  void read(unsigned address, void* dst, unsigned bytes) {
    for (unsigned i = 0; i < bytes; i += noc::max_transfer) {
      const unsigned size = bytes - i > noc::max_transfer ? noc::max_transfer : bytes - i;
      noc::transfer<false>(dram, reinterpret_cast<unsigned>(dst) + i, 0x30000 + address + i, size);
    }
  }

  void mma(unsigned n) { tiles += n; }
};

struct Entry {
  char name[24];
  unsigned value;
};
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};

extern "C" void block() {
  auto& attention = *reinterpret_cast<cache::Attention<8>*>(0x30000);
  auto* query = reinterpret_cast<float*>(0x10000);
  auto* sinks = reinterpret_cast<float*>(0x20000);
  Storage storage;
  noc::transfer<false>(Storage::dram, 0x10000, 0x10000, 8 * cache::row_bytes);
  noc::transfer<false>(Storage::dram, 0x20000, 0x20000, 8 * sizeof(float));
  attention.run(storage, 17 * cache::window - 1, query, sinks);
  // Eight ring tiles and two compressed tiles, each with two projections.
  if (storage.tiles != (8 + 2) * 2 * (cache::width / 16)) __builtin_trap();
  noc::transfer<true>(Storage::dram, 0x10000, 0x10000, 8 * cache::row_bytes);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
