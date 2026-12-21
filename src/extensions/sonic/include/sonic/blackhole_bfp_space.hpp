#pragma once

#include "blackhole_sram_port.hpp"

namespace sonic::blackhole {

// Keep each core's share contiguous. A stripe owns eight 8x16 chunks.
// Each fits both its 144-byte packed payload and a 256-byte BF16 view
// inside the original 512-byte allocation. Only the stride-two shortcut
// needs both at once. The main branch still reads the packed tensor.
struct BfpShard {
  unsigned page, group, first;
  BfpShard(const SramSpace& space, unsigned address)
      : page((address - DeviceIO::sram_base + 4095) >> 12), group(page * space.reciprocal >> 24),
        first(page - group * space.workers) {}

  unsigned owned(const SramSpace& space, unsigned owner, unsigned chunks) const {
    unsigned full = (chunks / 8 * space.reciprocal) >> 24;
    unsigned relative = owner < first ? owner + space.workers - first : owner - first;
    unsigned start = (full * space.workers + relative) * 8;
    return full * 8 + (chunks <= start ? 0 : chunks - start < 8 ? chunks - start : 8);
  }
  float* local(const SramSpace& space, unsigned owner) const {
    return space.arena + (group + (owner < first)) * 1024;
  }
};

struct BfpPort : SramPort<SramSpace> {
  using SramPort::SramPort;
  unsigned pending = 0, id = 0;
  void select(unsigned transaction) {
    id = transaction;
    pending = 0;
    SramPort::select(id);
  }
  void drain() {
    wait(id);
    pending = 0;
  }
  void issue() {
    if (++pending >= 128) drain();
  }
  // The packed port indexes chunks. Spatial readers index individual
  // 16-channel pixels inside the expanded view of the same stripes.
  template <bool Write, bool Pixels = false>
  void span(const BfpShard& shard, const float* ptr, unsigned start, unsigned count, unsigned preserved = 0) {
    constexpr unsigned length = Pixels ? 64 : 8, bytes = Pixels ? 32 : 144;
    auto data = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
    while (count) {
      const unsigned stripe = start / length, inside = start % length;
      const unsigned round = stripe * stream.reciprocal >> 24;
      unsigned owner = shard.first + stripe - round * stream.workers;
      if (owner >= stream.workers) owner -= stream.workers;
      unsigned remote = reinterpret_cast<__UINTPTR_TYPE__>(shard.local(stream, owner));
      if constexpr (Pixels)
        if (preserved) remote += shard.owned(stream, owner, preserved) * 144;
      remote += (round * length + inside) * bytes;
      unsigned n = count < length - inside ? count : length - inside;
      transfer<Write>(grid::tile(owner), remote, data, n * bytes);
      issue();
      data += n * bytes;
      start += n;
      count -= n;
    }
  }
  void gather(unsigned address, float* ptr, unsigned start, unsigned count) {
    span<false>(BfpShard(stream, address), ptr, start, count);
    drain();
  }
};
}  // namespace sonic::blackhole
