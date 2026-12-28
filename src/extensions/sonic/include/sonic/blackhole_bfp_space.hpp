#pragma once

#include "blackhole_bfp_order.hpp"
#include "blackhole_sram_port.hpp"

namespace sonic::blackhole {

// Keep each core's share contiguous. A stripe owns eight 8x16 chunks.
// A 3x3 consumer widens each 144-byte payload to 256 bytes in a
// separate input bank. A projection uses the original packed view.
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
  // Packed activations are striped in groups of eight 8x16 chunks.
  template <bool Write>
  void span(const BfpShard& shard, const float* ptr, unsigned start, unsigned count) {
    constexpr unsigned length = 8, bytes = 144;
    auto data = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
    while (count) {
      const unsigned stripe = start / length, inside = start % length;
      const unsigned round = stripe * stream.reciprocal >> 24;
      unsigned owner = shard.first + stripe - round * stream.workers;
      if (owner >= stream.workers) owner -= stream.workers;
      unsigned remote = reinterpret_cast<__UINTPTR_TYPE__>(shard.local(stream, owner));
      remote += (round * length + inside) * bytes;
      unsigned n = count < length - inside ? count : length - inside;
      transfer<Write>(grid::tile(owner), remote, data, n * bytes);
      issue();
      data += n * bytes;
      start += n;
      count -= n;
    }
  }

  void read_chunks(const BfpShard& src, ResidualLayout::Address a, unsigned offset, float* dst, unsigned n) {
    const auto* p = src.local(stream, a.owner) + (a.chunk + offset) * 36;
    transfer<false>(grid::tile(a.owner), reinterpret_cast<__UINTPTR_TYPE__>(p),
                    reinterpret_cast<__UINTPTR_TYPE__>(dst), n * 144);
    issue();
  }

  // Fetch an entire team's block with one read. Only split blocks
  // need separate commands per panel to keep their tight output pitch.
  void projection(const BfpShard& src, const ResidualLayout& layout, float* dst, unsigned rotate,
                  unsigned lane, unsigned step, unsigned start, unsigned strips) {
    for (unsigned i = lane; i < layout.teams; i += step) {
      const auto panel = ((rotate + i) % layout.teams) * layout.panels;
      for (unsigned pos = start; pos < start + strips;) {
        const unsigned offset = pos % 8;
        const unsigned left = start + strips - pos;
        const unsigned n = left < 8 - offset ? left : 8 - offset;
        auto a = layout.locate(pos / 8, panel);
        auto* out = dst + (panel * strips + pos - start) * 36;
        if (n == 8) read_chunks(src, a, 0, out, layout.panels * 8);
        else for (unsigned j = 0; j < layout.panels; ++j)
          read_chunks(src, a, offset + j * 8, out + j * strips * 36, n);
        pos += n;
      }
    }
  }

  // A single packed row block occupies at most two stripes.
  // Each reader issues at most 64 panels and no more than 128 reads.
  void pointwise(BfpShard src, float* dst, unsigned strips, unsigned panels, unsigned rotate,
                 unsigned lane, unsigned step, unsigned start, unsigned n) {
    constexpr unsigned workers = folded_workers, page = DeviceIO::sram_stripe;
    constexpr unsigned payload = 144, stripe_bytes = 8 * payload;
    const auto arena = reinterpret_cast<__UINTPTR_TYPE__>(stream.arena);
    auto* const regs = cmd;
    regs[5] = tile;
    regs[7] = 0x2090;
    for (unsigned i = lane; i < panels; i += step) {
      const unsigned p = (rotate + i) & (panels - 1);
      const unsigned chunk = p * strips + start;
      const unsigned stripe = chunk / 8, inside = chunk & 7;
      const unsigned round = stripe / workers;
      unsigned owner = stripe - round * workers + src.first;
      if (owner >= workers) owner -= workers;
      const auto target = reinterpret_cast<__UINTPTR_TYPE__>(dst + p * n * 36);
      const unsigned base = arena + src.group * page + round * stripe_bytes;
      const unsigned count = n < 8 - inside ? n : 8 - inside;
      regs[0] = base + (owner < src.first ? page : 0) + inside * payload;
      regs[2] = grid::tile(owner);
      regs[3] = target;
      regs[8] = count * payload;
      regs[16] = 1;
      while (regs[16]) {}
      // Crossing worker zero advances the physical SRAM page. Crossing
      // the tensor's first owner advances the local packed stripe.
      if (count != n) {
        if (++owner == workers) owner = 0;
        regs[0] = base + (owner < src.first ? page : 0) + (owner == src.first ? stripe_bytes : 0);
        regs[2] = grid::tile(owner);
        regs[3] = target + count * payload;
        regs[8] = (n - count) * payload;
        regs[16] = 1;
        while (regs[16]) {}
      }
    }
  }

  void gather(unsigned address, float* ptr, unsigned start, unsigned count) {
    span<false>(BfpShard(stream, address), ptr, start, count);
    drain();
  }
};
}  // namespace sonic::blackhole
