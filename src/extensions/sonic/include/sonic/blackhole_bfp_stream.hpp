#pragma once

#include "blackhole_bfp_act.hpp"
#include "blackhole_bfp_bias.hpp"
#include "blackhole_bfp_dot.hpp"
#include "blackhole_bfp_order.hpp"
#include "blackhole_bfp_head.hpp"
#include "blackhole_bfp_halo.hpp"
#include "blackhole_bfp_reduce.hpp"
#include "blackhole_bfp_partial.hpp"
#include "blackhole_bfp_staged.hpp"
#include "blackhole_bfp_residual.hpp"
#include "blackhole_bfp_space.hpp"
#include "blackhole_harts.hpp"
#include "blackhole_multicast.hpp"
#include "blackhole_image.hpp"
#include "blackhole_stream_layout.hpp"

asm(".equ SONIC_SPLIT, 1");

namespace sonic::blackhole {

// BF16 Dst remains live up to each partial boundary. NCRISC prefetches
// rows with TRISC2 on wide projections while TRISC0 and TRISC1 compute.
// BRISC drains the previous result into the sharded activation tensor.
struct alignas(64) ConvStream {
  static constexpr unsigned bank_words = 36 * 1024;
  static constexpr unsigned expanded_words = 8 * 8 * 64;  // Eight panels of eight BF16 strips.
  static constexpr unsigned spatial_bank(const BfpHalo& halo) {
    return halo.shard * 32 > BfpHalo::capacity ? 30 * 1024 : bank_words;
  }
  using Stripe56 = BfpHalo::Stripe<56>;
  using Stripe28 = BfpHalo::Stripe<28>;
  static_assert(Stripe56::aligned() && Stripe28::aligned() && Stripe56::words >= Stripe28::words);
  static constexpr unsigned stripe_start = bank_words - Stripe56::words;
  struct Geometry {
    unsigned bias, relu, input, output, batch, h, w, channels, oh, ow, oc, kh, sh;
    unsigned block_columns, channel_teams, bfp_depth, planar;
    unsigned partial_tiles;
    BfpHalo window{*this, folded_workers};
    unsigned waves{folded_waves(batch, kh, sh, channels, oc / channel_teams, channel_teams)};
    constexpr unsigned rows() const { return batch * oh * ow; }
    constexpr unsigned pixels() const { return batch * h * w; }
    constexpr unsigned readers() const { return bfp_readers(kh, channels); }
    ResidualLayout source{pixels(), channels};
    ResidualLayout target{rows(), oc};
    constexpr bool local_read() const { return sh == 1 && source.teams == 1; }
    constexpr bool spatial() const { return kh == 3; }
    // Lend 24 KiB from each bank to the largest spatial halo. Deep
    // pointwise inputs still have both full 144 KiB banks.
    constexpr unsigned bank() const {
      return spatial() ? spatial_bank(window) : bank_words;
    }
    constexpr bool handoff() const { return folded_handoff(batch, kh, sh, relu); }
    BfpHalo send{BfpHalo::Destination{oh, ow, batch, oc}, folded_workers};
    bool direct_out{handoff() && BfpHalo::direct(ow, oc)};
    bool direct_in{folded_prepared(batch, kh) && sh == 1 && BfpHalo::direct(w, channels)};
    constexpr unsigned boundary() const { return 2 * spatial_bank(send); }

    // Borrow the top of the second input bank for two BF16 transfer
    // slots. A wide projection can do so only if its single block
    // fits in the first bank. Every channel team has one output block.
    consteval bool handoff_fits() const {
      if (!channel_teams || folded_workers % channel_teams || oc != block_columns * channel_teams ||
          oc % 16 || block_columns % 16 || target.teams || waves != 1 || oh != ow ||
          !send.reciprocal_fits() || static_cast<unsigned long long>(rows()) * ow > (1ull << 32) ||
          send.shard * 32 + boundary() * 4 > 8 * bank_words + BfpHalo::capacity) return false;
      if (direct_out && (channel_teams != 1 ||
          (!local_read() && channels / 16 * 8 * (planar ? 64 : 36) > stripe_start))) return false;
      const unsigned members = folded_workers / channel_teams;
      const unsigned step = folded_strip_step(rows(), kh, sh, channels, members, oc);
      const unsigned blocks = rows() / (8 * step);
      const unsigned strips = (blocks + members - 1) / members * step;
      const unsigned second = local_read() || strips <= 8 ? 0 : channels / 16 * 8 * (planar ? 64 : 36);
      return bank_words + second + 2 * expanded_words <= boundary();
    }
    // A uniform eight-image pass has no local residual layout.
    // Keep the unrolled shortcut selectors out of its firmware.
    constexpr bool direct_samples() const {
#ifdef SONIC_BFP8_SINGLE_TILE
      return false;
#else
      return source.teams != 0;
#endif
    }
    constexpr bool sample() const { return kh == 1 && sh == 2; }

    // Prove that reducing a spatial block to one strip always
    // terminates. Horizontal and image seams can extend its span.
    consteval bool fits() const {
      if (!channels || (channels & (channels - 1)) || channels % 32 || bfp_depth % 32 ||
          partial_tiles % 2 || !block_columns || block_columns > 128 || rows() % (8 * waves)) return false;
      if ((sample() || spatial()) && !window.reciprocal_fits()) return false;
      if (spatial() && (w != h || w < 2 ||
          static_cast<unsigned long long>(pixels()) * (channels / 16) * w > (1ull << 32))) return false;
      if (sample() && (w != h || ow != oh || w != 2 * ow || !window.sample_fits(bank_words))) return false;
      if (sample() && source.teams && (!direct_samples() || !window.scatter_fits(source, bank_words))) return false;
      if (target.teams && (target.teams != channel_teams || waves != 1 || partial_tiles)) return false;
      if (local_read() && (channel_teams != 1 || waves != 1)) return false;
      if (direct_in && (channel_teams != 1 || waves != 1 ||
          folded_strip_step(rows(), kh, sh, channels, folded_workers, oc) != 7)) return false;
      if (handoff() && !handoff_fits()) return false;
      if (!spatial()) {
        // Two stripe fragments per panel fit the 8-bit NoC counter.
        return channels / 16 / readers() <= 64 && channels / 16 * 8 * (planar ? 64 : 36) <= bank_words;
      }
      // Each worker owns at most one more eight-chunk stripe than
      // the average. Borrow bank zero until assembly has completed.
      const unsigned chunks = pixels() * channels / 128;
      if ((chunks + 8 * folded_workers - 1) / (8 * folded_workers) * 8 * 64 > bank() ||
          window.shard * 32 + 8 * bank() > 8 * bank_words + BfpHalo::capacity) return false;
      if (window.reuse_rows()) {
        if (channel_teams != 1 || waves != 1 || rows() % 56) return false;
        const auto blocks = rows() / 56;
        for (unsigned i = 0; i < folded_workers; ++i) {
          const auto range = Image::split(blocks, i, folded_workers);
          if (range.first != range.last &&
              window.length(range.first * 56, (range.last - range.first) * 56) * channels > 2 * bank()) return false;
        }
      }
      for (unsigned i = 0; i < rows(); i += 8)
        if (window.length(i, 8) * channels > 2 * bank()) return false;
      return true;
    }
  };
  struct Signal {
    volatile unsigned value;
    void publish(unsigned n) {
      harts::fence();
      value = n;
    }
    void wait(unsigned n) const {
      while (value < n) harts::pause();
      harts::fence();
    }
  };
  Signal issued, finished[4], expanded, ready, fetched[2], consumed, computed, packed, stored;
  Signal sampled[4], captured;
  bool reuse_halo;
  struct {
    const float* lhs;
    const float* rhs;
    float* dst;
    unsigned chunks;
  } addition;
  alignas(64) float partial[64 * 128 / 2];
  alignas(64) float alternate[folded_alternate_bytes / 4];
  float* arriving;
  const Geometry* shape;
  const DeviceIO* device;
  const float* filter;
  unsigned first, last, first_col, width;
  struct {
    grid::Grid* grid;
    unsigned source, bytes, teams, group, copies, expected;
  } pending_filter;
  // Place the halo after the active pair of input banks. The spatial
  // expansion borrows bank zero until all three senders have drained.
  alignas(64) float inputs[2 * bank_words + BfpHalo::capacity / 4];
  float* halo_data() { return inputs + 2 * shape->bank(); }
  alignas(64) float sums[2][8 * 8 * 36];
  alignas(64) float offsets[80];

  // Direct projections with a single K slice can share one signed
  // BFP8_B tile and one epilogue across two 128-column blocks. Borrow
  // the high end of each short input bank for the wider scratch.
  static constexpr unsigned wide_words = 16 * 8 * 36;
  static_assert(256 / 16 * 8 * 64 + 2 * wide_words <= bank_words);
  float* result(unsigned b, unsigned nc) {
    return nc == 256 ? inputs + (b % 2 + 1) * bank_words - wide_words : sums[b % 2];
  }

  template <class Visit>
  [[gnu::always_inline]] void blocks(const Visit& visit) {
    unsigned block = 0;
    const auto& h = shape->window;
    unsigned columns = shape->block_columns;
    if (width == 256 && columns == 128 && shape->kh == 1 && shape->sh == 1 && !shape->partial_tiles &&
        shape->channels <= 256 && shape->bfp_depth == shape->channels) columns = 256;
    for (unsigned start = first; start < last;) {
      const unsigned block_strips = shape->spatial() && shape->sh == 1 ? 7 : 8;
      unsigned n = Image::smaller(block_strips, last - start), span = 0;
      // Align long projections to stripe boundaries when the
      // leading fragment fits without introducing a new block.
      if (!shape->spatial() && shape->rows() % 64 == 0 && (start & 7) &&
          (start & 7) + (last - start) <= ((last - start + 7) & ~7u))
        n = Image::smaller(n, 8 - (start & 7));
      if (shape->spatial()) {
        // If the entire job fits in one span there is no concurrent
        // gather. Let the final 14x14 -> 7x7 window use both banks.
        const unsigned limit = shape->bank() * 2 / shape->channels;
        span = h.length(start * 8, n * 8);
        if (start != first || n < last - first || span > 2 * limit)
          while (span > limit) span = h.length(start * 8, --n * 8);
      }
      for (unsigned col = 0; col < width; col += columns)
        visit(block++, start, n, col, columns, span);
      start += n;
    }
  }

  unsigned tail_b, tail_start;

  float* widened(unsigned b) {
    return inputs + shape->boundary() - 2 * expanded_words + (b % 2) * expanded_words;
  }

  void scatter(BfpPort& port, unsigned b, unsigned start, unsigned strips, unsigned lane, unsigned lanes) {
    const auto& halo = shape->send;
    port.cmd[2] = port.tile;
    port.cmd[7] = 0x12;
    if (shape->direct_out) {
      const auto write = shape->w == 56 ? Stripe56::scatter : Stripe28::scatter;
      return write(port, inputs + stripe_start, widened(b), start, strips, lane, lanes);
    }
    const auto position = halo.locate(start * 8);
    auto* src = widened(b);
    auto* dst = inputs + shape->boundary();
    for (unsigned p = lane; p < width / 16; p += lanes)
      halo.write_rows(port, dst, src + p * strips * 64, position, strips * 8, (first_col / 16 + p) * halo.panel);
  }

  // The last block has no successor to hide its writes. Both
  // readers and the math hart can share the tail with BRISC after they
  // have finished their original jobs. Keep tag 12 for the filter.
  void help_scatter(unsigned lane) {
    SramSpace space(*device);
    BfpPort port(space, lane);
    port.select(lane == 1 ? 11 : 11 + lane);
    ready.wait(1);
    packed.wait(tail_b + 1);
    scatter(port, tail_b, tail_start, last - tail_start, lane, 4);
    port.drain();
  }

  void expand() {
    const auto& s = *shape;
    SramSpace space(*device);
    BfpShard shard(space, s.input);
    auto* p = shard.local(space, device->core_index);
    unsigned n = shard.owned(space, device->core_index, s.pixels() * s.channels / 128);
    for (unsigned pass = 0; pass < 2; ++pass) {
      const auto [first, last] = BfpHalo::half(n, device->core_index, pass);
      bh_halo_expand(p + first * 36, inputs + first * 64, last - first);
      expanded.publish(pass + 1);
    }
  }

  // NCRISC and TRISC2 have separate NoC command buffers. Each lane
  // publishes its own completion sequence for the alternating L1 banks.
  static constexpr unsigned read_id(unsigned slot, unsigned lane) {
    return StreamLayout::lhs_id(slot) + lane * 6;
  }
  static constexpr unsigned bias_id = 10;

  void gather(unsigned lane) {
    const auto& s = *shape;
    SramSpace space(*device);
    if (s.local_read() || s.direct_in) return;
    const unsigned readers = s.readers();
    if (lane >= readers && !s.spatial()) return;
    // The four sample senders own all command buffers until the
    // grid barrier. Even selecting a new transaction ID must wait.
    if (s.sample()) ready.wait(1);
    BfpPort port(space, 1 + lane);
    port.select(0);
    BfpShard input(space, s.input);
    if (s.spatial()) {
      if (!reuse_halo) {
        // NCRISC, TRISC2 and TRISC1 own command ports 1..3. Keep
        // transaction 12 free for the concurrent single-team filter.
        port.select(lane ? 12 + lane : 11);
        const unsigned count = input.owned(space, device->core_index, s.pixels() * s.channels / 128);
        s.window.distribute(port, input, inputs, halo_data(), device->core_index, lane, count, expanded);
        sampled[lane].publish(1);
      }
      if (lane) return;
      ready.wait(2);
    }
    unsigned slot = 0, filled = 0;
    const bool reuse = s.spatial() && s.window.reuse_rows() && first < last;
    const auto base = reuse ? s.window.offset(first * 8) : 0;
    const auto pitch = reuse ? s.window.length(first * 8, (last - first) * 8) : 0;
    blocks([&](unsigned, unsigned start, unsigned strips, unsigned col, unsigned, unsigned span) {
      if (col) return;
      const unsigned b = slot++;
      if (b >= 2) consumed.wait(b - 1);
      port.select(read_id(b, lane));
      auto* dst = inputs + (b % 2) * s.bank();
      if (reuse) {
        const auto stop = s.window.offset(start * 8) - base + span;
        s.window.fetch<8>(port, halo_data(), inputs + filled * 8, base + filled,
                          stop - filled, device->core_index, 0, 1, pitch);
        filled = stop;
      } else if (s.spatial()) s.window.fetch<8>(port, halo_data(), dst, s.window.offset(start * 8), span, device->core_index);
      else if (s.sample())
        s.window.fetch<BfpHalo::chunk_words>(port, halo_data(), dst, start, strips, device->core_index, lane, readers);
      else if (s.source.teams)
        port.projection(input, s.source, dst, device->core_index, lane, readers, start, strips);
      else if (!s.planar)
        port.pointwise(input, dst, s.pixels() / 8, s.channels / 16, device->core_index, lane, readers, start, strips);
      else for (unsigned i = 0; i < s.channels / 16; ++i) {
        unsigned p = (device->core_index + i) & (s.channels / 16 - 1);
        unsigned chunk = p * (s.pixels() / 8) + start;
        port.read(s.input + chunk * 256, dst + p * strips * 64, strips * 256);
      }
      // Completion belongs to the destination bank. Publish once the
      // final command has been accepted, then fill the other bank.
      fetched[lane].publish(b + 1);
    });
  }

  // An idle second reader can pack the low Dst half while the high
  // half is being computed. With at most eight strips, even a two-reader
  // projection finishes all of its input reads in the first bank.
  bool split_bias() const {
    return shape->kh == 1 && !shape->partial_tiles &&
           (shape->readers() == 1 || shape->local_read() || last - first <= 8);
  }
  float* signed_buffer(unsigned nc) {
    return nc == 256 ? inputs + bank_words - 2 * wide_words : partial;
  }
  void capture() {
    blocks([&](unsigned b, unsigned, unsigned strips, unsigned, unsigned nc, unsigned) {
      if (b) packed.wait(b);
      bh_staged_capture(signed_buffer(nc), nc, strips);
      captured.publish(b + 1);
    });
  }

  template <bool Math>
  void compute() {
    const auto& s = *shape;
    const unsigned tiles = s.channels / 16, taps = s.kh * s.kh, slice = s.bfp_depth / 16;
    if constexpr (!Math)
      if (s.spatial() && !reuse_halo) expand();
    unsigned slot = 0;
    float* local_source = nullptr;
    float* local_target = nullptr;
    if constexpr (Math) {
      if (s.target.teams) {
        SramSpace space(*device);
        local_target = BfpShard(space, s.output).local(space, device->core_index);
      }
    } else if (s.local_read()) {
      SramSpace space(*device);
      local_source = BfpShard(space, s.input).local(space, device->core_index);
    }
    blocks([&](unsigned b, unsigned start, unsigned strips, unsigned col, unsigned nc, unsigned pitch) __attribute__((always_inline)) {
      if constexpr (Math) {
        if (!b && !s.local_read() && !s.direct_in) fetched[0].wait(1);
        const bool single = bfp_reduction_step(s.kh, s.sh, s.channels, s.partial_tiles) == 16;
        if (single && s.partial_tiles) bh_partial_stream_k16(tiles * taps, nc, strips, slice, s.partial_tiles, partial, b);
        else if (single) bh_bfp_reduce_stream(tiles * taps, nc, strips, slice, b);
        else if (s.partial_tiles) bh_partial_stream(tiles * taps, nc, strips, slice, s.partial_tiles, partial, b);
        else bh_bfp_reduce_math(tiles * taps, nc, strips, slice);
        DeviceIO::mma(tiles * taps * strips * (nc / 16));
        if (s.handoff()) {
          // TRISC0 owns the grouped pack and the subsequent BF16 expansion.
          computed.publish(b + 1);
          packed.wait(b + 1);
          return;
        }
        if (split_bias()) captured.wait(b + 1);
        else {
          if (!s.partial_tiles) bh_staged_capture(signed_buffer(nc), nc, strips);
          computed.publish(b + 1);
        }
        if (b >= 2 && !s.target.teams) stored.wait(b - 1);
        auto* dst = result(b, nc);
        if (local_target) dst = local_target + ((start - first) * s.target.panels + col / 16 * strips) * 36;
        bh_bias_pack(dst, nc, strips, s.relu, col + nc < width || start + strips < last);
        packed.publish(b + 1);
      } else {
        auto* lhs = inputs + (slot % 2) * s.bank();
        const auto* rhs = filter + (col * tiles * taps / 4) * 17;
        if (local_source) {
          lhs = local_source + (start - first) * tiles * 36;
        } else if (!col && !s.direct_in) {
          for (unsigned lane = 0; lane < s.readers(); ++lane) {
            fetched[lane].wait(slot + 1);
            BfpPort::wait(read_id(slot, lane));
          }
        }
        if (!b && s.channel_teams == 1) finish_filter(12);
        if (taps == 9) {
          if (s.direct_in) {
            lhs = inputs + stripe_start + (start - first) / 7 * (s.w == 56 ? 57 : 58) * 8;
            pitch = s.w == 56 ? Stripe56::panel : Stripe28::panel;
          } else if (s.window.reuse_rows()) {
            lhs = inputs + (s.window.offset(start * 8) - s.window.offset(first * 8)) * 8;
            pitch = s.window.length(first * 8, (last - first) * 8);
          }
          if (s.window.reuse_rows() && strips == 7 && nc == 64) {
            bh_bf16_row56_unpack(lhs, rhs, pitch);
          } else {
            // The deepest 3x3 filter groups all nine taps for each
            // 64-channel slice. No im2col copy or extra NoC pass.
            const unsigned position = start * 8 % (s.ow * s.oh);
            const void* bases[9];
            for (unsigned i = 0; i < taps; ++i)
              bases[i] = lhs + ((i / 3) * (s.w + 1) + i % 3) * 8;
            if (slice < tiles)
              bh_bf16_grouped_unpack(bases, rhs, tiles, nc, strips, pitch, s.w | (s.sh << 16), position);
            else
              bh_bf16_window_unpack(bases, rhs, tiles, nc, strips, pitch, s.w | (s.sh << 16), position);
          }
        } else if (s.planar) bh_bf16_dot_unpack(lhs, rhs, tiles, nc, strips, slice);
        // A halo expansion records its own REPLAY on this thread.
        else bh_bfp_dot_stream(lhs, rhs, tiles, nc, strips, slice, s.handoff() ? 0 : b);
        if (col + nc == width) consumed.publish(++slot);
        if (!b) BfpPort::wait(bias_id);
        const float* bias = offsets;
        if (col) bias += (col / nc) * ((nc + 16) / 4);
        if (s.handoff()) {
          computed.wait(b + 1);
          if (b >= 2) stored.wait(b - 1);
          auto* dst = sums[b % 2];
          if (s.partial_tiles) bh_partial_bias(dst, bias, nc, halo_pack, strips, partial);
          else if (split_bias()) {
            captured.wait(b + 1);
            bh_staged_finish(dst, bias, nc, halo_pack, strips, partial);
          } else bh_staged_bias(dst, bias, nc, halo_pack, strips, partial);
          bh_stage_expand(dst, widened(b), nc / 16, strips);
          packed.publish(b + 1);
          return;
        }
        bh_bias_math(signed_buffer(nc), bias, nc, strips, s.partial_tiles,
                     split_bias() ? &captured.value : &computed.value, b + 1,
                     !s.spatial() && !s.planar && (col + nc < width || start + strips < last));
      }
    });
  }

  // The spare filter slot remains disjoint from the running kernel.
  // Compile every sender and receiver interval into a worker lookup.
  template <unsigned Teams, unsigned Bytes>
  void prefetch(grid::Grid& grid, unsigned source, float* dst) {
    using Columns = FilterColumns<folded_workers>;
    constexpr bool multicast = Columns::selected(Teams, Bytes);
    constexpr unsigned group = multicast ? 1 : StreamLayout::replica_group(folded_workers, Teams, Bytes);
    static_assert(group == 1 || group == 10);
    static constexpr Columns columns(Teams);
    arriving = dst;
    pending_filter = {&grid, source, Bytes, Teams, group, multicast ? unsigned(columns.copies[grid.index]) : 1u, 0};
  }

  // BRISC starts the next read after releasing TRISC and NCRISC. Each
  // sender owns its NoC1 command buffer until the linked packet tail.
  [[gnu::noinline]] void issue_prefetch(DeviceIO& io) {
    auto& p = pending_filter;
    if (!p.bytes) return;
    const unsigned bytes = p.bytes;
    p.bytes = 0;
    if (!p.copies) return;
    auto* regs = filter_port();
    regs[6] = 6u << 10;
    if (p.group == 1) replicate_filter<1, true>(io, *p.grid, p.source, arriving, bytes, p.teams);
    else replicate_filter<10, true>(io, *p.grid, p.source, arriving, bytes, p.teams);
    if (FilterColumns<folded_workers>::push(p.teams, bytes)) {
      finish_filter(6);
      // These ten seeds have disjoint addresses on every worker.
      // The owner can push its slice as soon as its own read completes.
      const unsigned rank = p.grid->index % 10;
      constexpr unsigned page = DeviceIO::sram_stripe;
      const unsigned inside = (p.source - DeviceIO::sram_base) % page;
      const unsigned pages = (inside + bytes + page - 1) / page;
      const unsigned first = rank * pages / 10, last = (rank + 1) * pages / 10;
      const unsigned lo = first ? first * page - inside : 0;
      const unsigned hi = last == pages ? bytes : last * page - inside;
      regs[2] = regs[0x148 / 4] & 0xfff;
      regs[7] = 0x12;
      for (unsigned pos = lo; pos < hi; pos += noc::max_transfer) {
        const auto target = reinterpret_cast<__UINTPTR_TYPE__>(arriving) + pos;
        regs[0] = target;
        regs[3] = target;
        regs[8] = hi - pos < noc::max_transfer ? hi - pos : noc::max_transfer;
        for (unsigned step = 1; step < 10; ++step) {
          regs[5] = grid::tile(p.grid->index - rank + (rank + 10 - step) % 10);
          regs[16] = 1;
          while (regs[16]) {}
        }
      }
    }
    regs[6] = 0;
    if (p.copies == 1) return;
    finish_filter(6);
    const unsigned index = p.grid->index;
    const unsigned local = grid::tile(index);
    const unsigned targets = (local << 12) | grid::tile(index + 1 - p.copies);
    p.expected = noc::broadcast_packets<true>(regs, noc::Broadcast::column, local, targets, p.copies - 1,
                                               reinterpret_cast<__UINTPTR_TYPE__>(arriving), bytes);
  }

  // Distributed slices use ordinary writes and drain tag 6. For
  // multicast, wait for one ACK per peer and packet before the barrier.
  void finish_prefetch() const {
    if (pending_filter.copies > 1) {
      while (filter_port()[0x204 / 4] != pending_filter.expected) {}
      asm volatile("" ::: "memory");
    } else if (pending_filter.copies) finish_filter(6);
  }

  // Collect the pieces of a single-team filter from the other nine
  // workers. Their fragments became visible at the previous barrier.
  template <class IO>
  void share_filter(IO& io, grid::Grid& grid, unsigned source, unsigned bytes) {
    auto* noc = filter_port();
    noc[6] = 12u << 10;
    replicate_filter<10, true, true>(io, grid, source, arriving, bytes);
    noc[6] = 0;
  }

  void launch() {
    pending_filter.bytes = 0;
    issued.value = 0;
    for (auto& signal : finished) signal.value = 0;
    harts::start();
  }
  [[noreturn]] void worker(unsigned role) {
    for (unsigned epoch = 1;; ++epoch) {
      issued.wait(epoch);
      if (!shape) {
        if (role == 0) bh_add_read(addition.lhs, addition.chunks);
        if (role == 1) bh_add_math(addition.rhs, addition.chunks);
        if (role == 2) bh_add_pack(addition.dst, addition.chunks);
        finished[role].publish(epoch);
        continue;
      }
      if (shape->sample() && !reuse_halo) {
        if (role < 3) {
          SramSpace space(*device);
          BfpPort fetch(space, role + 1);
          // The grid multicast reserves NoC0 tag 15. Sample readers
          // use 11..14, independent of the peer filter tag on NoC1.
          fetch.select(12 + role);
          const BfpShard input(space, shape->input);
          if (shape->direct_samples())
            shape->window.local_samples(fetch, input, inputs, halo_data(), device->core_index, shape->source, role + 1);
          else shape->window.read_samples(fetch, input, inputs, device->core_index, role + 1);
          sampled[role].publish(1);
        }
        if (!shape->direct_samples()) {
          expanded.wait(1);
          shape->window.compact(inputs, halo_data(), device->core_index, role);
          sampled[role].publish(2);
        }
      }
      if (role == 0) compute<false>();
      if (role == 1 && shape->spatial() && !reuse_halo) gather(2);
      if (role == 1) compute<true>();
      if (role >= 2) gather(3 - role);
      if (role == 2 && split_bias()) capture();
      if (shape->handoff() && first < last && role > 0) help_scatter(4 - role);
      finished[role].publish(epoch);
    }
  }

  template <class IO>
  void run(IO& io, const Geometry& job, unsigned worker, unsigned count, grid::Grid& grid) {
    for (unsigned wave = 0; wave < job.waves; ++wave) {
      if (wave) grid.barrier();
      run_wave(io, job, worker, count, grid, wave);
    }
  }

  template <class IO>
  [[gnu::noinline]] void run_wave(IO& io, const Geometry& job, unsigned worker, unsigned count,
                                  grid::Grid& grid, unsigned wave) {
    reuse_halo = wave != 0 || folded_prepared(job.batch, job.kh);
    shape = &job;
    device = &io;
    filter = io.local_rhs;
    ChannelTeam team(worker, count, job.channel_teams);
    width = job.oc / job.channel_teams;
    first_col = team.id * width;
    const unsigned team_size = team.end - team.first;
    const unsigned rows = job.rows() / job.waves;
    const unsigned step = folded_strip_step(rows, job.kh, job.sh, job.channels, team_size, job.oc);
    const auto range = Image::split(rows / (8 * step), worker - team.first, team_size);
    // Neighboring channel teams can gather opposite halves of the
    // same halo. The second wave still reuses the prepared banks.
    if (job.spatial() && job.waves == 2) wave ^= team.id & 1;
    first = wave * (rows / 8) + range.first * step;
    last = wave * (rows / 8) + range.last * step;
    if (job.spatial() || job.sample())
      for (auto& signal : sampled) signal.value = 0;
    expanded.value = 0;
    // The preceding wave drained its stores. The halo lives above
    // both input banks and remains valid until the next convolution.
    ready.value = reuse_halo ? 2 : 0;
    for (auto& signal : fetched) signal.value = 0;
    consumed.value = 0;
    computed.value = 0;
    packed.value = 0;
    captured.value = 0;
    stored.value = 0;
    unsigned stride = job.block_columns + 16;
    SramSpace space(io);
    BfpPort port(space, 0);
    // The bias is first consumed after the initial matrix reduction.
    // Allow the activation reads and math to proceed while it arrives.
    if (first < last) {
      port.select(bias_id);
      port.read(job.bias + first_col / job.block_columns * stride, offsets, width / job.block_columns * stride);
    }
    unsigned epoch = issued.value + 1;
    issued.publish(epoch);
    port.select(0);
    if (!reuse_halo && job.sample()) {
      port.select(11);
      const BfpShard input(space, job.input);
      if (job.direct_samples()) job.window.local_samples(port, input, inputs, halo_data(), worker, job.source, 0);
      else job.window.read_samples(port, input, inputs, worker, 0);
      port.select(0);
      for (unsigned lane = 0; lane < 3; ++lane) sampled[lane].wait(1);
      if (!job.direct_samples()) {
        expanded.publish(1);
        job.window.compact(inputs, halo_data(), worker, 4);
        for (auto& signal : sampled) signal.wait(2);
      }
      grid.barrier();
      ready.publish(1);
    } else if (!reuse_halo && job.spatial()) {
      // No sender writes a pad pixel. Only the final barrier is
      // required, after both the local padding and remote writes.
      job.window.pad(port, halo_data(), worker);
      for (unsigned lane = 0; lane < 3; ++lane) sampled[lane].wait(1);
      grid.barrier();
      ready.publish(2);
    }
    issue_prefetch(io);
    if (job.direct_out) {
      if (job.w == 56) Stripe56::pad(port, inputs + stripe_start, worker);
      else Stripe28::pad(port, inputs + stripe_start, worker);
    } else if (job.handoff()) job.send.pad(port, inputs + job.boundary(), worker);
    BfpShard output(space, job.output);
    if (!job.target.teams) blocks([&](unsigned b, unsigned start, unsigned strips, unsigned col, unsigned nc, unsigned) {
      const bool tail = job.handoff() && start + strips == last;
      if (tail) {
        tail_b = b;
        tail_start = start;
        ready.publish(1);
      }
      packed.wait(b + 1);
      port.select(StreamLayout::out_id(b));
      if (job.handoff()) scatter(port, b, start, strips, 0, tail ? 4 : 1);
      else {
        for (unsigned p = 0; p < nc / 16; ++p)
          port.span<true>(output, result(b, nc) + p * strips * 36,
                          (first_col / 16 + col / 16 + p) * (job.rows() / 8) + start, strips);
      }
      if (b) {
        BfpPort::wait(StreamLayout::out_id(b - 1));
        stored.publish(b);
      }
    });
    for (const auto& signal : finished) signal.wait(epoch);
    port.drain();
    port.select(0);
  }

  void residual(DeviceIO& io, unsigned a, unsigned b, unsigned out, unsigned chunks, unsigned index, unsigned channels) {
    SramSpace space(io);
    BfpShard lhs(space, a), rhs(space, b), dst(space, out);
    const ResidualLayout layout(chunks * 128 / channels, channels);
    const auto n = layout.teams ? layout.owned(index) : lhs.owned(space, index, chunks);
    if (!n) {
      issue_prefetch(io);
      return;
    }
    // Dispatch on the existing TRISCs without disturbing an in-flight
    // filter in the alternate scratch bank. A null shape selects add.
    shape = nullptr;
    addition = {lhs.local(space, index), rhs.local(space, index), dst.local(space, index), n};
    const unsigned epoch = issued.value + 1;
    issued.publish(epoch);
    issue_prefetch(io);
    for (const auto& signal : finished) signal.wait(epoch);
  }
  void head(DeviceIO& io, grid::Grid& grid, unsigned input, unsigned mean, unsigned weights, unsigned bias,
            unsigned output, unsigned pixels, unsigned batch, unsigned channels, unsigned classes, unsigned workers) {
    SramSpace space(io);
    BfpPort port(space, 0);
    port.select(0);
    bfp_head(port, io, grid, inputs, input, mean, weights, bias, output, pixels, batch, channels, classes, workers);
  }
};
}  // namespace sonic::blackhole
