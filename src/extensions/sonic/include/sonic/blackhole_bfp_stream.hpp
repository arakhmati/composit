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
  struct Geometry {
    unsigned bias, relu, input, output, batch, h, w, channels, oh, ow, oc, kh, sh;
    unsigned block_columns, channel_teams, bfp_depth, planar;
    unsigned partial_tiles;
    BfpHalo window{*this, folded_workers};
    unsigned waves{folded_waves(batch, kh, sh, channels, oc / channel_teams, channel_teams)};
    constexpr unsigned rows() const { return batch * oh * ow; }
    constexpr unsigned pixels() const { return batch * h * w; }
    constexpr unsigned readers() const { return bfp_readers(kh, channels); }
    constexpr bool spatial() const { return kh == 3; }
    // Lend 24 KiB from each bank to the largest spatial halo. Deep
    // pointwise inputs still have both full 144 KiB banks.
    constexpr unsigned bank() const {
      return spatial() && window.shard * 32 > BfpHalo::capacity ? 30 * 1024 : bank_words;
    }
    constexpr bool sample() const { return kh == 1 && sh == 2; }

    // Prove that reducing a spatial block to one strip always
    // terminates. Horizontal and image seams can extend its span.
    consteval bool fits() const {
      if (!channels || (channels & (channels - 1)) || channels % 32 || bfp_depth % 32 ||
          partial_tiles % 2 || !block_columns || block_columns > 128 || rows() % (8 * waves)) return false;
      if ((sample() || spatial()) && !window.reciprocal_fits()) return false;
      if (sample() && (w != h || ow != oh || w != 2 * ow || !window.sample_fits(bank_words))) return false;
      if (!spatial()) {
        // Two stripe fragments per panel fit the 8-bit NoC counter.
        return channels / 16 / readers() <= 64 && channels / 16 * 8 * (planar ? 64 : 36) <= bank_words;
      }
      // Each worker owns at most one more eight-chunk stripe than
      // the average. Borrow bank zero until assembly has completed.
      const unsigned chunks = pixels() * channels / 128;
      if ((chunks + 8 * folded_workers - 1) / (8 * folded_workers) * 8 * 64 > bank() ||
          window.shard * 32 + 8 * bank() > 8 * bank_words + BfpHalo::capacity) return false;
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
  Signal sampled[4];
  bool reuse_halo;
  alignas(64) float partial[64 * 128 / 2];
  alignas(64) float alternate[folded_alternate_bytes / 4];
  float* arriving;
  const Geometry* shape;
  const DeviceIO* device;
  const float* filter;
  unsigned first, last, first_col, width;
  // Place the halo after the active pair of input banks. The spatial
  // expansion borrows bank zero until both halo readers have drained.
  alignas(64) float inputs[2 * bank_words + BfpHalo::capacity / 4];
  float* halo_data() { return inputs + 2 * shape->bank(); }
  alignas(64) float sums[2][8 * 8 * 36];
  alignas(64) float offsets[80];

  template <class Visit>
  void blocks(const Visit& visit) {
    unsigned block = 0;
    const auto& h = shape->window;
    for (unsigned start = first; start < last;) {
      unsigned n = Image::smaller(8, last - start), span = 0;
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
      for (unsigned col = 0; col < width; col += shape->block_columns)
        visit(block++, start, n, col, shape->block_columns, span);
      start += n;
    }
  }

  void expand() {
    const auto& s = *shape;
    SramSpace space(*device);
    BfpShard shard(space, s.input);
    auto* p = shard.local(space, device->core_index);
    unsigned n = shard.owned(space, device->core_index, s.pixels() * s.channels / 128);
    bh_halo_expand(p, inputs, n);
    expanded.publish(1);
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
    const unsigned readers = s.readers();
    if (lane >= readers && !s.spatial()) return;
    BfpPort port(space, 1 + lane);
    port.select(0);
    BfpShard input(space, s.input);
    if (s.spatial()) {
      if (lane) {
        if (reuse_halo) return;
        ready.wait(1);
        port.select(11);
        s.window.assemble(port, input, inputs, halo_data(), device->core_index, 1);
        sampled[0].publish(1);
        return;
      }
      ready.wait(2);
    } else if (s.sample()) ready.wait(1);
    unsigned slot = 0;
    blocks([&](unsigned, unsigned start, unsigned strips, unsigned col, unsigned, unsigned span) {
      if (col) return;
      const unsigned b = slot++;
      if (b >= 2) consumed.wait(b - 1);
      port.select(read_id(b, lane));
      auto* dst = inputs + (b % 2) * s.bank();
      if (s.spatial()) s.window.fetch<8>(port, halo_data(), dst, s.window.offset(start * 8), span, device->core_index);
      else if (s.sample())
        s.window.fetch<BfpHalo::chunk_words>(port, halo_data(), dst, start, strips, device->core_index, lane, readers);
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

  template <bool Math>
  void compute() {
    const auto& s = *shape;
    const unsigned tiles = s.channels / 16, taps = s.kh * s.kh, slice = s.bfp_depth / 16;
    if constexpr (!Math)
      if (s.spatial() && !reuse_halo) expand();
    unsigned slot = 0;
    blocks([&](unsigned b, unsigned start, unsigned strips, unsigned col, unsigned nc, unsigned pitch) {
      if constexpr (Math) {
        if (!b) fetched[0].wait(1);
        const bool single = bfp_reduction_step(s.kh, s.channels, s.partial_tiles) == 16;
        if (single && s.partial_tiles) bh_partial_math_k16(tiles * taps, nc, strips, slice, s.partial_tiles, partial);
        else if (single) bh_bfp_reduce_math_k16(tiles * taps, nc, strips, slice);
        else if (s.partial_tiles) bh_partial_math(tiles * taps, nc, strips, slice, s.partial_tiles, partial);
        else bh_bfp_reduce_math(tiles * taps, nc, strips, slice);
        DeviceIO::mma(tiles * taps * strips * (nc / 16));
        computed.publish(b + 1);
        packed.wait(b + 1);
      } else {
        auto* lhs = inputs + (slot % 2) * s.bank();
        const auto* rhs = filter + (col * tiles * taps / 4) * 17;
        if (!col) {
          for (unsigned lane = 0; lane < s.readers(); ++lane) {
            fetched[lane].wait(slot + 1);
            BfpPort::wait(read_id(slot, lane));
          }
        }
        if (!b && s.channel_teams == 1) BfpPort::wait(12);
        if (taps == 9) {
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
        } else if (s.planar) bh_bf16_dot_unpack(lhs, rhs, tiles, nc, strips, slice);
        else bh_bfp_dot_unpack(lhs, rhs, tiles, nc, strips, slice);
        if (col + nc == width) consumed.publish(++slot);
        computed.wait(b + 1);
        if (b >= 2) stored.wait(b - 1);
        if (!b) BfpPort::wait(bias_id);
        const float* bias = offsets + (col / nc) * ((nc + 16) / 4);
        if (s.partial_tiles) bh_partial_bias(sums[b % 2], bias, nc, s.relu, strips, partial);
        else bh_staged_bias(sums[b % 2], bias, nc, s.relu, strips, partial);
        packed.publish(b + 1);
      }
    });
  }

  template <unsigned Group, class IO>
  void prefetch(IO& io, grid::Grid& grid, unsigned source, float* dst, unsigned bytes, unsigned teams) {
    auto* noc = BfpPort::registers();
    noc[6] = 6u << 10;
    arriving = dst;
    replicate_filter<Group, true>(io, grid, source, dst, bytes, teams);
    noc[6] = 0;
  }

  // Collect the pieces of a single-team filter from the other nine
  // workers. Their fragments became visible at the previous barrier.
  template <class IO>
  void share_filter(IO& io, grid::Grid& grid, unsigned source, unsigned bytes) {
    auto* noc = BfpPort::registers();
    noc[6] = 12u << 10;
    replicate_filter<10, true, true>(io, grid, source, arriving, bytes);
    noc[6] = 0;
  }

  void launch() {
    issued.value = 0;
    for (auto& signal : finished) signal.value = 0;
    harts::start();
  }
  [[noreturn]] void worker(unsigned role) {
    for (unsigned epoch = 1;; ++epoch) {
      issued.wait(epoch);
      if (shape->sample() && !reuse_halo) {
        expanded.wait(1);
        shape->window.compact(inputs, halo_data(), device->core_index, role);
        sampled[role].publish(1);
      }
      if (role == 0) compute<false>();
      if (role == 1) compute<true>();
      if (role >= 2) gather(3 - role);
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
    reuse_halo = wave != 0;
    shape = &job;
    device = &io;
    filter = io.local_rhs;
    ChannelTeam team(worker, count, job.channel_teams);
    width = job.oc / job.channel_teams;
    first_col = team.id * width;
    const unsigned team_size = team.end - team.first;
    const unsigned rows = job.rows() / job.waves;
    const unsigned step = folded_strip_step(rows, job.kh, job.sh, job.channels, team_size);
    const auto range = Image::split(rows / (8 * step), worker - team.first, team_size);
    // Neighboring channel teams can gather opposite halves of the
    // same halo. The second wave still reuses the prepared banks.
    if (job.spatial() && job.waves == 2) wave ^= team.id & 1;
    first = wave * (rows / 8) + range.first * step;
    last = wave * (rows / 8) + range.last * step;
    if (job.spatial()) sampled[0].value = 0;
    if (job.sample())
      for (auto& signal : sampled) signal.value = 0;
    expanded.value = 0;
    // The preceding wave drained its stores. The halo lives above
    // both input banks and remains valid until the next convolution.
    ready.value = reuse_halo ? 2 : 0;
    for (auto& signal : fetched) signal.value = 0;
    consumed.value = 0;
    computed.value = 0;
    packed.value = 0;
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
      job.window.read_samples(port, BfpShard(space, job.input), inputs, worker);
      expanded.publish(1);
      job.window.compact(inputs, halo_data(), worker, 4);
      for (auto& signal : sampled) signal.wait(1);
      grid.barrier();
      ready.publish(1);
    } else if (!reuse_halo && job.spatial()) {
      expanded.wait(1);
      grid.barrier();
      ready.publish(1);
      job.window.assemble(port, BfpShard(space, job.input), inputs, halo_data(), worker, 0);
      sampled[0].wait(1);
      grid.barrier();
      ready.publish(2);
    }
    BfpShard output(space, job.output);
    blocks([&](unsigned b, unsigned start, unsigned strips, unsigned col, unsigned nc, unsigned) {
      packed.wait(b + 1);
      port.select(StreamLayout::out_id(b));
      for (unsigned p = 0; p < nc / 16; ++p)
        port.span<true>(output, sums[b % 2] + p * strips * 36, (first_col / 16 + col / 16 + p) * (job.rows() / 8) + start, strips);
      if (b) {
        BfpPort::wait(StreamLayout::out_id(b - 1));
        stored.publish(b);
      }
    });
    for (const auto& signal : finished) signal.wait(epoch);
    port.drain();
    port.select(0);
  }

  static void residual(DeviceIO& io, unsigned a, unsigned b, unsigned out, unsigned chunks, unsigned index, unsigned) {
    SramSpace space(io);
    BfpShard lhs(space, a), rhs(space, b), dst(space, out);
    unsigned n = lhs.owned(space, index, chunks);
    if (n) bh_residual_bfp8(lhs.local(space, index), rhs.local(space, index), dst.local(space, index), n);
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
