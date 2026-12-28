#pragma once

#include "blackhole_bfp_halo.hpp"
#include "blackhole_bfp_order.hpp"
#include "blackhole_estimate.hpp"
#include "blackhole_roofline.hpp"
#include <ostream>

namespace sonic::blackhole::folded_noc {

// Payload per delivery. A multicast contributes one copy per receiver,
// including the barrier release. A read from the local NoC endpoint also
// counts once. Packet headers, acknowledgments and route hops are excluded.
inline constexpr Count barrier = 2 * (folded_workers - 1) * sizeof(unsigned);
inline constexpr unsigned chunk = 144;  // 8x16 BFP8_B, with exponent prefix.

struct Bytes {
  Count dram{}, filters{}, biases{}, activations{}, assembly{}, gathers{}, outputs{}, sync{};

  Count noc1{}, multicast{}, copies_saved{};

  // All stream replicas use NoC1 except a direct residual prefetch.
  // Even-numbered workers use NoC0 for those independent reads.
  constexpr void replica(Count bytes, Count on_noc0 = 0) {
    filters += bytes;
    noc1 += bytes - on_noc0;
  }

  // Count one leading SRAM read and one injected multicast per
  // non-singleton interval, and one delivered copy per worker.
  constexpr void broadcast_filter(unsigned teams, Count bytes) {
    const FilterColumns<folded_workers> columns(teams);
    replica(folded_workers * bytes);
    const auto peers = folded_workers - columns.senders;
    multicast += peers * bytes;
    copies_saved += (peers - columns.broadcasts) * bytes;
  }

  constexpr Count total() const {
    return dram + filters + biases + activations + assembly + gathers + outputs + sync;
  }

  constexpr void add(const Bytes& b, Count copies = 1) {
    dram += copies * b.dram;
    filters += copies * b.filters;
    biases += copies * b.biases;
    activations += copies * b.activations;
    assembly += copies * b.assembly;
    gathers += copies * b.gathers;
    outputs += copies * b.outputs;
    sync += copies * b.sync;
    noc1 += copies * b.noc1;
    multicast += copies * b.multicast;
    copies_saved += copies * b.copies_saved;
  }

  void report(std::ostream& out) const {
    out << ",\"warm_noc_bytes\":" << total()
        << ",\"warm_noc0_bytes\":" << total() - noc1 << ",\"warm_noc1_bytes\":" << noc1
        << ",\"warm_noc1_injected_bytes\":" << noc1 - copies_saved
        << ",\"warm_noc1_multicast_bytes\":" << multicast
        << ",\"warm_noc\":{\"dram\":" << dram << ",\"filters\":" << filters
        << ",\"biases\":" << biases << ",\"activations\":" << activations
        << ",\"assembly\":" << assembly << ",\"gathers\":" << gathers
        << ",\"outputs\":" << outputs << ",\"sync\":" << sync << "}";
  }
};

// Each image pass runs the paired stem in one wave. A cut between
// consecutive images needs neither RGB nor max-pooling halo traffic.
constexpr void stem(Bytes& first, Bytes& pool, unsigned images) {
  using R = RgbStem;
  constexpr unsigned side = R::stem_width;
  first.dram = images * R::max_width * R::max_width * 3 * R::planar_sample_bytes;
  first.filters = folded_workers * R::pooled_load_bytes;
  first.biases = folded_workers * R::pooled_param_bytes;
  first.sync = 2 * barrier;
  pool.outputs = images * (side / 2) * (side / 2) * R::channels * R::pool_sample_bytes;
  pool.sync = barrier;
  for (unsigned i = 1; i < folded_workers; ++i) {
    if (R::range(images * side, i, folded_workers).first % side == 0) continue;
    first.assembly += (3 + R::tail_rows) * 3 * R::max_width * R::planar_sample_bytes;
    pool.assembly += (side + 1) * R::channels * R::pool_sample_bytes;
  }
}

struct Stream {
  unsigned batch, h, w, channels, oh, kh, sh, width, columns, teams;
  bool planar;
  constexpr unsigned rows() const { return batch * oh * oh; }

  constexpr Bytes traffic() const {
    Bytes b;
    const unsigned waves = folded_waves(batch, kh, sh, channels, width, teams);
    const unsigned pixels = rows() / waves;
    const BfpHalo window(*this, folded_workers);
    if (!ResidualLayout(rows(), width * teams).teams)
      b.outputs = Count(rows()) * width * teams / 128 * chunk;
    b.sync = waves * barrier;  // Wave boundaries and final producer barrier.
    if (kh == 3) {
      // Write one left pad locally per non-padding row. All remaining
      // elements, including complete zero rows, arrive over the NoC.
      b.assembly = ((window.panels * window.lines + 2) * window.pitch - window.panels * batch * h) * 32;
      b.sync += barrier;  // The expanded stripes arrive before the halo barrier.
    } else {
      if (sh == 2) {
        const ResidualLayout source(batch * h * w, channels);
        if (source.teams) b.assembly = window.sample_bytes(source);
        else for (unsigned i = 0; i * window.shard < window.panels * window.panel; ++i)
          b.assembly += (window.source_end(i) - window.source_begin(i)) * chunk;
        b.sync += barrier;
      }
      // Both readers partition the same input. Multiple output-column
      // blocks within a team reuse one activation gather.
      if (sh != 1 || ResidualLayout(rows(), channels).teams != 1)
        b.activations = Count(rows()) * channels / 128 * teams * (planar ? 256 : chunk);
    }
    for (unsigned index = 0; index < folded_workers; ++index) {
      const ChannelTeam team(index, folded_workers, teams);
      const unsigned count = team.end - team.first;
      const unsigned step = folded_strip_step(pixels, kh, sh, channels, count, width * teams);
      const auto range = RgbStem::range(pixels / (8 * step), index - team.first, count);
      if (range.first == range.last) continue;
      b.biases += waves * (width / columns) * (columns + 16);
      if (kh != 3) continue;
      for (unsigned wave = 0; wave < waves; ++wave) {
        const unsigned first = wave * (pixels / 8) + range.first * step;
        const unsigned last = wave * (pixels / 8) + range.last * step;
        if (window.reuse_rows()) {
          b.gathers += window.length(first * 8, (last - first) * 8) * window.panels * 32;
          continue;
        }
        for (unsigned start = first; start < last;) {
          unsigned n = std::min(step == 7 ? 7u : 8u, last - start);
          // Match ConvStream::blocks. The only block in a job can
          // occupy both banks. Otherwise retain the next input slot.
          const unsigned bank = window.shard * 32 > BfpHalo::capacity ? 30 * 1024 : 36 * 1024;
          const unsigned limit = bank * 2 / channels;
          unsigned span = window.length(start * 8, n * 8);
          if (start != first || n < last - first || span > 2 * limit)
            while (span > limit) span = window.length(start * 8, --n * 8);
          b.gathers += span * window.panels * 32;
          start += n;
        }
      }
    }
    return b;
  }
};

// The producer pads and scatters its rounded output straight to the
// consumer's BF16 halo. Its ordinary completion barrier covers both.
constexpr void handoff(Bytes& producer, Bytes& consumer) {
  producer.outputs = 0;
  producer.assembly += consumer.assembly;
  consumer.assembly = 0;
  consumer.sync -= barrier;
}

template <int Size>
struct Traffic {
  Bytes warm{}, operations[Size]{};
  Count prepare[Size]{};
  Count max_mvmul[Size]{}, placed{}, busiest{}, mvmul{};

  // The average uses LoFi in an otherwise HiFi2 graph. Use its actual
  // instruction count and worker partition in the issue bound.
  constexpr void issue(IssueRoofline& r, Count noc_bytes, Rates rates) const {
    r.matrix_cycles = round_up_div(mvmul, r.cores);
    r.placed_matrix_cycles = placed;
    r.busiest_matrix_cycles = busiest;
    // Preserve the shared endpoint budget. Also report the independent
    // fabric limit at the same rate per endpoint. Preparation uses NoC0.
    const Count rate = r.cores * rates.noc_bytes_per_cycle;
    r.noc_cycles = round_up_div(noc_bytes, rate);
    r.noc0_cycles = round_up_div(noc_bytes - warm.noc1, rate);
    r.noc1_cycles = round_up_div(warm.noc1, rate);
  }
};

template <class Plan>
consteval auto count(const Plan& p, const Estimate* ops) {
  Traffic<Plan::size> result;
  Bytes pass[Plan::size]{};
  const auto filters = folded_filters(p);
  const unsigned tiles = folded_tiles_per_pass(p.batch_tiles);
  const unsigned images = tiles * Plan::Batch::layout.width;
  const unsigned passes = p.batch_tiles / tiles;
  int previous = -1;
  for (int i = 0; i < Plan::size; ++i) {
    if (p.skip[i]) continue;
    const auto& a = p.actions[i];
    auto& b = pass[i];
    const unsigned phases = a.spatial_mean_tile ? 1 : 2;
    const Count instructions = ops[i].mma * phases;
    result.mvmul += instructions;
    result.placed += round_up_div(instructions, a.workers);
    Count peak = ops[i].max_mma_per_core * phases;
    // Allocate initial reads to the consumers charged by the search.
    // Only the stem reads mutable data. Give it the preload barrier.
    result.prepare[i] = ops[i].dram_read_bytes;
    if (RgbStem::selected(p, i)) {
      stem(b, pass[i + 1], images);
      // The stem and mean distribute tasks jointly across both tiles.
      const auto rows = images * RgbStem::stem_width;
      peak = round_up_div(rows, a.workers) * (instructions / rows);
      result.prepare[i] += barrier;
      result.prepare[i] -= passes * b.dram;
    } else if (a.stream) {
      const auto& k = p.kernel(i);
      const auto& src = p.nodes[a.args[0]];
      b = Stream{images, unsigned(src.dim(1)), unsigned(src.dim(2)), unsigned(p.width(a.args[0])),
                 unsigned(k.dim(1)), unsigned(k.kh), unsigned(k.sh), unsigned(p.width(i) / a.channel_teams),
                 p.actions[a.args[1]].bfp_columns, a.channel_teams, src.kind == Op::pool}.traffic();
      if (folded_prepared(images, k.kh)) {
        if (BfpHalo::direct(src.dim(2), p.width(a.args[0])) && k.sh == 1) {
          b.assembly = src.dim(2) == 56 ? BfpHalo::Stripe<56>::payload() : BfpHalo::Stripe<28>::payload();
          b.gathers = 0;
        }
        handoff(pass[a.args[0]], b);
      }
      // A grouped producer fetches one seed per group. The consumer
      // reads the other members' stripes after the producer barrier.
      const Count replicas = Count(a.workers) * a.replica_bytes;
      const auto group = StreamLayout::replica_group(a.workers, a.channel_teams, a.replica_bytes);
      if (filters.op[i].direct) {
        pass[previous].replica(replicas, Count((a.workers + 1) / 2) * a.replica_bytes);
      } else if (filters.op[i].prefetched &&
                 FilterColumns<folded_workers>::selected(a.channel_teams, a.replica_bytes)) {
        pass[previous].broadcast_filter(a.channel_teams, a.replica_bytes);
      } else if (filters.op[i].prefetched &&
                 FilterColumns<folded_workers>::push(a.channel_teams, a.replica_bytes)) {
        pass[previous].replica(replicas);
      } else if (filters.op[i].prefetched) {
        pass[previous].replica(replicas / group);
        b.replica(replicas - replicas / group);
      } else {
        b.replica(replicas);
        if (group > 1) b.sync += barrier;
      }
    } else if (a.local_residual) {
      if (p.barrier_after(i)) b.sync = barrier;
    } else if (a.spatial_mean_tile) {
      const auto tasks = p.volumes[i] * tiles / 128;
      peak = round_up_div(tasks, a.workers) * (instructions / tasks);
      const auto means = tasks * chunk;
      b.activations = p.volumes[a.args[0]] * tiles / 128 * chunk;
      b.outputs = means;
      b.sync = barrier;
      // The head loads each padded BF16 weight panel and unpadded
      // bias once, then reuses them across every group of eight images.
      auto& fc = pass[i + 1];
      fc.filters = p.input_bytes(p.actions[i + 1].args[1]);
      fc.biases = p.input_bytes(p.actions[i + 2].args[1]);
      fc.activations = round_up_div(p.width(i + 1), 16) * means;
      fc.dram = images * p.width(i + 1) * 2;
      fc.sync = barrier;
    }
    result.max_mvmul[i] = peak;
    result.busiest += peak;
    previous = i;
  }
  for (int i = 0; i < Plan::size; ++i) {
    if (p.skip[i]) continue;
    result.operations[i].add(pass[i], passes);
    result.warm.add(result.operations[i]);
  }
  return result;
}
}  // namespace sonic::blackhole::folded_noc
