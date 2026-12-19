#pragma once

#include "blackhole_cost.hpp"
#include "blackhole_projection.hpp"

namespace sonic::blackhole {

// Per invocation on one chip. Expert routing, cache length and inter-chip
// transfers are independent of how a projection splits its output strips.
template <unsigned Capacity, unsigned Batch>
struct ProjectionPlan {
  unsigned k, n;
  bool resident;
  struct Schedule {
    unsigned workers;
    Cost single, batch;

    constexpr Count cycles() const { return plus(single.estimated_cycles, batch.estimated_cycles); }
    constexpr bool fits(const Schedule& limit) const {
      return single.estimated_cycles <= limit.single.estimated_cycles &&
             batch.estimated_cycles <= limit.batch.estimated_cycles;
    }
  } baseline, selected;

  consteval Cost cost(unsigned workers, unsigned lanes) const {
    constexpr unsigned banks = sizeof(dram_coords) / sizeof(unsigned);
    constexpr unsigned control = sizeof(typename Projection<Capacity>::Job) + 3 * sizeof(unsigned);
    const Count strips = n / 16, first = strips / workers, most = round_up_div(strips, workers);
    const Count weights = 16 * k * sizeof(float), output = 16 * lanes * sizeof(float);
    const Count input = resident ? 0 : k * lanes * sizeof(float);
    Cost c{};
    c.mma = strips * (k / 16);
    c.max_mma_per_core = most * (k / 16);
    c.dram_read_bytes = strips * weights;
    c.busiest_bank_bytes = c.dram_read_bytes / banks;

    // Controller owns floor(strips / workers). Other workers fetch the job
    // and any nonresident input, return their outputs and signal completion.
    // Two reset writes and one completion signal accompany each job.
    const Count exchange = (workers - 1) * (control + input) + (strips - first) * output;
    const Count controller = first * weights + exchange;
    const Count worker = workers > 1 ? most * (weights + output) + control + input : 0;
    c.noc_bytes = c.dram_read_bytes + exchange;
    c.busiest_noc_bytes = controller > worker ? controller : worker;
    // Every DRAM bank also sends its stripe through a single NoC endpoint.
    if (c.busiest_bank_bytes > c.busiest_noc_bytes) c.busiest_noc_bytes = c.busiest_bank_bytes;

    // Count blocking panel reads on the longest strip run, serial reset
    // writes, and one parallel round of job, input, output and completion.
    c.sync_events = most * weights / noc::max_transfer + 2 * (workers - 1);
    if (workers > 1)
      c.sync_events += 2 + round_up_div(input, noc::max_transfer) + round_up_div(most * output, noc::max_transfer);
#ifdef SONIC_RATES
    c.score(SONIC_RATES);
#else
    c.score({});
#endif
    return c;
  }

  consteval Schedule schedule(unsigned workers) const {
    return {workers, cost(workers, 1), cost(workers, Batch)};
  }

  // Choose one literal for both entry points. Never trade a single-row
  // regression for a packed-batch improvement, or vice versa.
  consteval ProjectionPlan(unsigned k, unsigned n, bool resident = false)
      : k(k), n(n), resident(resident), baseline(schedule(n / 16 < Capacity ? n / 16 : Capacity)), selected(baseline) {
#if SONIC_TUNE
    for (unsigned w = baseline.workers - 1; w; --w) {
      const auto trial = schedule(w);
      if (trial.fits(baseline) && trial.cycles() < selected.cycles()) selected = trial;
    }
#endif
  }

  // Resident consumers can only run on workers populated by the producer.
  // When the independent minima conflict, sweep producer widths once. At
  // width w the cheapest feasible consumer lies in the prefix [1, w].
  static consteval auto pair(unsigned k, unsigned n, unsigned resident_n) {
    struct Pair { ProjectionPlan producer, consumer; } result{{k, n}, {k, resident_n, true}};
    auto& [producer, consumer] = result;
    if (producer.baseline.workers < consumer.baseline.workers) __builtin_trap();
    if (producer.selected.workers >= consumer.selected.workers) return result;

    producer.selected = producer.baseline;
    consumer.selected = consumer.baseline;
    Schedule best{};
    for (unsigned w = 1; w <= producer.baseline.workers; ++w) {
      if (w <= consumer.baseline.workers) {
        const auto trial = consumer.schedule(w);
        if (trial.fits(consumer.baseline) && (!best.workers || trial.cycles() < best.cycles())) best = trial;
      }
      if (!best.workers) continue;
      const auto trial = producer.schedule(w);
      if (trial.fits(producer.baseline) &&
          plus(trial.cycles(), best.cycles()) < plus(producer.selected.cycles(), consumer.selected.cycles())) {
        producer.selected = trial;
        consumer.selected = best;
      }
    }
    return result;
  }
};

}  // namespace sonic::blackhole
