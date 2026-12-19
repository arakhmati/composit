#pragma once

#include "blackhole_cost.hpp"
#include <algorithm>

namespace sonic::blackhole {

// Ideal matrix and DRAM limits for the work in the selected schedule.
// Count a multiply-add as two FLOPs, including padded tile elements.
struct Roofline {
  Count tile_flops{}, system_compute_cycles{}, system_dram_cycles{}, system_noc_fed_cycles{}, active_cycles{};
  Count placed_cycles{}, hotspot_cycles{}, scalar_cycles{}, noc_cycles{};

  static constexpr Count compute(const Cost& op, Count lanes, Rates r) {
    // Divide before multiplying to handle large rate overrides.
    return plus(times(op.mma / lanes, r.mma_cycles), round_up_div((op.mma % lanes) * r.mma_cycles, lanes));
  }

  static constexpr Count dram(const Cost& op, Count chips, Rates r) {
    return round_up_div(plus(op.dram_read_bytes, op.dram_write_bytes), 8 * chips * r.dram_bytes_per_cycle);
  }

  constexpr Count system_cycles() const { return std::max(system_compute_cycles, system_dram_cycles); }

  // Aggregate floors allow all operations to overlap and balance perfectly.
  constexpr void aggregate(const Cost& total, unsigned chips, unsigned active, unsigned cores, Rates r,
                           Count port1 = 0) {
    tile_flops = times(total.mma, 2 * 8 * 16 * 16);
    system_compute_cycles = compute(total, chips * cores, r);
    system_dram_cycles = dram(total, chips, r);
    active_cycles = std::max(compute(total, active * cores, r), dram(total, active, r));
    // A second NoC endpoint can share the load, but both endpoints
    // still draw on the same DRAM bank bandwidth.
    const auto port0 = plus(total.dram_read_bytes, total.dram_write_bytes) - port1;
    const auto noc = round_up_div(std::max(port0, port1), 8ull * chips * r.noc_bytes_per_cycle);
    system_noc_fed_cycles = std::max(system_cycles(), noc);
  }

  // Preserve operation order, then restore hot workers/banks, scalar work
  // and NoC in that order. Differences are incremental, not stall counters.
  constexpr void add(const Cost& op, unsigned chips, unsigned workers, Rates r) {
    placed_cycles = plus(placed_cycles, std::max(compute(op, chips * workers, r), dram(op, chips, r)));
    hotspot_cycles = plus(hotspot_cycles, std::max(times(op.max_mma_per_core, r.mma_cycles), op.dram_cycles));
    const auto local = std::max(op.compute_cycles, op.dram_cycles);
    scalar_cycles = plus(scalar_cycles, local);
    noc_cycles = plus(noc_cycles, std::max(local, op.noc_cycles));
  }
};
}  // namespace sonic::blackhole
