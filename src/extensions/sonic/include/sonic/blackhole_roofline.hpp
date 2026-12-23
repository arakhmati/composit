#pragma once

#include "blackhole_cost.hpp"
#include <algorithm>

namespace sonic::blackhole {

// The matrix pipe can issue one independent MVMUL per cycle. Keep this
// physical limit separate from the configurable cost of a complete tile.
// Include only scheduled chips. A warm session omits pinned input reads.
struct IssueRoofline {
  Count cores{}, matrix_cycles{}, placed_matrix_cycles{}, busiest_matrix_cycles{};
  Count dram_cycles{}, noc_cycles{};
  Count noc0_cycles{}, noc1_cycles{};
  constexpr void add(const Cost& op, Count lanes, Rates r) {
    const auto issues = times(op.mma, r.fidelity_phases);
    placed_matrix_cycles = plus(placed_matrix_cycles, round_up_div(issues, lanes));
    busiest_matrix_cycles = plus(busiest_matrix_cycles, times(op.max_mma_per_core, r.fidelity_phases));
  }
  constexpr void aggregate(const Cost& total, unsigned active, unsigned per_chip, Rates r, Count pinned = 0) {
    cores = Count(active) * per_chip;
    matrix_cycles = round_up_div(times(total.mma, r.fidelity_phases), cores);
    dram_cycles = round_up_div(plus(total.dram_read_bytes - pinned, total.dram_write_bytes),
                               8ull * active * r.dram_bytes_per_cycle);
    // Charge a transfer once at the endpoint. This ideal budget ignores
    // route length, sharing with other endpoints and synchronization.
    noc_cycles = round_up_div(total.noc_bytes - pinned, cores * r.noc_bytes_per_cycle);
  }
  constexpr Count cycles() const { return std::max(matrix_cycles, dram_cycles); }
  constexpr Count with_noc() const { return std::max(cycles(), noc_cycles); }
};

// Ideal matrix and DRAM limits for the work in the selected schedule.
// Count a multiply-add as two FLOPs, including padded tile elements.
struct Roofline {
  IssueRoofline issue{};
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
    issue.aggregate(total, active, cores, r);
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
    issue.add(op, Count(chips) * workers, r);
    placed_cycles = plus(placed_cycles, std::max(compute(op, chips * workers, r), dram(op, chips, r)));
    hotspot_cycles = plus(hotspot_cycles, std::max(times(op.max_mma_per_core, r.mma_cycles), op.dram_cycles));
    const auto local = std::max(op.compute_cycles, op.dram_cycles);
    scalar_cycles = plus(scalar_cycles, local);
    noc_cycles = plus(noc_cycles, std::max(local, op.noc_cycles));
  }
};
}  // namespace sonic::blackhole
