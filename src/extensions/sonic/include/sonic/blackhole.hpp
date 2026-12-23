#pragma once

#include "arena.hpp"
#include "blackhole_report.hpp"

#include <array>
#include <cstdint>

namespace sonic::blackhole {

// One Tensix tile. The low 4 KiB contain the BRISC program and completion
// word. All data transfers are whole 64-byte cache lines, including edges.
constexpr std::size_t boot = 4096;
constexpr std::size_t l1_capacity = 1536 * 1024;
constexpr std::size_t a_bytes = 8 * 16 * sizeof(float);
constexpr std::size_t b_bytes = 16 * 16 * sizeof(float);
constexpr std::size_t c_bytes = a_bytes;
constexpr std::size_t dram_base = 0x10000;
constexpr std::size_t dram_capacity = 0xff000000 - dram_base;

struct symbol {
  const char* name;
  std::uint64_t value;
};

constexpr auto noc0(unsigned bank) {
  return (17 + bank / 4) | ((12 + 3 * (bank % 4)) << 6);
}

// A panel holds all K blocks of an A block-row or a B block-column.
// The original policy minimizes DRAM bytes then SRAM use. Tuning also
// accounts for transfer count, so it can favor fewer, longer bursts.
template <std::size_t M, std::size_t K, std::size_t N, std::size_t Limit, bool Reuse,
          bool Tune = false, Rates rates = {}>
struct gemm {
  static_assert(M && K && N);
  static constexpr auto rows = (M - 1) / 8 + 1;
  static constexpr auto depth = (K - 1) / 16 + 1;
  static constexpr auto cols = (N - 1) / 16 + 1;
  static constexpr auto budget = std::min(Limit, l1_capacity);
  static_assert(rows <= dram_capacity / a_bytes / depth &&
                cols <= dram_capacity / b_bytes / depth &&
                rows <= dram_capacity / c_bytes / cols, "Blackhole tensor exceeds one DRAM bank");

  // Once the last MVMUL has drained, the packer can overwrite a streamed
  // tile. A cached panel must remain intact until the next outer iteration.
  static consteval auto allocate(std::size_t tiles_a, std::size_t tiles_b) {
    return arena::detail::try_plan<budget>(
        std::array{arena::node{a_bytes * std::max(tiles_a, 1uz), tiles_a ? 2u : 1u},
                   arena::node{b_bytes * std::max(tiles_b, 1uz), tiles_b ? 2u : 1u},
                   arena::node{c_bytes, 2}},
        boot, Reuse);
  }

  struct schedule {
    const char* name;
    bool b_outer;
    std::size_t panel_bytes, inner_bytes;
    arena::layout<3> storage;
    Cost cost;
    std::size_t a_read_bytes, b_read_bytes, requests;
  };

  static constexpr Count burst_bytes = 16384;

  // blackhole_gemm.S uses one blocking NoC command buffer and drains the
  // matrix unit at every K step. Charge the extra time needed to serialize
  // the transfers and compute, keeping the resource floors unchanged.
  static consteval Count firmware(const Cost& cost, Count outer, Count panel, Count inner) {
    const auto peak = std::max(round_up_div(cost.busiest_bank_bytes, rates.dram_bytes_per_cycle),
                               round_up_div(cost.noc_bytes, rates.noc_bytes_per_cycle));
    const auto payload = round_up_div(cost.noc_bytes, std::min(rates.dram_bytes_per_cycle, rates.noc_bytes_per_cycle));
    // compute + payload - max(compute, peak), without overflowing the sum.
    const auto serialized = payload - peak + std::min(peak, times(cost.mma, rates.mma_cycles));

    // bh_transfer issues about 20 instructions. Budget 12 cycles of NoC
    // startup and 80 for DRAM, with the first status read overlapping.
    // Scale the excess with sync_cycles so zero still removes command costs.
    constexpr Count excess = 20 + 12 + 80 - 1 - Rates{}.sync_cycles;
    constexpr auto command = round_up_div(excess * rates.sync_cycles, Rates{}.sync_cycles);

    // bh_prefetch loads the L1 pointer, steps two pointers and loops for
    // each full burst. A partial burst needs only the final DRAM advance.
    auto prefetch = [](Count bytes) -> Count {
      const auto full = bytes / burst_bytes;
      return (bytes != 0) + (full != 0) + 5 * full + 2 * (bytes % burst_bytes != 0);
    };
    // bh_matmul issues 15 fixed instructions and one per MVMUL phase.
    // Keep the calibrated overhead for the pointer loop and blocking
    // wait. Matrix execution itself is already charged in mma_cycles.
    const auto control = 80 + outer * (6 + prefetch(panel)) + prefetch(inner) +
                         21 * rows * cols + (18 + rates.fidelity_phases) * cost.mma;
    return plus(serialized, plus(times(command, cost.sync_events), times(control, rates.scalar_cycles)));
  }

  // bh_prefetch splits each panel into bursts of up to 16 KiB. An uncached
  // operand instead needs a blocking read for every (possibly padded) MMA.
  static consteval schedule candidate(const char* name, bool b_outer, std::size_t tiles_a, std::size_t tiles_b) {
    constexpr auto mma = rows * cols * depth;
    const auto a = tiles_a * a_bytes, b = tiles_b * b_bytes;
    const auto reads_a = (tiles_a ? rows * depth : mma) * a_bytes;
    const auto reads_b = (tiles_b ? cols * depth : mma) * b_bytes;
    auto bursts = [](std::size_t bytes) { return round_up_div(bytes, burst_bytes); };
    const auto requests = (a ? bursts(a) * (b_outer ? 1 : rows) : mma) +
                          (b ? bursts(b) * (b_outer ? cols : 1) : mma);
    Cost cost{};
    cost.mma = cost.max_mma_per_core = mma;
    cost.dram_read_bytes = reads_a + reads_b;
    cost.dram_write_bytes = rows * cols * c_bytes;
    cost.busiest_bank_bytes = std::max({reads_a, reads_b, rows * cols * c_bytes});
    cost.noc_bytes = cost.busiest_noc_bytes = cost.dram_read_bytes + cost.dram_write_bytes;
    cost.sync_events = requests + rows * cols;
    const auto panel = b_outer ? b : a, inner = b_outer ? a : b;
    cost.score(rates, 0, firmware(cost, b_outer ? cols : rows, panel, inner));
    return {name, b_outer, panel, inner, allocate(tiles_a, tiles_b), cost, reads_a, reads_b, requests};
  }

  static constexpr std::array options{
      candidate("stream", false, 0, 0),
      candidate("panel_a", false, depth, 0),
      candidate("panel_b", true, 0, depth),
      candidate("panel_a_cache_b", false, depth, depth * cols),
      candidate("panel_b_cache_a", true, depth * rows, depth),
  };

  static consteval schedule select(bool tune) {
    auto key = [=](const schedule& s) {
      return std::array<std::uint64_t, 3>{tune ? s.cost.estimated_cycles : 0, s.cost.dram_read_bytes,
                                         s.storage.required_bytes};
    };
    auto best = options[0];
    for (const auto& s : options)
      if (s.storage.fits && (!best.storage.fits || key(s) < key(best))) best = s;
    return best;
  }

  static constexpr auto baseline = select(false);
  static constexpr auto plan = Tune ? select(true) : baseline;
  static constexpr auto roofline = [] consteval {
    Roofline roof;
    // The compact entry point dispatches a single worker on one chip.
    roof.add(plan.cost, 1, 1, rates);
    roof.aggregate(plan.cost, 1, 1, 120, rates);
    return roof;
  }();
  static constexpr auto memory = plan.storage;
  static_assert(memory.fits, "SONIC_MEMORY_BUDGET_EXCEEDED");

  // Only the compile host inspects these counters. The firmware consumes the
  // selected offsets and panel dimensions in symbols, with no search code.
  static std::string report() {
    std::ostringstream out;
    out << "{\"selected\":\"" << plan.name << "\",\"baseline_cycles\":" << baseline.cost.estimated_cycles
        << ",\"dram_reads\":" << plan.requests << ",\"dram_writes\":" << rows * cols
        << ",\"dram_read_bytes_per_bank\":[" << plan.a_read_bytes << ',' << plan.b_read_bytes << ",0,0,0,0,0,0]"
        << ",\"dram_write_bytes_per_bank\":[0,0," << plan.cost.dram_write_bytes << ",0,0,0,0,0],";
    write_cost(out, plan.cost);
    write_roofline(out, roofline);
    out << ",\"candidates\":[";
    bool first = true;
    for (const auto& s : options) {
      if (!s.storage.fits) continue;
      if (!first) out << ',';
      first = false;
      out << "{\"name\":\"" << s.name << "\",\"l1_bytes\":" << s.storage.required_bytes
          << ",\"dram_reads\":" << s.requests << ",\"dram_read_bytes\":" << s.cost.dram_read_bytes
          << ",\"firmware_cycles\":" << s.cost.firmware_cycles
          << ",\"estimated_cycles\":" << s.cost.estimated_cycles << '}';
    }
    out << "],\"operations\":[{\"index\":2,\"method\":\"projection\",\"workers\":1,\"chips\":1,";
    write_cost(out, plan.cost);
    out << "}]}";
    return out.str();
  }

  // K is the innermost tile dimension for both inputs. Each tensor gets
  // a separate bank. C follows the traversal order for sequential stores.
  static constexpr symbol symbols[] = {
      {"M_TILES", rows}, {"K_TILES", depth}, {"N_TILES", cols},
      {"L1_BYTES", memory.required_bytes}, {"DONE", boot - 4},
      {"A_L1", boot + memory.offsets[0]}, {"B_L1", boot + memory.offsets[1]},
      {"C_L1", boot + memory.offsets[2]}, {"PANEL_BYTES", plan.panel_bytes},
      {"INNER_BYTES", plan.inner_bytes}, {"DRAM_READ_BYTES", plan.cost.dram_read_bytes},
      {"DRAM_WRITE_BYTES", plan.cost.dram_write_bytes},
      {"B_OUTER", plan.b_outer}, {"OUTER_TILES", plan.b_outer ? cols : rows},
      {"INNER_TILES", plan.b_outer ? rows : cols}, {"OUTER_STEP", plan.b_outer ? b_bytes : a_bytes},
      {"INNER_STEP", plan.b_outer ? a_bytes : b_bytes}, {"C_STEP", c_bytes},
      {"DRAM_BASE", dram_base}, {"A_BANK", 0}, {"B_BANK", 1}, {"C_BANK", 2},
      {"A_NOC", noc0(0)}, {"B_NOC", noc0(1)}, {"C_NOC", noc0(2)},
      {nullptr, 0}};
};

}  // namespace sonic::blackhole
