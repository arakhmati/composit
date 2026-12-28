#pragma once

// Shared by the host planner and the freestanding decoder. These integer
// rates define a ranking model, not a clock or a TTSim timing measurement.
namespace sonic::blackhole {
struct Rates {
  unsigned mma_cycles = 16, scalar_cycles = 1;
  unsigned dram_bytes_per_cycle = 48;  // Per bank.
  unsigned noc_bytes_per_cycle = 32;   // Per endpoint.
  unsigned ethernet_bytes_per_cycle = 20;  // Per directed link.
  unsigned sync_cycles = 32, ack_cycles = 128;
  unsigned firmware_percent = 100;  // Zero restores bandwidth/issue scoring.
  unsigned fidelity_phases = 4;  // MVMULs per tile. mma_cycles already covers the whole tile.
};

using Count = unsigned long long;
constexpr Count round_up_div(Count n, Count d) { return n / d + (n % d != 0); }
constexpr Count plus(Count a, Count b) { return a > ~0ull - b ? ~0ull : a + b; }
constexpr Count times(Count a, Count b) { return b && a > ~0ull / b ? ~0ull : a * b; }

struct Cost {
  Count mma{}, max_mma_per_core{}, dram_read_bytes{}, dram_write_bytes{}, busiest_bank_bytes{};
  Count noc_bytes{}, busiest_noc_bytes{}, scalar_ops{}, sync_events{};
  Count payload_bytes{}, wire_bytes{}, commands{}, acknowledgments{}, busiest_link_bytes{};
  Count compute_cycles{}, dram_cycles{}, noc_cycles{}, ethernet_cycles{}, sync_cycles{}, estimated_cycles{};

  Count firmware_cycles{};

  static constexpr Count firmware_cost(Count base, Rates rates) {
    return plus(times(base / 100, rates.firmware_percent),
                round_up_div((base % 100) * rates.firmware_percent, 100));
  }

  // Model the slowest concurrent resource in a kernel. Firmware completes
  // link exchanges and synchronization separately from the local kernel.
  constexpr void score(Rates rates, Count issue_floor = 0, Count firmware_base = 0) {
    const Count tile_cycles = issue_floor > rates.mma_cycles ? issue_floor : rates.mma_cycles;
    compute_cycles = plus(times(max_mma_per_core, tile_cycles), times(scalar_ops, rates.scalar_cycles));
    dram_cycles = round_up_div(busiest_bank_bytes, rates.dram_bytes_per_cycle);
    noc_cycles = round_up_div(busiest_noc_bytes, rates.noc_bytes_per_cycle);
    ethernet_cycles = round_up_div(busiest_link_bytes, rates.ethernet_bytes_per_cycle);
    sync_cycles = plus(times(sync_events, rates.sync_cycles), times(acknowledgments, rates.ack_cycles));
    auto local = compute_cycles > dram_cycles ? compute_cycles : dram_cycles;
    firmware_cycles = firmware_cost(firmware_base, rates);
    estimated_cycles = plus(plus(local > noc_cycles ? local : noc_cycles, ethernet_cycles),
                            plus(sync_cycles, firmware_cycles));
  }
};
}  // namespace sonic::blackhole
