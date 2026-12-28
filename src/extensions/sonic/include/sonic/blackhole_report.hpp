#pragma once

#include "blackhole_roofline.hpp"
#include <sstream>

namespace sonic::blackhole {
// The host exports already evaluated plan fields. No model or search code
// is needed by the device image or by Python at inference time.
inline void write_cost(std::ostringstream& out, const Cost& cost) {
  out << "\"mma\":" << cost.mma
      << ",\"max_mma_per_core\":" << cost.max_mma_per_core
      << ",\"dram_read_bytes\":" << cost.dram_read_bytes
      << ",\"dram_write_bytes\":" << cost.dram_write_bytes
      << ",\"busiest_bank_bytes\":" << cost.busiest_bank_bytes
      << ",\"noc_bytes\":" << cost.noc_bytes
      << ",\"busiest_noc_bytes\":" << cost.busiest_noc_bytes
      << ",\"scalar_ops\":" << cost.scalar_ops
      << ",\"sync_events\":" << cost.sync_events
      << ",\"payload_bytes\":" << cost.payload_bytes
      << ",\"wire_bytes\":" << cost.wire_bytes
      << ",\"commands\":" << cost.commands
      << ",\"acknowledgments\":" << cost.acknowledgments
      << ",\"busiest_link_bytes\":" << cost.busiest_link_bytes
      << ",\"compute_cycles\":" << cost.compute_cycles
      << ",\"dram_cycles\":" << cost.dram_cycles
      << ",\"noc_cycles\":" << cost.noc_cycles
      << ",\"ethernet_cycles\":" << cost.ethernet_cycles
      << ",\"sync_cycles\":" << cost.sync_cycles
      << ",\"firmware_cycles\":" << cost.firmware_cycles
      << ",\"estimated_cycles\":" << cost.estimated_cycles;
}

inline void write_issue_roofline(std::ostringstream& out, const IssueRoofline& peak) {
  out << "{\"cores\":" << peak.cores
      << ",\"matrix_cycles\":" << peak.matrix_cycles
      << ",\"placed_matrix_cycles\":" << peak.placed_matrix_cycles
      << ",\"busiest_matrix_cycles\":" << peak.busiest_matrix_cycles
      << ",\"dram_cycles\":" << peak.dram_cycles
      << ",\"noc_cycles\":" << peak.noc_cycles;
  if (peak.noc0_cycles || peak.noc1_cycles)
    out << ",\"noc0_cycles\":" << peak.noc0_cycles << ",\"noc1_cycles\":" << peak.noc1_cycles
        << ",\"independent_noc_cycles\":" << std::max(peak.noc0_cycles, peak.noc1_cycles);
  out << ",\"cycles\":" << peak.cycles()
      << ",\"with_noc_cycles\":" << peak.with_noc() << "}";
}

inline void write_roofline(std::ostringstream& out, const Roofline& roof) {
  out << ",\"issue_roofline\":";
  write_issue_roofline(out, roof.issue);
  out << ",\"roofline\":{\"tile_flops\":" << roof.tile_flops
      << ",\"system_compute_cycles\":" << roof.system_compute_cycles
      << ",\"system_dram_cycles\":" << roof.system_dram_cycles
      << ",\"system_noc_fed_cycles\":" << roof.system_noc_fed_cycles
      << ",\"system_cycles\":" << roof.system_cycles()
      << ",\"active_cycles\":" << roof.active_cycles
      << ",\"placed_cycles\":" << roof.placed_cycles
      << ",\"with_hotspots_cycles\":" << roof.hotspot_cycles
      << ",\"with_scalar_cycles\":" << roof.scalar_cycles
      << ",\"with_noc_cycles\":" << roof.noc_cycles << "}";
}
}  // namespace sonic::blackhole
