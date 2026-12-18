#pragma once

#include "blackhole_cost.hpp"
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
      << ",\"estimated_cycles\":" << cost.estimated_cycles;
}
}  // namespace sonic::blackhole
