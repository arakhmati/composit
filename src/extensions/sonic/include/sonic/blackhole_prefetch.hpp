#pragma once

#include "blackhole_graph.hpp"
#include "blackhole_stem.hpp"
#include "blackhole_stream_layout.hpp"

namespace sonic::blackhole {

// Place frozen operands in a disjoint part of the shared arena. Existing
// stage-long inputs already have an exclusive allocation. Pack the smaller
// operands first to remove more per-operator transfer and barrier groups.
// Move the private replica tail up intact. Scratch, firmware and stack
// remain subject to the usual final link check.
template <class Plan>
consteval auto pin_inputs(Plan p) {
  if (p.stages != 1 || p.collective) return p;
  p.resident = true;
  unsigned tail = 0;
  std::array<int, Plan::size> candidates{};
  unsigned count = 0;
  for (int i = 0; i < Plan::size; ++i) {
    auto& a = p.actions[i];
    tail = std::max(tail, a.replica_bytes);
    if (!a.preload || p.nodes[i].weight_slot < 0) continue;
    if (a.load_before < 0) a.pinned = true;
    else candidates[count++] = i;
  }
  std::sort(candidates.begin(), candidates.begin() + count, [&](int a, int b) {
    return p.input_bytes(a) != p.input_bytes(b) ? p.input_bytes(a) < p.input_bytes(b) : a < b;
  });
  const auto workers = p.workers[0];
  auto high = (p.sram_bytes - tail) * workers;
  for (unsigned n = 0; n < count; ++n) {
    const auto i = candidates[n];
    auto& a = p.actions[i];
    // Preserve the parity of each page for the packed two-port upload.
    const auto align = p.packed_input[i] ? 2 * Plan::stripe : 64u;
    const auto start = high + ((a.address - high) & (align - 1));
    const auto end = start + arena::detail::align(p.input_bytes(i));
    if (end > ((Plan::capacity - tail) / Plan::stripe * Plan::stripe) * workers) continue;
    a.address = Plan::local + start;
    a.pinned = true;
    a.load_before = -1;
    high = end;
  }
  const auto round = workers * Plan::stripe;
  p.sram_bytes = (high + round - 1) / round * Plan::stripe + tail;
  return p;
}

// Schedule only the winning layout. The arena already holds every value
// at its point of use. Extend input lifetimes backwards into holes in that
// layout, without increasing the peak or moving an activation.
template <class Plan>
consteval auto prefetch_plan(Plan plan, std::size_t arena = 0) {
  // A pipeline can receive into the arena asynchronously. Its transfers
  // and rank-relative halos retain their original stage-local schedule.
  if (plan.stages != 1 || plan.collective) return plan;
  struct Range {
    unsigned begin, end;
    int last, first;
  };
  Range resident[Plan::size]{};
  unsigned count = 0, tail = 0;
  int next[Plan::size + 1]{};
  bool boundary[Plan::size]{};
  bool released = true;
  for (int i = 0; i < Plan::size; ++i) {
    if (plan.skip[i]) continue;
    // The shared arena tail is free after the preceding grid barrier.
    // A local residual only touches its own activation pages and Dst.
    // Start the next direct replica here if its source is already pinned
    // and every worker can retire its reads before the residual barrier.
    auto& a = plan.actions[i];
    if (released && a.local_residual && a.workers == plan.workers[0] && plan.barrier_after(i)) {
      int j = i + 1;
      while (j < Plan::size && plan.skip[j]) ++j;
      if (j < Plan::size) {
        const auto& b = plan.actions[j];
        if (b.stream && b.replica_bytes && b.workers == a.workers && b.args[1] >= 0 &&
            plan.actions[Plan::root(b.args[1])].pinned &&
            StreamLayout::replica_group(b.workers, b.channel_teams, b.replica_bytes) == 1)
          a.replica_for = j;
      }
    }
    boundary[i] = released;
    released = !plan.actions[i].defer_barrier && !RgbStem::pooled(plan, i);
  }
  int ready = Plan::size;
  for (int i = Plan::size - 1; i >= 0; --i) {
    const auto& a = plan.actions[i];
    tail = std::max(tail, a.replica_bytes);
    if (!a.preload && a.address >= Plan::local && plan.slots[i].bytes) {
      resident[count++] = {a.address, unsigned(a.address + plan.slots[i].bytes), int(plan.slots[i].last_use), i};
    } else if (a.preload && a.load_before < 0) {
      resident[count++] = {a.address, unsigned(a.address + plan.input_bytes(i)), Plan::size, 0};
    }
    // Never cross a deferred barrier or split a fused stem and pool.
    if (boundary[i]) ready = i;
    next[i] = ready;
  }
  next[Plan::size] = Plan::size;
  // Appended session storage is exclusive for all forward passes.
  const unsigned limit = Plan::local + ((arena ? arena : plan.sram_bytes) - tail) * plan.workers[0];
  // Transactions 0..5 are the stream banks. Leave 6, 7 and 15 to kernels.
  // Independent completion counters let one layer start while later
  // layers are still filling. A channel is reused only after a barrier.
  int available[7]{};
  unsigned channel = 0;
  for (int op = 0; op < Plan::size; ++op) {
    if (plan.skip[op]) continue;
    unsigned requests = 0;
    // Include the original destinations of all inputs of this operation
    // so relocating one can never steal the slot of another.
    const auto first = count;
    int ids[6]{};
    for (const int arg : plan.actions[op].args) {
      if (arg < 0) continue;
      const int id = Plan::root(arg);
      const auto& a = plan.actions[id];
      if (!a.preload || a.load_before != op) continue;
      unsigned j = first;
      while (j < count && ids[j - first] != id) ++j;
      if (j != count) continue;
      ids[j - first] = id;
      resident[count++] = {a.address, unsigned(a.address + plan.input_bytes(id)), op, 0};
    }
    for (unsigned j = first; j < count; ++j) {
      const int id = ids[j - first];
      auto& a = plan.actions[id];
      if (((a.preload - 1) ^ a.address) & 63) continue;
      auto& slot = resident[j];
      const unsigned bytes = slot.end - slot.begin;
      // A stripe may straddle two DRAM banks. Bound the entire group
      // below the 8-bit counter limit without reading a completion
      // register between arguments (that would serialize the group).
      const unsigned pages = (slot.begin % Plan::stripe + bytes + Plan::stripe - 1) / Plan::stripe;
      const unsigned commands = 2 * ((pages + plan.workers[0] - 1) / plan.workers[0]);
      if (requests + commands >= 256) continue;
      int earliest = op;
      auto consider = [&](unsigned address) {
        int after = available[channel];
        unsigned upper = address + bytes;
        for (unsigned r = 0; r < count; ++r) {
          const auto& other = resident[r];
          if (r == j || other.last < after || address >= other.end || address + bytes <= other.begin) continue;
          if (other.first > op) continue;
          after = other.last + 1;
          upper = other.begin;
          if (after >= earliest) break;
        }
        if (after < earliest && next[after] < earliest) {
          earliest = next[after];
          slot = {address, address + bytes, op, 0};
        }
        return upper;
      };
      consider(a.address);
      // Keep the page phase used to cost the two DRAM ports. Only move
      // packed weights, since row ownership can matter for other inputs.
      if (plan.packed_input[id] && earliest > next[available[channel]]) {
        const unsigned spacing = Plan::stripe * 2, phase = a.address % spacing;
        unsigned upper = limit;
        while (upper >= Plan::local + phase + bytes && earliest > next[available[channel]]) {
          const unsigned dest = upper - bytes - (upper - bytes - phase) % spacing;
          upper = consider(dest);
        }
      }
      if (earliest == op) continue;
      a.address = slot.begin;
      a.prefetch_at = earliest;
      a.prefetch_id = 8 + channel;
      requests += commands;
    }
    if (requests) {
      available[channel] = op + 1;
      channel = (channel + 1) % 7;
    }
  }
  for (int i = 0; i < Plan::size; ++i)
    if (Plan::root(i) != i) plan.actions[i].address = plan.actions[Plan::root(i)].address;
  return plan;
}

}  // namespace sonic::blackhole
