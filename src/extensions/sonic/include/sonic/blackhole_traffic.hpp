#pragma once

#include "blackhole_protocol.hpp"
#include "fusion.hpp"
#include <cstdint>

namespace sonic::blackhole {

struct TrafficCount {
  std::uint64_t payload_bytes{}, wire_bytes{}, commands{}, acknowledgments{};

  constexpr TrafficCount& operator+=(const TrafficCount& other) {
    payload_bytes += other.payload_bytes;
    wire_bytes += other.wire_bytes;
    commands += other.commands;
    acknowledgments += other.acknowledgments;
    return *this;
  }
};

struct Traffic : TrafficCount {
  // Edge r of the emitted route goes from rank r to r+1 (even index).
  // The reverse direction (odd index) carries its ACKs and any reverse data.
  std::uint64_t busiest_link_bytes{};
  // Serialized command count on the critical path and SRAM bytes
  // copied by forwarding controllers. Physical link totals stay exact.
  std::uint64_t serial_commands{}, controller_bytes{};
  TrafficCount links[2 * (32 - 1)]{};

  constexpr Traffic& operator+=(const Traffic& other) {
    if (!other.commands) return *this;
    TrafficCount::operator+=(other);
    serial_commands += other.serial_commands;
    controller_bytes += other.controller_bytes;
    for (unsigned j = 0; j < std::size(links); ++j) {
      links[j] += other.links[j];
      busiest_link_bytes = std::max(busiest_link_bytes, links[j].wire_bytes);
    }
    return *this;
  }

  // Each transfer drains even a partially filled window. The payload is
  // 16-byte aligned, so each data or ACK command adds one 16-byte trailer.
  constexpr std::uint64_t transmit(unsigned edge, bool forward, std::uint64_t bytes, unsigned repeats = 1) {
    using namespace pipeline;
    const auto packets = (bytes + chunk_bytes - 1) / chunk_bytes;
    const auto acks = (packets + window - 1) / window;
    const auto direction = 2 * edge + !forward;
    const TrafficCount data{bytes * repeats, (bytes + 16 * packets) * repeats, packets * repeats, 0};
    const TrafficCount reply{0, 16 * acks * repeats, acks * repeats, acks * repeats};
    TrafficCount::operator+=(data);
    TrafficCount::operator+=(reply);
    links[direction] += data;
    links[direction ^ 1] += reply;
    const auto peak = std::max(links[direction].wire_bytes, links[direction ^ 1].wire_bytes);
    busiest_link_bytes = std::max(busiest_link_bytes, peak);
    return data.commands + reply.commands;
  }
};

// Mirror Emitter::crossing and Emitter::collective. Charge stage forwarding
// to the producer and each collective to the operation that initiates it.
// For spilled buffers, report accesses as (id, write, offset, bytes).
constexpr Traffic traffic(const auto& plan, int i, const auto& dram) {
  Traffic result;
  if (plan.stages <= 1 || plan.skip[i]) return result;
  const auto& op = plan.actions[i];
  if (!op.distributed && !plan.direct(i)) {
    const auto size = arena::detail::align(plan.slots[i].bytes);
    for (unsigned r = op.stage; r + 1 < plan.stages && (op.readers >> (r + 1)); ++r) {
      result.serial_commands += result.transmit(r, true, size);
      if (op.address < plan.local) {
        dram(i, false, 0, size);
        dram(i, true, 0, size);
      } else {
        // Page owners repeat every grid. The controller at index zero
        // uses a scalar copy for its pages on either side of the hop.
        for (unsigned rank : {r, r + 1}) {
          const std::size_t period = plan.workers[rank] * plan.stripe;
          auto local = [&](std::size_t n) {
            return n / period * plan.stripe + std::min<std::size_t>(n % period, plan.stripe);
          };
          const auto begin = op.address - plan.local;
          result.controller_bytes += local(begin + size) - local(begin);
        }
      }
    }
  }
  if (!op.split) return result;

  auto round_trip = [&](unsigned bytes, unsigned repeats, unsigned rounds) {
    // Halo neighbours exchange on even and odd edges in two rounds.
    // A reduction instead traverses both arms in parallel to the centre.
    for (unsigned r = 0; r + 1 < plan.stages; ++r) {
      const auto forward = result.transmit(r, true, bytes, repeats);
      const auto reverse = result.transmit(r, false, bytes, repeats);
      if (r < rounds) result.serial_commands += forward + reverse;
    }
  };
  enum class Bands { input, output, broadcast };
  auto exchange = [&](int id, unsigned owner, Bands bands, bool gather) {
    // Walk each arm from the outermost rank to the owner. As in
    // pipeline::stream, the right arm measures positions from the end.
    const auto limit = (plan.volumes[id] * 4 + 15) & ~15uz;
    const bool spilled = plan.actions[id].address < plan.local;
    std::uint64_t critical = 0;
    for (bool left : {true, false}) {
      std::uint64_t peak = 0, hops = 0;
      auto access = [&](bool write, std::size_t begin, std::size_t end) {
        if (begin < end) dram(id, write, left ? begin : limit - end, end - begin);
      };
      std::size_t outer = 0;
      for (unsigned r = left ? 0 : plan.stages - 1; r != owner; r = left ? r + 1 : r - 1) {
        std::size_t inner = limit, first = 0;
        if (bands != Bands::broadcast) {
          const auto slice = bands == Bands::input ? plan.source_slice(i, r) : plan.result_slice(i, r);
          inner = left ? (slice.end + 15) & ~15uz : limit - (slice.begin & ~15uz);
          first = left ? slice.begin : limit - slice.end;
        }
        const auto commands = result.transmit(left ? r : r - 1, left == gather, inner);
        peak = std::max(peak, commands);
        hops += commands != 0;
        if (spilled) {
          // Equal packets forward from SRAM. At the first partial
          // boundary the controller stores and reloads to merge the
          // two pieces. Scatter also retains packets touching its band.
          constexpr auto chunk = pipeline::chunk_bytes;
          const auto shared = std::min(inner, outer);
          const auto forwarded = inner == outer ? shared : shared / chunk * chunk;
          const auto keep = gather ? forwarded : std::min(forwarded, first / chunk * chunk);
          access(true, keep, gather ? outer : inner);
          access(false, forwarded, gather ? inner : outer);
        }
        outer = inner;
      }
      if (spilled) access(gather, 0, outer);
      // Streaming starts forwarding on arrival. Include one packet and
      // reply for each additional hop to fill and drain the longer arm.
      if (hops) critical = std::max(critical, peak + 2 * (hops - 1));
    }
    result.serial_commands += critical;
  };
  const int lhs = plan.row_source(i);
  for (int src : plan.collective_sources(i)) {
    if (src < 0 || plan.all_gather(src)) continue;
    const auto& a = plan.actions[src];
    if (a.distributed) {
      const unsigned halo = src == lhs ? plan.halo_bytes(i) : 0;
      if (!halo) continue;
      round_trip(halo, 1, 2);
      if (a.address < plan.local) {
        const auto pitch = plan.volumes[src] * 4 / plan.stages;
        for (unsigned r = 1; r < plan.stages; ++r) {
          // The two neighbours exchange contiguous rows across the cut.
          dram(src, false, r * pitch - halo, 2 * halo);
          dram(src, true, r * pitch - halo, 2 * halo);
        }
      }
      continue;
    }
    if (plan.nodes[src].kind == graph::Op::Input) continue;
    const bool same = plan.steps[i].method == graph::Method::pointwise && plan.volumes[src] == plan.volumes[i];
    const auto bands = src == lhs && plan.row_only(i) ? Bands::input : same ? Bands::output : Bands::broadcast;
    exchange(src, plan.direct(src) ? plan.home(src) : op.stage, bands, false);
  }
  // GroupNorm reduces each vector to the middle and returns it along
  // the same route, once for the mean and once for the variance.
  if (op.groups) round_trip(op.groups * sizeof(float), 2, plan.stages / 2);
  if (plan.all_gather(i)) {
    exchange(i, plan.stages - 1, Bands::output, true);
    exchange(i, 0, Bands::output, true);
  } else if (!op.distributed) exchange(i, plan.home(i), Bands::output, true);
  return result;
}

constexpr Traffic traffic(const auto& plan, int i) {
  return traffic(plan, i, [](int, bool, std::size_t, std::size_t) {});
}

}  // namespace sonic::blackhole
