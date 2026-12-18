#pragma once

#include "blackhole_blocking.hpp"
#include "blackhole_cost.hpp"
#include "blackhole_graph.hpp"
#include "blackhole_pointwise.hpp"
#include "blackhole_traffic.hpp"
#include <bit>

namespace sonic::blackhole {

// Aggregate byte counts include all ranks. The time model uses the pressure
// on a single bank, worker or link, not the sum of concurrent transfers.
struct Estimate : Cost {
  Count reads[8]{}, writes[8]{};
  Count local_bytes{};  // Worker-to-worker SRAM reads and writes.
  Count idle_mma_slots{};
  unsigned alternatives{1}, grid{1};

  // The device walks 64 KiB stripes round-robin. Model repeated accesses
  // as full passes and a prefix. This is exact for contiguous transfers.
  static constexpr Count bank_prefix(Count end, unsigned bank) {
    constexpr Count stripe = 65536, period = 8 * stripe;
    const auto base = bank * stripe;
    return end / period * stripe + std::clamp(end % period, base, base + stripe) - base;
  }

  constexpr void dram(bool write, unsigned address, Count span, Count bytes) {
    auto& banks = write ? writes : reads;
    auto& sum = write ? dram_write_bytes : dram_read_bytes;
    sum = plus(sum, bytes);
    const Count full = bytes / span, tail = bytes % span;
    for (unsigned b = 0; b < 8; ++b) {
      const Count start = bank_prefix(address, b);
      const Count all = bank_prefix(address + span, b) - start;
      banks[b] = plus(banks[b], full * all + bank_prefix(address + tail, b) - start);
    }
  }

  constexpr void access(const auto& plan, int id, Count bytes, bool write = false) {
    const auto& a = plan.actions[id];
    if (a.address < plan.local) return dram(write, a.address, plan.volumes[id] * 4, bytes);
    // Assume uniform worker placement across the owners of the SRAM pages.
    const unsigned team = grid;
    if (team > 1) local_bytes = plus(local_bytes, bytes - bytes / team);
  }

  constexpr void finish(const Traffic& t, unsigned workers, unsigned chips, Rates rates) {
    payload_bytes = t.payload_bytes;
    wire_bytes = t.wire_bytes;
    commands = t.commands;
    acknowledgments = t.acknowledgments;
    busiest_link_bytes = t.busiest_link_bytes;
    // Distribute aggregate bank load across participating chips. Account
    // for a stripe that lies on only one chip even on a short row band.
    const Count lanes = workers * chips;
    for (unsigned b = 0; b < 8; ++b) {
      const Count bytes = plus(reads[b], writes[b]);
      busiest_bank_bytes = std::max({busiest_bank_bytes, round_up_div(bytes, chips),
                                    std::min(bytes, 65536ull)});
    }
    noc_bytes = plus(plus(local_bytes, plus(dram_read_bytes, dram_write_bytes)), times(2, payload_bytes));
    // Every Ethernet hop enters and leaves the controller through NoC.
    // Estimate peak endpoint pressure, with a floor for the busiest port.
    busiest_noc_bytes = std::max({round_up_div(noc_bytes, lanes), busiest_link_bytes, busiest_bank_bytes});
    scalar_ops = round_up_div(scalar_ops, lanes);
    idle_mma_slots = std::max(mma, times(grid * chips, max_mma_per_core)) - mma;
    score(rates);
  }

  constexpr void accumulate(const Estimate& op) {
    for (unsigned b = 0; b < 8; ++b) {
      reads[b] = plus(reads[b], op.reads[b]);
      writes[b] = plus(writes[b], op.writes[b]);
    }
    for (auto field : {&Cost::mma, &Cost::max_mma_per_core, &Cost::dram_read_bytes, &Cost::dram_write_bytes,
                       &Cost::busiest_bank_bytes, &Cost::noc_bytes, &Cost::busiest_noc_bytes, &Cost::scalar_ops,
                       &Cost::sync_events, &Cost::payload_bytes, &Cost::wire_bytes, &Cost::commands,
                       &Cost::acknowledgments, &Cost::compute_cycles, &Cost::dram_cycles, &Cost::noc_cycles,
                       &Cost::ethernet_cycles, &Cost::sync_cycles, &Cost::estimated_cycles})
      this->*field = plus(this->*field, op.*field);
    idle_mma_slots = plus(idle_mma_slots, op.idle_mma_slots);
  }
};

// A core processes whole tiles. With more heads than workers it handles
// several heads in sequence. With fewer, the smallest team is the tail.
constexpr Count peak_tiles(Count tiles, Count heads, unsigned workers) {
  return round_up_div(heads, workers) * round_up_div(tiles, std::max(1ull, workers / heads));
}

// Mirror pipeline::for_heads. A rank starts "offset" strips into a head
// and owns "rows" strips. The edge heads can be shorter than a full head.
constexpr Count rank_peak_tiles(Count offset, Count rows, Count head, Count columns, Count workers) {
  if (workers == 1) return rows * columns;
  if (!offset && rows % head == 0) return peak_tiles(head * columns, rows / head, workers);
  if (head * workers < rows) {
    // Each head belongs entirely to the worker containing its first
    // strip. Interior workers' head counts differ by at most one.
    auto first_head = [&](Count worker) {
      const Count strip = round_up_div(worker * rows, workers);
      return round_up_div(strip + offset, head) * head - offset;
    };
    const Count first = first_head(1), last = first_head(workers - 1);
    const Count middle = workers > 2 ? head * round_up_div((last - first) / head, workers - 2) : 0;
    return columns * std::max({first, middle, rows - last});
  }

  // Whole heads have teams of floor or ceil(head * workers / rows)
  // cores. Only the first partial head can share a core with the next.
  const Count first = std::min(rows, head - offset), last = (rows - first) % head;
  const Count left = first * workers / rows, right = round_up_div(last * workers, rows);
  const Count full = (rows - first) / head;
  Count peak = round_up_div(first * columns, std::max(1ull, left));
  if (!left) {
    const Count next = std::min(head, rows - first);
    peak += round_up_div(next * columns, (first + next) * workers / rows);
  }
  if (full) peak = std::max(peak, round_up_div(head * columns, (workers - left - right) / full));
  if (last) peak = std::max(peak, round_up_div(last * columns, right));
  return peak;
}

// Count unpadded taps across an output axis without visiting pixels.
// At a boundary x, each window contributes clamp(x - start, 0, kernel).
constexpr Count valid_taps(Count input, Count output, Count kernel, Count stride, Count padding) {
  auto positive = [&](Count x) {
    const Count n = std::min(output, round_up_div(x, stride));
    return n ? n * x - n * (n - 1) / 2 * stride : 0;
  };
  auto before = [&](Count x) { return positive(x) - (x > kernel ? positive(x - kernel) : 0); };
  return before(padding + input) - before(padding);
}

constexpr void product_cost(Estimate& e, const auto& p, int i, unsigned workers, unsigned block) {
  const auto& op = p.nodes[i];
  const auto& a = p.actions[i];
  const bool image = op.kind == Op::convolution;
  const unsigned n = p.width(i), k = p.width(a.args[0]) * op.kh * op.kw;
  const unsigned rows = p.volumes[i] / n;
  const unsigned m = image ? rows : op.dim(op.rank() - 2);
  const unsigned heads = rows / m, chips = p.shard_count(i);
  const Count nt = round_up_div(n, 16), kt = round_up_div(k, 16);
  const Count head = round_up_div(m, 8), strips = heads * head;
  e.mma = times(strips * nt, kt);
  Count peak = 0;
  if (!a.split) peak = peak_tiles(head * nt, heads, workers);
  else if (heads == 1) peak = round_up_div(round_up_div(strips, chips) * nt, workers);
  else if (heads % chips == 0) peak = peak_tiles(head * nt, heads / chips, workers);
  else {
    const Count share = strips / chips, extra = strips % chips;
    Count first = 0;
    for (unsigned r = 0; r < chips; ++r) {
      const Count count = share + (r < extra);
      peak = std::max(peak, rank_peak_tiles(first % head, count, head, nt, workers));
      first += count;
    }
  }
  e.max_mma_per_core = times(peak, kt);
  // A sharded head can cross a rank boundary. Approximate its reads by
  // the mean local submatrix, keeping the full K for each output tile.
  const unsigned pieces = std::max(heads, chips);
  const auto reads = blocking::reads(round_up_div(rows, pieces), k, n,
                                     std::max(1u, workers / ((heads + chips - 1) / chips)), image, block);
  auto lhs = times(reads.lhs, pieces);
  if (image && (op.ph || op.pw)) {
    // ImageBlock::patch synthesizes padding locally. Apply the mean
    // valid tap fraction to reads, preserving all packing work and MMAs.
    const auto& input = p.nodes[a.args[0]];
    const Count h = valid_taps(input.dim(1), op.dim(1), op.kh, op.sh, op.ph);
    // One read per center pixel plus one halo pixel on each side of
    // every interior strip boundary. Image borders are synthesized zeros.
    const Count width = op.dim(2);
    const Count w = blocking::patch_channels(p, i, block) ? width + 2 * (width / 8 - 1)
                                                         : valid_taps(input.dim(2), width, op.kw, op.sw, op.pw);
    const Count pixels = Count(op.dim(1)) * op.dim(2), valid = h * w;
    const Count channels = lhs / 4 / op.kh / op.kw, tail = channels % pixels;
    const Count extra = tail * (valid / pixels) + tail * (valid % pixels) / pixels;
    lhs = times(4, plus(times(channels / pixels, valid), extra));
  }
  e.access(p, a.args[0], lhs);
  e.access(p, a.args[1], times(reads.rhs, pieces));
  // Packed panels go directly into the tile buffer. This removes only
  // the RHS packing loop, preserving transfer bytes and K-slice merges.
  const Count pack = plus(reads.lhs, a.packed_rhs ? 0 : reads.rhs);
  e.scalar_ops = plus(times(pack / 4, pieces),
                      times(p.volumes[i], round_up_div(k, blocking::block(block, image).depth)));
}

// Flash workers take every team-th query strip. The worker assigned
// the last strip has the most visible keys. Sum min(kt, ceil(strip/2))
// over its one-based strip numbers, counting odd terms for rounding.
constexpr Count causal_pairs(Count qt, Count kt, Count team) {
  const Count first = (qt - 1) % team + 1, strips = round_up_div(qt, team);
  if (first > 2 * kt) return strips * kt;
  const Count n = std::min(strips, (2 * kt - first) / team + 1);
  const Count odd = team % 2 ? (n + first % 2) / 2 : n * (first % 2);
  return (n * first + n * (n - 1) / 2 * team + odd) / 2 + (strips - n) * kt;
}

constexpr void flash_cost(Estimate& e, const auto& p, int i) {
  const auto& a = p.actions[i];
  const auto [q, k, v, scale, mask] = a.args;
  const Count rows = p.nodes[i].dim(p.nodes[i].rank() - 2), width = p.width(i);
  const Count keys = p.nodes[v].dim(p.nodes[v].rank() - 2), depth = p.width(q);
  const Count heads = p.volumes[i] / (rows * width);
  const Count qt = round_up_div(rows, 8), kt = round_up_div(keys, 16);
  const Count pairs = a.causal ? causal_pairs(qt, kt, 1) : qt * kt;
  const Count team = std::max(1ull, a.workers / heads);
  // Each query band starts a fresh team. Its last strip belongs to a
  // busiest worker, whose previous strips are spaced one team apart.
  Count peak = 0;
  for (unsigned r = 0; r < p.shard_count(i); ++r) {
    const Count first = a.split ? p.row_cut(i, r) / 8 : 0;
    const Count last = a.split ? round_up_div(p.row_cut(i, r + 1), 8) : qt;
    const Count strips = round_up_div(last - first, team);
    Count work = strips * kt;
    if (a.causal) {
      work = causal_pairs(last, kt, team);
      if (last > strips * team) work -= causal_pairs(last - strips * team, kt, team);
    }
    peak = std::max(peak, work);
  }
  const Count per_pair = round_up_div(depth, 16) + round_up_div(width, 16);
  e.mma = times(times(heads, pairs), per_pair);
  e.max_mma_per_core = times(times(round_up_div(heads, a.workers), peak), per_pair);
  const Count full = std::min(qt - 1, keys / 8);
  const Count scanned = a.causal ? 4 * full * (full + 1) + (qt - 1 - full) * keys + std::min(rows, keys)
                                 : qt * keys;
  e.access(p, q, heads * rows * depth * 4);
  e.access(p, k, times(heads * scanned, depth * 4));
  e.access(p, v, times(heads * scanned, width * 4));
  if (scale >= 0) e.access(p, scale, 4);
  if (mask >= 0) e.access(p, mask, p.volumes[mask] * 4);
  e.scalar_ops = times(heads * pairs, 8 * 16 * 6 + 8 * width);
}

constexpr void other_cost(Estimate& e, const auto& p, int i) {
  const auto& a = p.actions[i];
  const auto& op = p.nodes[i];
  const auto method = p.steps[i].method;
  const Count n = p.volumes[i], input = p.volumes[a.args[0]];
  Count reads = input;
  e.scalar_ops = n;
  if (a.groups) {
    const Count lanes = p.shard_count(i) * a.workers;
    if (n > 8192 * lanes) reads += 2 * (n - 6144 * lanes);
    e.scalar_ops = 6 * n;
  } else if (method == Method::softmax) {
    const auto width = p.width(i);
    if (width > 1024) reads += n / width * ((width - 1024 + 15) & ~15u);
    e.scalar_ops = 6 * n;
  } else if (method == Method::reduction) {
    e.scalar_ops = input;
  } else if (op.kind == Op::transpose && op.rank() && p.width(i) > 64) {
    // DeviceIO::get has 64 lines of 16 words. With a full-line stride
    // and more lines per row than cache slots, assume a miss per value.
    const auto& src = p.nodes[a.args[0]];
    Count stride = 1;
    for (int j = op.axes.begin()[op.rank() - 1] + 1; j < src.rank(); ++j) stride *= src.dim(j);
    if (stride >= 16) reads *= 16;
  } else if (op.kind == Op::pool) {
    reads = e.scalar_ops = n * op.kh * op.kw;
  } else if (op.kind == Op::exp || op.kind == Op::gelu || op.kind == Op::silu) {
    e.scalar_ops = 8 * n;
  }
  // Elementwise always loads the left strip, reuses identical operands
  // and can cache a trailing right-hand bias of at most one 512-word strip.
  const bool pointwise = !a.groups && method == Method::pointwise;
  if (pointwise && op.rank() && input == p.width(i)) reads = n;
  e.access(p, a.args[0], 4 * reads);
  const int second = a.args[1];
  if (second < 0 || (pointwise && second == a.args[0])) return;
  Count count = op.kind == Op::embedding ? n : p.volumes[second];
  if (pointwise && op.rank() && count == p.width(i))
    count = count > 512 ? n : std::min(n, count * a.workers * p.shard_count(i));
  e.access(p, second, 4 * count);
}

// Try a second traversal for dense rows and a single trailing channel
// vector. Only use uncached DRAM vectors so the bank model can price
// their fan-out without assuming uniform SRAM ownership.
constexpr void try_bias_tiles(Estimate& winner, Estimate trial, auto& p, int i, const Traffic& t, Rates rates) {
  auto& a = p.actions[i];
  const auto& op = p.nodes[i];
  const int lhs = a.args[0], rhs = a.args[1];
  if (a.split || a.groups || p.steps[i].method != Method::pointwise || op.rank() < 2 || rhs < 0 ||
      !op.same_shape(p.nodes[lhs]) || !p.nodes[rhs].rank() || p.nodes[p.root(rhs)].kind != Op::Input ||
      p.actions[rhs].address >= p.local) return;
  const unsigned width = p.width(i);
  constexpr unsigned tile = Elementwise::bias_columns;
  if (width % tile || p.width(rhs) != width || p.volumes[rhs] != width) return;
  const unsigned columns = width / tile, rows = p.volumes[i] / width;
  const unsigned teams = std::min(rows, a.workers / columns);
  if (!teams || teams == rows) return;
  const unsigned workers = teams * columns;
  trial.access(p, lhs, p.volumes[i] * 4);
  trial.access(p, rhs, Count(width) * teams * 4);
  // finish divides scalar work by the worker count. Charge the longest
  // row band even when the last team has one fewer row.
  trial.scalar_ops = round_up_div(rows, teams) * tile * workers;
  trial.finish(t, workers, 1, rates);
  if (trial.estimated_cycles < winner.estimated_cycles) {
    winner = trial;
    a.bias_tiles = true;
    a.workers = workers;
  }
  winner.alternatives = 2;
}
}  // namespace sonic::blackhole
