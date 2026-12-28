#pragma once

#include "blackhole_blocking.hpp"
#include "blackhole_cost.hpp"
#include "blackhole_firmware.hpp"
#include "blackhole_graph.hpp"
#include "blackhole_flash_tile.hpp"
#include "blackhole_pointwise.hpp"
#include "blackhole_traffic.hpp"
#include "blackhole_stream_layout.hpp"
#include "blackhole_stem.hpp"
#include <bit>

namespace sonic::blackhole {

// Aggregate byte counts include all ranks. The time model uses the pressure
// on a single bank, worker or link, not the sum of concurrent transfers.
struct Estimate : Cost {
  Count reads[8]{}, writes[8]{}, port1[8]{};
  Count loop_cycles{}, first_page_bytes{};
  Count shared_read_bytes{}, streaming_wait{};
  Count replay_words{};
  // Per-worker stream counts survive the local search. The graph
  // can still change the layout of both endpoints afterwards.
  Count stream_strips{}, stream_blocks{}, stream_reads{}, stream_overlap{};
  bool stream{}, defer_stores{};
  Count padding_tiles{};  // Zero-filled 8x16 blocks, no matrix multiply.
  Count local_bytes{};  // Worker-to-worker SRAM reads and writes.
  Count idle_mma_slots{};
  unsigned alternatives{1}, grid{1}, replica_bytes{};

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

  // Every 64 KiB bank stripe covers eight complete pairs of 4 KiB
  // SRAM pages. Removing other banks from the prefix therefore preserves
  // page parity, including for unaligned first and last pages.
  constexpr void packed_ports(unsigned address, unsigned dest, Count span, unsigned copies) {
    constexpr Count page = 4096;
    const Count phase = (dest - address) % (2 * page);
    auto odd = [&](Count n) {
      n += phase;
      const auto rem = n % (2 * page);
      return n / (2 * page) * page + (rem > page ? rem - page : 0);
    };
    for (unsigned b = 0; b < 8; ++b) {
      const auto bytes = odd(bank_prefix(address + span, b)) - odd(bank_prefix(address, b));
      port1[b] = plus(port1[b], times(copies, bytes));
    }
  }

  constexpr Count secondary_reads() const {
    Count sum{};
    for (auto bytes : port1) sum = plus(sum, bytes);
    return sum;
  }

  constexpr void access(const auto& plan, int id, Count bytes, bool write = false) {
    const auto& a = plan.actions[id];
    if (a.address < plan.local) return dram(write, a.address, plan.volumes[id] * 4, bytes);
    // Assume uniform worker placement across the owners of the SRAM pages.
    // The first SRAM page belongs to worker zero. Short operations
    // assigned to a single worker do local word copies here, even on
    // a large launch grid. Count only the portion known to fit.
    const auto start = a.address - plan.local;
    if (start < plan.stripe)
      first_page_bytes = plus(first_page_bytes, std::min<Count>(bytes, plan.stripe - start));
    const unsigned team = grid;
    if (team > 1) local_bytes = plus(local_bytes, bytes - bytes / team);
  }

  constexpr void finish(const Traffic& t, unsigned workers, unsigned chips, Rates rates, Count endpoint_floor = 0) {
    payload_bytes = t.payload_bytes;
    wire_bytes = t.wire_bytes;
    commands = t.commands;
    acknowledgments = t.acknowledgments;
    busiest_link_bytes = t.busiest_link_bytes;
    // Distribute aggregate bank load across participating chips. Account
    // for a stripe that lies on only one chip even on a short row band.
    const Count lanes = workers * chips;
    // A FlashAttention team can rescore an existing estimate with more
    // workers. Recompute the endpoint maximum for the new team size.
    busiest_noc_bytes = endpoint_floor;
    for (unsigned b = 0; b < 8; ++b) {
      const Count bytes = plus(reads[b], writes[b]);
      busiest_bank_bytes = std::max({busiest_bank_bytes, round_up_div(bytes, chips),
                                    std::min(bytes, 65536ull)});
      const Count port = std::max(bytes - port1[b], port1[b]);
      busiest_noc_bytes = std::max({busiest_noc_bytes, round_up_div(port, chips),
                                   std::min(port, 65536ull)});
    }
    noc_bytes = plus(plus(local_bytes, plus(dram_read_bytes, dram_write_bytes)), times(2, payload_bytes));
    // Every Ethernet hop enters and leaves the controller through NoC.
    // Estimate peak endpoint pressure, with a floor for the busiest port.
    busiest_noc_bytes = std::max({round_up_div(noc_bytes, lanes), busiest_link_bytes, busiest_noc_bytes});
    scalar_ops = round_up_div(scalar_ops, lanes);
    idle_mma_slots = std::max(mma, times(grid * chips, max_mma_per_core)) - mma;
    const auto copies = lanes == 1 ? times(first_page_bytes, 2) : 0;
    score_kernel(rates, plus(firmware::exchange(t), copies));
  }

  constexpr void score_kernel(Rates rates, Count serial = 0) {
    const auto control = plus(serial, firmware::dispatch(sync_events, rates));
    // Simultaneous reads of one page serialize at its owner. Only
    // charge pressure beyond the endpoint already in the NoC floor.
    const auto queue = shared_read_bytes > busiest_noc_bytes
        ? round_up_div(shared_read_bytes - busiest_noc_bytes, rates.noc_bytes_per_cycle) : 0;
    // Blocking DRAM loads wait for those same transfers. The endpoint
    // service and the worker's wait window run concurrently.
    const auto overlap = std::min(streaming_wait, round_up_div(busiest_noc_bytes, rates.noc_bytes_per_cycle));
    score(rates, replay_words * rates.scalar_cycles, plus(loop_cycles - overlap, plus(control, queue)));
  }

  // Single-chip transfers may shrink after scheduling. Recompute the
  // bandwidth limits from the updated bank counters without charging
  // scalar work or synchronization a second time.
  constexpr void rescore_transfers(unsigned workers, Rates rates) {
    busiest_bank_bytes = 0;
    busiest_noc_bytes = round_up_div(noc_bytes, workers);
    for (unsigned b = 0; b < 8; ++b) {
      const auto bytes = reads[b] + writes[b];
      busiest_bank_bytes = std::max(busiest_bank_bytes, bytes);
      busiest_noc_bytes = std::max({busiest_noc_bytes, port1[b], bytes - port1[b]});
    }
    dram_cycles = round_up_div(busiest_bank_bytes, rates.dram_bytes_per_cycle);
    noc_cycles = round_up_div(busiest_noc_bytes, rates.noc_bytes_per_cycle);
    const auto work = std::max({compute_cycles, dram_cycles, noc_cycles});
    estimated_cycles = plus(work, plus(sync_cycles, firmware_cycles));
  }

  constexpr void accumulate(const Estimate& op) {
    for (unsigned b = 0; b < 8; ++b) {
      reads[b] = plus(reads[b], op.reads[b]);
      writes[b] = plus(writes[b], op.writes[b]);
      port1[b] = plus(port1[b], op.port1[b]);
    }
    for (auto field : {&Cost::mma, &Cost::max_mma_per_core, &Cost::dram_read_bytes, &Cost::dram_write_bytes,
                       &Cost::busiest_bank_bytes, &Cost::noc_bytes, &Cost::busiest_noc_bytes, &Cost::scalar_ops,
                       &Cost::sync_events, &Cost::payload_bytes, &Cost::wire_bytes, &Cost::commands,
                       &Cost::acknowledgments, &Cost::compute_cycles, &Cost::dram_cycles, &Cost::noc_cycles,
                       &Cost::ethernet_cycles, &Cost::sync_cycles, &Cost::firmware_cycles, &Cost::estimated_cycles})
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

// Tile ownership and operand reuse are identical for row and contiguous
// unpack. Walk the worker cuts once for both candidates.
struct ProductWork {
  bool image;
  unsigned n, k, heads, chips, rows, workers;
  Count strips, nt, kt, peak;

  constexpr bool broadcast_lhs() const { return !image && rows == heads; }

  constexpr auto footprints(blocking::Footprints& cache, unsigned blocks, blocking::WindowLayout layout) const {
    // A sharded head can cross a rank boundary. Approximate its reads by
    // the mean local submatrix, keeping the full K for each output tile.
    return cache.lookup(round_up_div(rows, std::max(heads, chips)), n,
                        std::max(1u, workers / ((heads + chips - 1) / chips)), image, blocks, layout);
  }
};

constexpr ProductWork product_work(const auto& p, int i, unsigned workers) {
  const auto& op = p.kernel(i);
  const auto& a = p.actions[i];
  const bool image = op.kind == Op::convolution;
  const unsigned n = p.width(i), k = p.width(a.args[0]) * op.kh * op.kw;
  const unsigned rows = p.volumes[i] / n;
  const unsigned m = image ? rows : op.dim(op.rank() - 2);
  const unsigned heads = rows / m, chips = p.shard_count(i);
  const Count nt = round_up_div(n, 16), kt = round_up_div(k, 16);
  const Count head = round_up_div(m, 8), strips = heads * head;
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
  return {image, n, k, heads, chips, rows, workers, strips, nt, kt, peak};
}

// Use the mean work on the grid. An uneven cut can give one worker
// a long tail without creating sustained pressure at the SRAM owners.
constexpr bool sustained_stream(Count mma, unsigned workers) {
  return mma >= Count(workers) * 1024;
}

// A worker keeps complete RGB rows across consecutive strips and spatial
// bands. Its valid source rows form one continuous interval even across
// batches. Count the halo twice only at cuts between workers.
constexpr void stem_cost(Estimate& e, const auto& p, int i, const ProductWork& work, unsigned phases) {
  const auto& a = p.actions[i];
  const auto& op = p.kernel(i);
  const auto& input = p.nodes[a.args[0]];
  const unsigned h = input.dim(1), w = input.dim(2), oh = op.dim(1), ow = op.dim(2);
  const unsigned workers = work.workers;
  if (RgbStem::pairable(p, i, workers)) {
    // The folded K=256 layout executes sixteen faces, including the
    // padded lanes, instead of the ten faces of an ordinary 7x7 stem.
    e.mma = work.strips * RgbStem::pooled_mma;
    // The ordinary output write was charged before kernel selection.
    // The paired pool reads these rows directly in scratch instead.
    const Count bytes = p.volumes[i] * 4;
    e.local_bytes -= bytes - bytes / workers;
    const unsigned images = op.dim(0), first = RgbStem::first_wave(images, workers);
    const int src = RgbStem::planar_source(p, i, workers);
    constexpr Count sample_bytes = RgbStem::planar_sample_bytes;
    if (src >= 0) e.access(p, src, p.volumes[src] * sample_bytes);
    for (unsigned start = 0; start < images;) {
      const unsigned count = start ? images - start : first;
      const unsigned rows = count * oh;
      // The two gather harts share 57 source samples and 147 stores for each
      // group of seven horizontal patches in a kernel row.
      constexpr Count expand = 57 + 147;
      if (src >= 0) {
        // Each wave starts on port zero even after an odd image count.
        const Count plane = h * w * sample_bytes;
        for (unsigned c = 1; c < count * 3; c += 2) {
          const auto begin = p.actions[src].address + (3 * start + c) * plane;
          for (unsigned b = 0; b < 8; ++b)
            e.port1[b] += Estimate::bank_prefix(begin + plane, b) - Estimate::bank_prefix(begin, b);
        }
        Count rebuilds = count;
        for (unsigned j = 1; j < workers; ++j)
          if (RgbStem::range(rows, j, workers).first % oh) {
            e.local_bytes += (3 + RgbStem::tail_rows) * w * 3 * sample_bytes;
            ++rebuilds;
          }
        if constexpr (RgbStem::pool_sample_bytes == 2) {
          // Every input band has three extra folded rows. Each 2x2
          // group loads twelve RGB samples and stores sixteen lanes.
          const Count groups = (rows + rebuilds * 3) * (ow + 4);
          e.scalar_ops += groups * (12 + 16) / RgbStem::gather_harts;
        } else {
          // Build seven rows at each new image or worker, two otherwise.
          const Count groups = (rows * 2 + rebuilds * 5) * (ow / 7);
          // Packed BF16 uses ten word loads per plane and one shift or
          // mask for each of the 57 distinct samples.
          constexpr Count unfold = expand + (sample_bytes == 2 ? 3 * 10 : 0);
          e.scalar_ops += (groups * unfold + (rows - workers) * ow * (RgbStem::pooled_pitch - 147)) / 2;
        }
      } else {
        e.scalar_ops += rows * ow * expand / 2;
        e.local_bytes += (2 * rows + 5 * (workers - 1)) * w * 12;
      }
      const auto senders = round_up_div(workers, 10);
      e.local_bytes += senders * (RgbStem::pooled_load_bytes + RgbStem::pooled_param_bytes);
      e.local_bytes += (workers - senders) * RgbStem::multicast_bytes;
      // The first wave already has its ordinary stem and pool barriers.
      e.sync_events += (start ? 3 : 1) * firmware::barrier_events(workers);
      e.max_mma_per_core += round_up_div(rows, workers) * (ow / 8) * RgbStem::pooled_mma;
      e.loop_cycles += 6000;
      start += count;
    }
    e.replay_words = 11 + phases;
    return;
  }
  const Count peak = round_up_div(work.strips, workers);
  Count lines = 0, blocks = 0;
  for (unsigned j = 0; j < workers; ++j) {
    const auto [first, end] = RgbStem::range(work.strips, j, workers);
    const auto top = first * 8 / ow, bottom = (end - 1) * 8 / ow;
    const auto begin = top / oh * h + std::max(3u, 2 * (top % oh)) - 3;
    const auto last = bottom / oh * h + std::min(h, 2 * (bottom % oh) + 4);
    lines += last - begin;
    blocks += round_up_div(end - first, RgbStem::strips);
  }
  e.access(p, a.args[0], lines * w * 12);
  e.access(p, a.args[1], workers * 147 * 64 * 4);
  for (int j = 2; j < 6; ++j) e.access(p, a.args[j], workers * 64 * 4);
  e.max_mma_per_core = peak * 40;
  e.replay_words = 11 + phases;
  // Every patch word is copied once from the line ring to the two
  // unpack buffers. Both operands' K tails are zeroed once per worker.
  e.scalar_ops = work.strips * 8 * 147 * 2 + workers * 13 * (64 + 8) +
                 epilogue_cost(blocks, work.strips, 4 * work.strips, 4 * work.strips, p.nodes[i].kind == Op::relu);
  const Count bytes = round_up_div(e.local_bytes + e.dram_read_bytes, workers);
  e.loop_cycles = 2800 + peak * (40 * 64 + 2 * 320) + round_up_div(bytes * 5, 16);
}

// One stream dispatch covers up to four SrcA panels and one SrcB
// strip sequence. Wider blocks run a second group against the same
// L1 activation rows. Count the actual groups after partitioning.
struct StreamIssue {
  Count replay_words, cycles;
};

constexpr StreamIssue stream_issue(const blocking::Reads& reads, const ProductWork& work,
                                   Count slices, unsigned phases) {
  const Count groups = reads.blocks + reads.panels.wide_blocks;
  const Count rows = times(8, reads.lhs_strips + reads.panels.wide_strips);
  const Count tiles = times(work.strips, work.nt);
  const Count mma = times(tiles, work.kt);
  // TRISC0 issues one UNPACR per row or panel and a SETADCZW after
  // both banks publish. TRISC1 and TRISC2 have independent queues.
  const Count unpack = times(plus(plus(rows, reads.rhs_panels), groups), work.kt);
  const Count pack = times(tiles, 8);  // Strided PACR rows per slice.
  const auto expanded = std::max({unpack, times(mma, phases), times(pack, slices)});
  // An RHS panel takes 16 beats even though only one UNPACR issues.
  // Interleave it with SrcB rows and charge the slower of transfer
  // and instruction issue. Include one fill and drain per block.
  const Count rhs = times(16, reads.rhs_panels);
  const auto service = std::max(expanded, times(rhs, work.kt));
  const auto active = std::min<Count>(work.workers, tiles);
  const auto peak = times(times(work.peak, work.kt), phases);
  const auto pipeline = std::max(peak, round_up_div(service, active));
  const auto edges = round_up_div(plus(std::max(rows, rhs), pack), active);
  return {round_up_div(expanded, mma), plus(pipeline, edges)};
}

constexpr void product_cost(Estimate& e, const auto& p, int i, const ProductWork& work,
                            const blocking::Reads& reads, unsigned block, bool row_input, unsigned phases,
                            unsigned teams = 1) {
  const auto& [image, n, k, heads, chips, rows, workers, strips, nt, kt, peak] = work;
  const auto& op = p.kernel(i);
  const auto& a = p.actions[i];
  e.mma = times(strips * nt, kt);
  if (image && RgbStem::eligible(p, i, block, row_input, workers)) return stem_cost(e, p, i, work, phases);
  e.max_mma_per_core = times(peak, kt);
  const unsigned pieces = std::max(heads, chips);
  auto lhs = times(reads.lhs, pieces);
  Count zeroes = 0;
  // A channel team gathers into alternating activation slots, even
  // when the serial traversal could cache a horizontal window.
  const auto cached = image && teams == 1 ? blocking::patch_channels(p, i, block, row_input) : 0;
  const auto geometry = teams > 1 ? blocking::team_block(p, i, block, teams) : blocking::block(block, image);
  // The upload includes a whole final 16-column panel for a packed RHS.
  const Count rhs = a.packed_rhs ? times(reads.rhs_panels, 64ull * k) : reads.rhs;
  // Reserve a local copy only for a repeatedly read, unpadded filter.
  // Each worker gathers its own shard directly from the striped L1.
  // One private completion check suffices before the first unpack.
  // The unpacker takes only the low eight Z bits when addressing the
  // 16x16 FP32 panels in place. The cached BatchNorm epilogue also
  // needs its full parameter pitch (N/16) to fit an eight-bit field.
  const Count span = p.volumes[a.args[1]] * 4;
  const bool replicated = image && row_input && a.packed_rhs && k % 16 == 0 && n % 16 == 0 && p.stages == 1 &&
      workers == e.grid && workers % 10 == 0 && p.actions[a.args[1]].preload &&
      (a.convolution < 0 || n < 4096) && span <= 256 * 1024 && p.sram_bytes + span <= p.capacity && rhs >= span * workers * 2;
  const auto channels = p.width(a.args[0]);
  const bool window = (teams > 1 || (replicated && channels == 64)) &&
                      StreamLayout::shift_window(channels, op, teams > 1 ? geometry.columns : n);
  // The bare NoC ports need aligned endpoints and a bounded number
  // of requests before each drain. Both banks live in kernel scratch.
  if (a.convolution >= 0 && row_input && a.packed_rhs && !cached && !a.split &&
      workers == e.grid && workers > 1 && e.max_mma_per_core >= 48 &&
      geometry.rows <= StreamLayout::rows && geometry.columns <= StreamLayout::columns &&
      p.width(a.args[0]) % 16 == 0 && n % 16 == 0 && a.address >= p.local && p.stages == 1 &&
      StreamLayout::fits(geometry.rows, op.kw * channels, op.kh, window ? channels : StreamLayout::depth)) {
    e.stream = true;
    for (int input : a.args)
      if (input < 0 || p.actions[input].address < p.local) e.stream = false;
  }
  const bool shift = e.stream && window;
  const bool staged = shift && StreamLayout::staged_filter(p.width(a.args[0]), op.sw, geometry.columns);
  const auto group = !e.stream ? 0 : shift ? channels : StreamLayout::input_pitch(geometry.rows, channels, op.kh, op.kw, a.tiled_input);
  const bool reuse = e.stream && group == k && reads.input_rows;
  if (reuse) lhs = times(reads.input_rows, k * 4);
  const bool rgb = image && row_input && k == 147 && op.kh == 7 && op.kw == 7 && op.sh == 2 && op.sw == 2 &&
                   op.ph == 3 && op.pw == 3 && op.dim(2) % 8 == 0 && p.actions[a.args[0]].address >= p.local;
  if (rgb) {
    // RgbStrip reads the union of eight windows per kernel row. The
    // last row is split at K=128, with two words in the first slice.
    const auto& input = p.nodes[a.args[0]];
    const Count groups = op.dim(2) / 8, height = op.dim(1);
    const Count right = (op.dim(2) * 2 + 2 - input.dim(2)) * 3;
    const Count first = valid_taps(input.dim(1), height, 6, 2, 3);
    const Count last = valid_taps(input.dim(1), height, 7, 2, 3) - first;
    const Count words = first * (63 * groups - 9 - right) + last * (105 * groups - 16 - right);
    const Count visits = times(reads.lhs_strips, pieces);
    lhs = times(4, times(visits, words) / (groups * height));
    zeroes = times(visits, 483) - lhs / 4;
  } else if (cached && row_input) {
    if (reads.windows.pixels) {
      lhs = times(reads.windows.pixels, cached * 4);
      e.padding_tiles = times(reads.windows.padding, cached / 128);
    } else {
      // Unequal shard cuts use the mean window over the full image.
      const auto window = blocking::window_traffic(op.dim(0), op.dim(1), op.dim(2));
      const Count windows = times(reads.lhs_strips, pieces);
      lhs = times(times(windows, window.pixels), cached * 4) / strips;
      e.padding_tiles = round_up_div(times(times(windows, window.padding), cached / 128), strips);
    }
    // ZEROACC, pack address, PACR pair, completion wait and loop control.
    zeroes = times(e.padding_tiles, 20);
  } else if (staged && !a.tiled_input && !a.sampled_bytes &&
             StreamLayout::staged_halo(p.nodes[a.args[0]].dim(1), p.nodes[a.args[0]].dim(2), rows, geometry.rows)) {
    lhs = times(blocking::halo_pixels(workers, teams, strips, geometry.rows, op.dim(2), true), channels * 4);
  } else if (shift && teams > 1 && !staged &&
             StreamLayout::vertical_window(channels, op.sw, op.dim(2), geometry.rows) &&
             StreamLayout::halo_window(channels, op.dim(1), op.dim(2), rows, geometry.rows, geometry.columns)) {
    lhs = times(blocking::halo_pixels(workers, teams, strips, geometry.rows, op.dim(2), false), channels * 4);
    zeroes = times(StreamLayout::halo_seams(op.dim(2)) * workers, channels);
  } else if (shift) {
    // Center pixels are read once per valid kernel row. Each new
    // block may add a horizontal halo at both ends. Border pixels
    // and missing kernel rows use local zero reads for long runs.
    const Count height = op.dim(1), width = op.dim(2);
    const auto& input = p.nodes[a.args[0]];
    const Count valid = valid_taps(input.dim(1), height, 3, op.sh, 1);
    const Count visits = times(rows, teams);
    const Count centers = times(visits, valid) / height;
    const Count halo = round_up_div(times(reads.blocks * (3 - op.sw), valid), height);
    const Count edges = 1 + (input.dim(2) == (width - 1) * op.sw + 1);
    Count sampled = plus(times(centers, op.sw), halo);
    if (StreamLayout::vertical_window(channels, op.sw, width, geometry.rows)) {
      // Approximate a partial end row by half a row per block. Two
      // vertical shifts reuse the interior except at image boundaries.
      const Count tail = round_up_div(3 * width * reads.blocks, 2);
      const Count interior = 2 * (visits - std::min(visits, tail)) * (width - 2) / width;
      sampled -= interior * (height - 1) / height;
    }
    // Price a missing row as one contiguous run, ignoring short
    // fragments at the ends of a worker's interval.
    const Count missing = times(visits * 3 - centers, op.sw), border = edges * centers / width;
    const Count copied = (width * op.sw * group >= 512 ? missing : 0) + (group >= 512 ? border : 0);
    lhs = times(sampled + copied, group * 4);
    zeroes = times(missing + border - copied, group);
  } else if (image && (op.ph || op.pw)) {
    // ImageBlock::gather synthesizes padding locally. Apply the mean
    // valid tap fraction to reads, preserving all packing work and MMAs.
    const auto& input = p.nodes[a.args[0]];
    const Count h = valid_taps(input.dim(1), op.dim(1), op.kh, op.sh, op.ph);
    // One read per center pixel plus one halo pixel on each side of
    // every interior strip boundary. Image borders are synthesized zeros.
    const Count width = op.dim(2);
    const Count w = cached ? width + 2 * (width / 8 - 1)
                           : valid_taps(input.dim(2), width, op.kw, op.sw, op.pw);
    const Count pixels = Count(op.dim(1)) * op.dim(2), valid = h * w;
    const Count channels = lhs / 4 / op.kh / op.kw, tail = channels % pixels;
    const Count extra = tail * (valid / pixels) + tail * (valid % pixels) / pixels;
    lhs = times(4, plus(times(channels / pixels, valid), extra));
    const Count filled = times(channels, op.kh * op.kw);
    if (filled > lhs / 4) zeroes = filled - lhs / 4;
  }
  if (!a.consume_words) e.access(p, a.args[0], lhs);
  if (teams > 1 && !staged) {
    e.replica_bytes = span / teams;
    e.local_bytes = plus(e.local_bytes, Count(e.replica_bytes) * workers);
  } else if (replicated) {
    e.replica_bytes = span;
    if (StreamLayout::replica_group(workers, teams, span) > 1)
      e.sync_events += firmware::barrier_events(workers);
    e.local_bytes = plus(e.local_bytes, span * workers);
  } else {
    e.access(p, a.args[1], times(rhs, pieces));
  }
  const Count slices = round_up_div(k, blocking::block(block, image).depth);
  // The scalar loops visit complete physical tiles even on short rows,
  // columns and K slices. A prepacked panel only needs its K tail filled.
  const Count padded = kt * 16;
  const Count lhs_words = times(reads.lhs_strips, 8 * padded);
  const Count rhs_words = times(reads.rhs_panels, 16 * (a.packed_rhs ? padded - k : padded));
  if (row_input) {
    // The two source banks overlap unpack with the previous MMA. Charge
    // the slower of matrix throughput and expanded issue (ten address
    // and unpack words, selected MVMULs and REPLAY). Setup and restoration
    // still serialize once per K slice on the busiest worker. Keep a
    // conservative per-column bound for panels cut by worker boundaries.
    // A single LHS row uses MVMUL broadcast, one unpack per
    // operand, and one PACR even for adjacent column tiles.
    const bool broadcast = work.broadcast_lhs();
    e.replay_words = (broadcast ? 3 : 11) + phases;
    const Count calls = e.stream ? times(reads.blocks, slices) : times(times(peak, slices), workers * chips);
    // A multi-column panel uses eight strided PACRs per tile instead
    // of two contiguous packs. The final write is already row major.
    const Count scatter = broadcast ? 0 : times(times(reads.joined_tiles, pieces), slices);
    // Stream TRISCs dispatch concurrently. Approximate the longest
    // prologue and drain at 72 scalar instructions per slice, with
    // the extra 48 for recording REPLAY only on the first slice.
    const Count setup = e.stream ? plus(times(calls, 72), times(reads.blocks, 48))
                                 : plus(times(calls, 23), times(scatter, 10));
    const Count tails = cached ? 0 : broadcast ? times(reads.lhs_strips, padded - k) : lhs_words - reads.lhs / 4;
    e.scalar_ops = plus(plus(setup, zeroes), times(plus(tails, rhs_words), pieces));
    if (a.convolution >= 0) {
      // A channel vector follows the same panel cuts as a filter with
      // K=1. Only the final K slice invokes the epilogue. Count padded
      // rows for SFPU work, but never for output traffic.
      // A private filter frees the RHS bank for permanent parameters.
      const Count norm = e.stream && e.replica_bytes ? times(workers, n / teams * 4) : reads.rhs_panels * 64;
      for (int j = 2; j < 6; ++j) e.access(p, a.args[j], norm);
      const auto issue = epilogue_cost(reads.blocks, reads.lhs_strips, peak * workers,
                                       reads.panels.register_tiles, p.nodes[i].kind == Op::relu);
      e.scalar_ops = plus(e.scalar_ops, issue);
    }
  } else {
    const Count sums = times(times(strips * nt, 8 * 16), slices);
    e.scalar_ops = plus(times(plus(lhs_words, rhs_words), pieces), sums);
  }
  // BlockedProduct traverses panels serially. Include blocking calls
  // and local copies at the busiest worker, beyond the bandwidth floor.
  const Count lanes = workers * chips;
  const Count bytes = round_up_div(plus(e.local_bytes, plus(e.dram_read_bytes, e.dram_write_bytes)), lanes);
  Count words = round_up_div(e.scalar_ops, lanes);
  // Without strip reuse, the busiest worker packs eight rows and
  // merges one 8x16 accumulator per depth slice for every tile.
  if (image && a.packed_rhs && !row_input && !cached && reads.lhs_strips * chips == strips * nt)
    words = std::max(words, times(peak, 8 * padded + 128 * slices));
  // Direct tiles issue one instruction per phase. The row kernel
  // dispatches a whole recorded K step with a single REPLAY.
  const Count issue = times(e.max_mma_per_core, row_input ? 64 : 116 + phases);
  // Copying a prepacked panel only needs tail fills. Ordinary
  // panels walk the scalar packing loops, with contiguous OHWI filters.
  const Count packing = times(words, row_input && a.packed_rhs ? 5 : image ? 16 : 22);
  const Count transfer = round_up_div(times(bytes, 5), 16);
  const Count rows_io = times(peak, image ? 2400 : workers == 1 ? 2300 : 4200);
  // A sole worker bypasses the worker cut traversal entirely.
  e.loop_cycles = plus(plus(workers == 1 ? 300 : 2800, issue), plus(transfer, plus(packing, rows_io)));
  // When a rank has just one strip, every column worker reads the
  // same eight LHS rows after the sharding barrier. In SRAM, at most
  // one worker owns the page. Streaming directly from DRAM avoids
  // that owner and the bank pressure already enters the NoC floor.
  if (a.split && !image && heads == 1 && strips == chips) {
    if (p.actions[a.args[0]].address >= p.local)
      e.shared_read_bytes = times(workers - 1, std::min<Count>(p.stripe, 8ull * k * 4));
    else if (row_input && a.packed_rhs)
      e.streaming_wait = plus(transfer, rows_io);
  }
  if (image) {
    // ImageBlock::gather divides the flattened pixel address and
    // gathers at least one segment per kernel row and K slice. Cached
    // windows pay for a full strip only once, not for each pixel.
    const auto segments = std::max<Count>(slices, op.kh);
    const auto pixels = times(peak, std::min(rows, 8u));
    const bool dense = op.kh == 1 && op.kw == 1 && !op.ph && !op.pw && op.sh == 1 && op.sw == 1;
    const auto address_cost = !row_input ? 350 : dense ? 64 : 180;
    // The stem issues eight shared reads and copies 8 x 147 words
    // for each strip. Account for those local loads and stores.
    const auto gather = cached ? 0 : rgb ? times(peak, 8 * address_cost + 2 * 8 * 147)
                                          : times(times(pixels, segments), address_cost);
    if (e.stream) {
      const auto split = stream_issue(reads, work, slices, phases);
      e.replay_words = split.replay_words;
      // Separate controllers handle inputs, Tensix issue and results.
      // Include a startup/drain charge and overlap successive panels.
      const auto groups = round_up_div(k, group);
      // When a whole channel panel fits, the full grid requests
      // the same first filter page again at every K slice. Count
      // one such serialized page per depth step. Later panel reads
      // can overlap across different owners. A replica avoids this
      // concentrated traffic, including for a locally retained pair.
      if (!e.replica_bytes && n <= geometry.columns && strips >= workers &&
          k > StreamLayout::depth && sustained_stream(e.mma, workers)) {
        const auto page = std::min<Count>(p.stripe, 64ull * StreamLayout::depth);
        e.shared_read_bytes = times(times(workers - 1, page), k / StreamLayout::depth);
      }
      const auto visits = round_up_div(reads.lhs_strips, workers);
      const auto gathers = reuse ? round_up_div(reads.input_strips, workers) : visits;
      e.stream_strips = visits;
      e.stream_blocks = round_up_div(reads.blocks, workers);
      // A grouped gather must still start a segment at every kernel
      // row. As above, approximate coincident row and slice boundaries.
      const auto loads = dense && group == k ? round_up_div(reuse ? reads.input_blocks : reads.blocks, workers)
                                            : times(gathers * 8, std::max<Count>(groups, op.kh));
      // A private filter lets NCRISC stream page-sized pointwise
      // groups directly into the LHS banks. Charge one command per
      // page (two for a split request), not a scalar copy of every
      // word. NoC service and filter replication are priced separately.
      const bool pages = dense && teams > 1 && group < k && group * sizeof(float) == p.stripe && k % group == 0;
      // A full contiguous depth panel also needs only one read per
      // 8x128 page, plus at most one boundary fragment per block.
      const bool panel = dense && teams > 1 && k == StreamLayout::depth;
      // A full output panel with a resident filter can gather a dense
      // contraction directly. This also applies to a two-page 1x1
      // input when all eight rows fit in the activation bank.
      const bool contraction = dense && group == k && k % StreamLayout::depth == 0 &&
          ((replicated && k > n && n == StreamLayout::columns) || (teams > 1 && k == 2 * StreamLayout::max_pitch));
      // A tiled contraction reads whole 8x128 pages without scalar
      // row gathers, including when the activation spans many panels.
      const bool tiled = dense && a.tiled_input && teams > 1;
      const auto commands = tiled ? times(gathers, k / StreamLayout::depth)
                                  : contraction ? plus(times(gathers, k / StreamLayout::depth), loads)
                                  : panel ? plus(gathers, loads)
                                  : pages && p.actions[a.args[0]].address % p.stripe ? times(loads, 2) : loads;
      e.stream_reads = a.consume_words ? 0 : std::max(commands, round_up_div(lhs, workers * p.stripe));
      const auto input = plus(pages || panel || contraction || tiled ? 0 : transfer, a.consume_words ? 0 : times(commands, address_cost));
      // Stream setup and normalization counts already include issue
      // costs. The serial panel kernel's packing loop is absent.
      const auto math = plus(split.cycles, words);
      const auto output = a.retain_words ? 0 : plus(times(visits, 8 * 180), times(round_up_div(reads.blocks, workers), 1024));
      // A worker can keep its entire interval of padded results
      // locally until all readers finish. Channel teams read the same
      // pixels, so overlapping their stores can block several readers
      // at once. A full per-worker filter has no such team fan-out.
      if (!a.retain_words && (!e.replica_bytes || teams > 1) && peak <= StreamLayout::output_tiles) {
        e.defer_stores = true;
        e.sync_events += firmware::barrier_events(workers);
      }
      // Deferred writes follow a grid barrier and cannot overlap
      // the earlier loads or matrix work.
      if (shift) {
        // The matrix and pack harts overlap the controller's row
        // repairs. Charge the row starts, activation page commands
        // and result drain beyond the compute and NoC floors.
        const auto bands = round_up_div(reads.blocks, workers);
        const auto runs = plus(bands, round_up_div(gathers * 8, op.dim(2)));
        const Count transfers = staged ? plus(lhs, rhs) : lhs;
        const Count commands = op.sw == 2 ? 6 : 9;  // Left and center share a load at stride two.
        const auto requests = plus(times(runs, commands), round_up_div(transfers, workers * p.stripe));
        e.stream_reads = requests;
        e.loop_cycles = plus(4000, plus(times(requests, 64), e.defer_stores ? output : 0));
        return;
      }
      const auto longest = e.defer_stores ? plus(std::max(input, math), output)
                                          : std::max({input, math, output});
      if (!e.replica_bytes) {
        // Independent BRISC and NCRISC ports can hide up to half
        // the serial transfer budget. Cap this at the part of the
        // input path exceeding both concurrent queues.
        const auto concurrent = e.defer_stores ? math : std::max(math, output);
        if (input > concurrent) e.stream_overlap = std::min(input - concurrent, transfer / 2);
      }
      const auto extra = plus(plus(input, math), output) - longest;
      const auto panels = times(slices, round_up_div(reads.blocks, workers));
      // The direct handoff skips the producer's store drain and the
      // consumer's gather startup. Each accounts for half of the fill
      // and drain charge on an independent stream.
      const Count startup = a.consume_words ? 0 : 2000, drain = a.retain_words ? 0 : 2000;
      e.loop_cycles = plus(plus(startup + drain, longest), round_up_div(extra, panels));
      if (!e.replica_bytes && e.defer_stores && sustained_stream(e.mma, workers)) {
        // BRISC stages every 16-column filter panel through the same
        // port that will issue the deferred stores. A depth slice can
        // span two SRAM pages. Even aligned bursts need a command per
        // page, plus four normalization reads for each output block.
        const auto pages = round_up_div(64ull * k, p.stripe);
        const auto requests = plus(times(reads.rhs_panels, pages), times(reads.blocks, 4));
        e.loop_cycles = plus(e.loop_cycles, times(round_up_div(requests, workers), 180));
      }
      return;
    }
    e.loop_cycles = plus(e.loop_cycles, gather);
    if (workers > 1 && a.packed_rhs) {
      // A worker reading its own SRAM page runs DeviceIO::move instead
      // of issuing a NoC transfer. Estimate one such copy on the critical
      // path, bounded by the per-owner traffic and the panel size.
      if (p.actions[a.args[1]].address >= p.local) {
        const Count page = std::min<Count>({p.stripe, 64ull * k, rhs / e.grid});
        e.loop_cycles = plus(e.loop_cycles, times(page, 2));
      }
      if (row_input && !cached && rows > 8 && rows % 8) {
        // One worker must zero every missing row in the last strip.
        // Replace the mean packing cost and skip those pixel gathers.
        const Count missing = 8 - rows % 8;
        const Count fill = times(missing * k, 8);
        const Count mean = times(round_up_div(times(missing * k, peak), strips), 5);
        const Count charged = plus(mean, times(missing * segments, address_cost));
        if (fill > charged) e.loop_cycles = plus(e.loop_cycles, fill - charged);
      }
    }
  } else if (row_input) {
    // Set up row unpack and restore the packer for every depth slice.
    e.loop_cycles = plus(e.loop_cycles, times(peak * slices, 320));
  }
}

// Rank local block cuts conservatively until the graph has selected its
// layouts. In the policy score, price the actual five-hart pipeline. The
// compute floor already includes replay, unpack, pack and normalization.
// NCRISC does not copy activation bytes in a scalar loop, and BRISC may
// store an entire depth panel with a single sequence of page commands.
constexpr void finalize_stream_cost(Estimate& e, const auto& p, int i, const auto& a, Rates rates) {
  const auto& op = p.kernel(i);
  const auto columns = p.width(i);
  const auto channels = p.width(a.args[0]);
  const bool pointwise = op.kh == 1 && op.kw == 1 && !op.ph && !op.pw;
  const bool shift = (a.channel_teams > 1 || (a.replica_bytes && channels == 64)) &&
                     StreamLayout::shift_window(channels, op, columns / a.channel_teams);
  if (!a.replica_bytes) {
    if (shift) {
      // A staged filter can issue only one slice ahead. Its transfers
      // serialize at the shared activation window.
      e.loop_cycles = plus(e.loop_cycles, e.noc_cycles);
    } else {
      e.loop_cycles -= e.stream_overlap;
    }
  } else if (pointwise || (shift && op.sw == 1)) {
    constexpr Count command = 64;  // SramPort page setup and acceptance.
    const auto pages = round_up_div(p.volumes[i] * 4, a.workers * p.stripe);
    const bool contiguous = a.tiled_output ||
                            (a.channel_teams == 1 && columns <= blocking::block(a.blocking, true).columns);
    const auto writes = a.retain_words ? 0 : contiguous ? pages : times(e.stream_strips, 8);
    // A deferred drain waits for every reader. Otherwise only the
    // final block remains after the compute pipeline retires.
    const auto drain = times(a.defer_stores ? writes : round_up_div(writes, e.stream_blocks), command);
    // gather_tiles can combine adjacent pixels into pages. A strided
    // input needs one command per pixel and panel until compacted.
    const bool strided = a.tiled_input && !a.sampled_bytes && (op.sh != 1 || op.sw != 1);
    const auto burst = strided ? StreamLayout::depth * sizeof(float) : p.stripe;
    const auto reads = a.tiled_input || a.sampled_bytes
        ? round_up_div(times(p.volumes[i] / columns, times(channels * 4ull, a.channel_teams)), a.workers * burst)
        : e.stream_reads;
    const auto gather = times(reads, command);
    const auto local = std::max({e.compute_cycles, e.dram_cycles, e.noc_cycles});
    // The first of three window rows fills before horizontal reuse
    // can start. Dense streams have an independent second input bank.
    const auto fill = shift ? plus(4000, round_up_div(gather, 3)) : 0;
    e.loop_cycles = plus(drain, std::max(fill, gather - std::min(gather, local)));
  } else return;
  e.score_kernel(rates);
}

// A linear worker interval can split its first and last columns.
// Each fragment has to gather every depth slice again. When one
// rectangle fits per worker, split strips into equal-size teams,
// then split output columns evenly within each team.
constexpr unsigned try_rectangles(Estimate& winner, const Estimate& initial, auto& p, int i,
                                  ProductWork work, const Traffic& t, Rates rates) {
  auto& a = p.actions[i];
  // Target deep reductions where no activation bank can hold
  // the complete gather. Leave aligned, whole-column cuts intact.
  if (!winner.defer_stores || a.cut_strips != 1 || work.k <= StreamLayout::max_pitch) return 0;
  const auto block = blocking::block(a.blocking, true);
  const Count bands = round_up_div(work.strips, block.rows / 8);
  if (!bands || work.workers % bands) return 0;
  const Count team = work.workers / bands;
  // At least two column tiles per worker, all using strided pack.
  if (work.nt < 2 * team || work.nt > team * (block.columns / 16)) return 0;
  work.peak = round_up_div(work.strips, bands) * round_up_div(work.nt, team);
  blocking::Reads reads{work.rows * team * work.k * 4, bands * work.n * work.k * 4,
                        work.strips * work.nt, work.strips * team, bands * work.nt, {}, work.workers};
  const auto cols = work.nt / team, extra = work.nt % team;
  reads.panels = blocking::panel_counts(cols, cols, (team - extra) * work.strips, (team - extra) * bands) +
                 blocking::panel_counts(cols + 1, cols + 1, extra * work.strips, extra * bands);
  auto trial = initial;
  product_cost(trial, p, i, work, reads, a.blocking, true, rates.fidelity_phases);
  trial.finish(t, work.workers, 1, rates);
  if (trial.defer_stores && !trial.replica_bytes && trial.estimated_cycles < winner.estimated_cycles) {
    winner = trial;
    a.cut_strips = 0;
  }
  return 1;
}

// Trial a channel split only on an eligible resident stream. Every
// worker gets a complete filter shard. It reads that shard once for
// all its spatial strips, at the cost of each team reading the input.
constexpr unsigned try_channel_teams(Estimate& winner, const Estimate& initial, auto& p, int i,
                                     ProductWork work, const Traffic& t, Rates rates) {
  auto& a = p.actions[i];
  const auto& op = p.kernel(i);
  const unsigned workers = work.workers, k = work.k, n = work.n;
  // Below this issue volume a fresh per-team replica costs more
  // than the few filter panels it would replace.
  if (!sustained_stream(winner.mma, workers) || !p.actions[a.args[1]].preload || workers % 10 || workers != initial.grid ||
      k % 16 || n >= 4096 || p.volumes[a.args[1]] != Count(k) * n) return 0;
  // A 288 KiB replica holds four panels at K=1152, two at
  // K=2304 or one at K=4608. The largest Z value is then
  // 3 * (1152 / 16) + 7 = 223, inside the eight-bit field.
  const unsigned channels = p.width(a.args[0]);
  const bool wide = k > 2048;
  unsigned trials = 0;
  // Consider a single tile only for filters too deep for two.
  for (unsigned width : {128u, 64u, 32u, 16u}) {
    if (width == 16 && k <= 2304) continue;
    const bool shift = StreamLayout::shift_window(channels, op, width);
    if (wide && !shift) continue;
    const unsigned limit = (shift ? 288 : 256) * 1024;
    const unsigned teams = n / width, bytes = k * width * 4;
    // A second pass may adjust block height without changing the
    // channel assignment that fixed the residual layout.
    if (a.tiled_input && teams != a.channel_teams) continue;
    // When even a full replica fits, require lower total filter plus
    // activation traffic before trying additional spatial readers.
    if (k == StreamLayout::depth && Count(k) * n * sizeof(float) <= 256 * 1024 &&
        (width != StreamLayout::columns || Count(work.rows) * teams >= Count(n) * workers)) continue;
    if (teams < 2 || teams > workers / 2 || n % width || work.strips < 4 * round_up_div(workers, teams)) continue;
    const bool staged = wide && StreamLayout::staged_filter(channels, op.sw, width);
    if (!staged && (bytes > limit || p.sram_bytes + bytes > p.capacity)) continue;
    const unsigned small = workers / teams, large_teams = workers % teams;
    const auto peak_rows = round_up_div(work.strips, small);
    work.peak = peak_rows * (width / 16);
    // Prefer complete K rows; use smaller blocks to keep pointwise
    // activations contiguous. Avoid redundant trials above peak_rows.
    for (unsigned b : {4u, 7u, 8u, 5u}) {
      const auto rows = blocking::team_block(p, i, b, teams).rows;
      if (rows > 8 && rows / 16 >= peak_rows) continue;
      // Two-page pointwise rows fit in one bank at a strip per
      // block. Larger blocks force two separate gathers per pixel.
      if (op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && !op.ph && !op.pw &&
          k == 2 * StreamLayout::max_pitch && rows > 8) continue;
      // Keep at most eight input pages in a strided 1x1 gather.
      // Shorter bursts let the other bank start unpacking earlier.
      if (op.kh == 1 && op.kw == 1 && op.sw == 2 && k == 2 * StreamLayout::depth && rows > 32)
        continue;
      // In a stride-two window the first tap also fetches the center.
      // Bound that burst to two strips to overlap the following taps.
      // Deep staged filters still require one complete block per worker.
      if (shift && op.sw == 2 && !staged && channels <= 256 && rows > 16) continue;
      if (!StreamLayout::fits(rows, op.kw * channels, op.kh, shift ? channels : StreamLayout::depth)) continue;
      auto blocks = [&](unsigned size) {
        const auto q = work.strips / size, tail = work.strips % size;
        return (size - tail) * round_up_div(q, rows / 8) + tail * round_up_div(q + 1, rows / 8);
      };
      const auto count = (teams - large_teams) * blocks(small) + large_teams * blocks(small + 1);
      // Staging in the output bank requires a single block on every
      // worker and each RHS slice must be read only once.
      if (staged && count != workers) continue;
      blocking::Reads reads{Count(work.rows) * k * teams * 4, Count(bytes) * workers,
                            work.strips * work.nt, work.strips * teams,
                            count * (width / 16), {}, count};
      reads.panels = blocking::panel_counts(width / 16, width / 16, work.strips * teams, count);
      auto trial = initial;
      product_cost(trial, p, i, work, reads, b, true, rates.fidelity_phases, teams);
      if (!trial.stream || (staged && !trial.defer_stores)) continue;
      // Only replicated filters must be fully loaded before compute.
      if (!staged) trial.loop_cycles = plus(trial.loop_cycles, times(round_up_div(bytes, 4096), 320));
      trial.finish(t, workers, 1, rates);
      ++trials;
      if (trial.estimated_cycles < winner.estimated_cycles) {
        winner = trial;
        a.channel_teams = teams;
        a.blocking = b;
        a.cut_strips = 1;
      }
    }
  }
  return trials;
}

// Both halves of a local convolution pair own the same complete strips,
// even if their block heights differ. Include the shorter final band on
// every worker and the busiest worker's complete set of channel tiles.
constexpr void strip_cost(Estimate& e, const auto& p, int i, unsigned index, Rates rates) {
  const auto& a = p.actions[i];
  auto work = product_work(p, i, a.workers);
  const auto b = blocking::block(index, true);
  const Count q = work.strips / a.workers, tail = work.strips % a.workers;
  const Count bands = (a.workers - tail) * round_up_div(q, b.rows / 8) + tail * round_up_div(q + 1, b.rows / 8);
  const Count panels = round_up_div(work.n, b.columns);
  const Count joined = b.columns == 16 ? 0 : work.nt - (work.n % b.columns == 16);
  work.peak = (q + (tail != 0)) * work.nt;
  blocking::Reads reads{work.rows * panels * work.k * 4, bands * work.n * work.k * 4,
                        joined * work.strips, panels * work.strips, bands * work.nt, {}, bands * panels};
  // ConvStream gathers each spatial band just once when all of K
  // fits in the bank, even if several output panels consume it.
  if (panels > 1 && !a.consume_words) {
    reads.input_rows = work.rows;
    reads.input_strips = work.strips;
    reads.input_blocks = bands;
  }
  reads.panels = blocking::panel_counts(work.nt, b.columns / 16, work.strips, bands);
  // The initial estimate charges the output access. A retained output
  // never reaches striped SRAM. Its input and filter transfers still do.
  if (a.retain_words) e.local_bytes = 0;
  product_cost(e, p, i, work, reads, index, true, rates.fidelity_phases);
  e.finish({}, a.workers, 1, rates);
}

// Keep a private, single-use feature map at the end of the producer's
// existing result bank. The next stream reads it in place while using
// only the disjoint prefix of that bank for its own output.
constexpr void try_stream_pair(auto& p, int first, int second, auto& operations,
                               Estimate producer, Estimate consumer, Rates rates) {
  auto& a = p.actions[first];
  auto& b = p.actions[second];
  const auto& conv = p.kernel(second);
  // Both legs dispatch locally to the same grid. No Ethernet command
  // or ownership change can intervene between the two scratch uses.
  if (p.stages != 1 || a.split || b.split || a.stage != b.stage || a.workers != b.workers ||
      a.workers != p.workers[a.stage] || a.consume_words || a.channel_teams != 1 ||
      b.channel_teams != 1 || b.args[0] != first ||
      !p.private_result(first) || p.slots[first].last_use != std::size_t(second) ||
      conv.kh != 1 || conv.kw != 1 || conv.ph || conv.pw || conv.sh != 1 || conv.sw != 1) return;
  const unsigned channels = p.width(first);
  // The producer must pack all channels at once and the consumer
  // must unpack them in one slice. The last strip can be partial.
  if (channels > StreamLayout::columns || channels > StreamLayout::depth) return;
  const Count strips = round_up_div(p.volumes[first] / channels, 8);
  if (strips < a.workers) return;
  const Count retained = round_up_div(strips, a.workers) * 8 * channels;
  constexpr Count capacity = StreamLayout::output_tiles * 128;
  if (retained >= capacity) return;
  a.retain_words = b.consume_words = retained;
  auto choose = [&](int i, Estimate& estimate) {
    const auto& leg = p.actions[i];
    Estimate best{};
    unsigned selected = 0;
    for (unsigned index : {4u, 7u, 8u, 5u}) {
      const auto block = blocking::block(index, true);
      if (blocking::patch_channels(p, i, index, true)) continue;
      auto trial = estimate;
      strip_cost(trial, p, i, index, rates);
      if (!trial.stream || trial.replica_bytes != leg.replica_bytes) continue;
      if (i == second) {
        // In pipelined mode, the second output panel starts at a
        // fixed offset even if the first panel is short.
        const Count occupied = trial.defer_stores ? round_up_div(strips, b.workers) * 8 * p.width(second)
            : StreamLayout::rows * StreamLayout::columns + block.rows * block.columns;
        if (occupied + retained > capacity) continue;
      }
      ++operations[i].alternatives;
      if (!selected || trial.estimated_cycles < best.estimated_cycles) {
        best = trial;
        selected = index;
      }
    }
    estimate = best;
    return selected;
  };
  const unsigned source = choose(first, producer), dest = choose(second, consumer);
  auto& before = operations[first];
  auto& after = operations[second];
  if (!source || !dest ||
      producer.estimated_cycles + consumer.estimated_cycles >= before.estimated_cycles + after.estimated_cycles) {
    a.retain_words = b.consume_words = 0;
    return;
  }
  a.blocking = source;
  b.blocking = dest;
  a.cut_strips = b.cut_strips = 1;
  a.defer_stores = false;
  b.defer_stores = consumer.defer_stores;
  producer.alternatives = before.alternatives;
  consumer.alternatives = after.alternatives;
  before = producer;
  after = consumer;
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
  const auto [q, k, v, scale, mask, unused] = a.args;
  const Count rows = p.nodes[i].dim(p.nodes[i].rank() - 2), width = p.width(i);
  const Count keys = p.nodes[v].dim(p.nodes[v].rank() - 2), depth = p.width(q);
  const Count heads = p.volumes[i] / (rows * width);
  const Count qt = round_up_div(rows, 8), kt = round_up_div(keys, 16);
  const Count pairs = a.causal ? causal_pairs(qt, kt, 1) : qt * kt;
  const Count team = std::max(1ull, a.workers / heads);
  // Each query band starts a fresh team. Its last strip belongs to a
  // busiest worker, whose previous strips are spaced one team apart.
  Count peak = 0, busiest_strips = 0;
  for (unsigned r = 0; r < p.shard_count(i); ++r) {
    const Count first = a.split ? p.row_cut(i, r) / 8 : 0;
    const Count last = a.split ? round_up_div(p.row_cut(i, r + 1), 8) : qt;
    const Count strips = round_up_div(last - first, team);
    busiest_strips = std::max(busiest_strips, strips);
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
  const auto serial = round_up_div(heads, a.workers);
  e.loop_cycles = firmware::flash(peak * serial, busiest_strips * serial, depth, width, !a.transpose_key);
}

// Split V by columns where a single long head leaves many idle workers.
// The producer and consumers overlap across key blocks. Every worker
// participates in each barrier, including those with no active panels.
constexpr void try_flash_teams(Estimate& winner, auto& p, int i, const Traffic& t, Rates rates, unsigned barrier) {
  auto& a = p.actions[i];
  const auto [q, k, v, scale, mask, unused] = a.args;
  const Count chips = p.shard_count(i), width = p.width(i), rows = p.nodes[i].dim(p.nodes[i].rank() - 2);
  if (!a.split || a.causal || mask >= 0 || width % 16 || rows % (8 * chips) ||
      rows * width != p.volumes[i] || (scale >= 0 && p.actions[scale].address < p.local)) return;
  const Count keys = p.nodes[v].dim(p.nodes[v].rank() - 2), depth = p.width(q);
  const Count kt = round_up_div(keys, 16), dt = round_up_div(depth, 16), vt = width / 16;
  const Count strips = rows / (8 * chips), grid = winner.grid;
  const Estimate base = winner;
  unsigned trials = 1;
  for (unsigned peers = 1; peers <= vt && (1 + peers) * strips <= grid; ++peers) {
    ++trials;
    auto trial = base;
    const Count panels = round_up_div(vt, peers), columns = 16 * panels;
    const Count packet = sizeof(FlashTile::Packet) * kt;
    trial.local_bytes = plus(trial.local_bytes, times(rows / 8, packet * peers));
    trial.sync_events = plus(trial.sync_events, kt * barrier);
    trial.max_mma_per_core = std::max(dt, panels) * kt;
    // Charge the longest role on every step, plus pipeline fill/drain
    // and final normalization. Unlike an average over the full grid,
    // this accounts for idle lanes and the producer's serial softmax.
    const Count scores = 8 * 16 * 6, values = 8 * columns;
    const Count scalar = std::max(scores, values) * kt + std::min(scores, values) + values;
    const unsigned active = (1 + peers) * strips;
    trial.scalar_ops = scalar * active * chips;
    trial.loop_cycles = firmware::flash(kt, 1, depth, columns, !a.transpose_key, peers);
    // A producer serves all copies of its packets. Even when the mean
    // endpoint is lightly loaded, its own K stream can set the limit.
    const Count producer = (keys + 8) * depth * 4 + packet * peers;
    const Count consumer = (keys + 8) * columns * 4 + packet;
    trial.finish(t, active, chips, rates, std::max(producer, consumer));
    if (trial.estimated_cycles < winner.estimated_cycles) {
      winner = trial;
      a.workers = active;
      a.value_workers = peers;
    }
  }
  winner.alternatives = trials;
}

// A direct producer/consumer handoff is legal only when each reduction
// worker owns one full strip and each projection worker one output tile.
// Keep the allocation plan and both lifetime barriers, including any
// outstanding filter prefetch between the two commands.
constexpr void try_pooled_projection(auto& p, int i, Estimate mean, Estimate product,
                                     Estimate& before, Estimate& after, Rates rates) {
  auto& a = p.actions[i];
  auto& pool = p.actions[i - 1];
  if (p.stages != 1 || p.collective || a.flash || a.split || pool.split || !a.packed_rhs ||
      !a.row_input || a.broadcast_lhs || a.args[0] != i - 1 || !p.private_result(i - 1) ||
      p.nodes[i - 1].rank() != 2 || p.nodes[i].rank() != 2 || p.nodes[i].dim(0) != 8 ||
      !p.barrier_after(i - 1) || !p.barrier_after(i)) return;
  const unsigned k = p.width(i - 1), tile = pool.spatial_mean_tile;
  const auto area = p.volumes[pool.args[0]] / p.volumes[i - 1];
  const unsigned workers = a.workers, owners = pool.workers;
  if (k > 2048 || k % 256 || area > 64 || 8 * k != owners * tile ||
      workers > owners || workers != (p.width(i) + 15) / 16) return;
  for (int id : {pool.args[0], a.args[1]}) {
    const auto address = p.actions[p.root(id)].address;
    if (address < p.local || address % 64) return;
  }

  // The burst ports issue even local-page reads. Only the private
  // average already owned by the projection worker skips the NoC.
  mean.sync_events = before.sync_events;
  mean.scalar_ops = p.volumes[pool.args[0]];
  mean.local_bytes = mean.scalar_ops * sizeof(float);
  // One burst command per pixel and two extra loop instructions
  // per summed value. Charge one command per RHS page or peer strip
  // and eight ordinary output writes in the projection.
  constexpr unsigned command = 48;
  mean.loop_cycles = area * (2 * tile + command);
  mean.finish({}, owners, 1, rates);
  product.local_bytes += workers * (k * 16 + (owners - 1) * tile) * 4;
  product.mma = after.mma;
  product.max_mma_per_core = k / 16;
  product.replay_words = after.replay_words;
  product.scalar_ops = workers * tile;
  product.loop_cycles = command * (owners - 1 + k / 64) + 8 * 220;
  product.finish({}, workers, 1, rates);
  ++before.alternatives;
  ++after.alternatives;
  if (plus(mean.estimated_cycles, product.estimated_cycles) >= plus(before.estimated_cycles, after.estimated_cycles))
    return;
  mean.alternatives = before.alternatives;
  product.alternatives = after.alternatives;
  before = mean;
  after = product;
  pool.pooled_projection = a.pooled_projection = true;
}

constexpr void other_cost(Estimate& e, const auto& p, int i, unsigned workers) {
  const auto& a = p.actions[i];
  const auto& op = p.nodes[i];
  const auto method = p.steps[i].method;
  const Count n = p.volumes[i], input = p.volumes[a.args[0]];
  const Count lanes = workers * p.shard_count(i);
  const Count values = round_up_div(n, lanes);
  if (p.pool_strip(i) && RgbStem::pooled(p, a.args[0])) {
    const unsigned images = op.dim(0), first_wave = RgbStem::first_wave(images, workers);
    Count halos = 0, peak = 0;
    for (unsigned start = 0; start < images;) {
      const unsigned count = start ? images - start : first_wave;
      Count local_peak = 0;
      for (unsigned j = 0; j < workers; ++j) {
        const auto [first, end] = RgbStem::range(count * RgbStem::stem_width, j, workers);
        if (!(first & 1) && first % RgbStem::stem_width) ++halos;
        if (end & 1) ++halos;
        local_peak = std::max<Count>(local_peak, (end + 1) / 2 - (first + 1) / 2);
      }
      peak += local_peak;
      start += count;
    }
    // Replace the generic FP32 write with the pool's physical output.
    // Its asynchronous port writes even the pages at its own endpoint.
    constexpr Count sample_bytes = RgbStem::pool_sample_bytes;
    e.local_bytes -= n * sizeof(float) - n * sizeof(float) / workers;
    e.local_bytes += n * sample_bytes;
    e.local_bytes += halos * (RgbStem::stem_width + 1) * RgbStem::channels * sample_bytes;
    // Eight 32-lane groups per four pooled pixels. Each group has
    // nine loads with five comparison instructions and eleven other
    // SFPU operations, plus five setup/restore instructions per strip.
    // Double-buffered output writes overlap the next row's reduction.
    e.scalar_ops = n / (4 * 64) * (8 * 65 + 5);
    e.loop_cycles = (first_wave == images ? 2000 : 4000) + peak * (14 * 300 + 400);
    return;
  }
  Count reads = input;
  e.scalar_ops = n;
  if (a.groups) {
    if (!p.norm_capacity && n > 8192 * lanes) reads += 2 * (n - 6144 * lanes);
    e.scalar_ops = (p.norm_capacity ? 5 : 6) * n;
  } else if (method == Method::softmax) {
    const auto width = p.width(i);
    if (width > 1024) reads += n / width * ((width - 1024 + 15) & ~15u);
    e.scalar_ops = 6 * n;
  } else if (method == Method::reduction) {
    e.scalar_ops = input;
  } else if (op.kind == Op::transpose && op.rank() && p.width(i) > 64 && !p.interleave(i)) {
    // DeviceIO::get has 64 lines of 16 words. With a full-line stride
    // and more lines per row than cache slots, assume a miss per value.
    const auto& src = p.nodes[a.args[0]];
    Count stride = 1;
    for (int j = op.axes.begin()[op.rank() - 1] + 1; j < src.rank(); ++j) stride *= src.dim(j);
    if (stride >= 16) reads *= 16;
  } else if (p.pool_strip(i)) {
    const auto& src = p.nodes[a.args[0]];
    const Count h = valid_taps(src.dim(1), op.dim(1), 3, 2, 1);
    const Count w = 9 * (op.dim(2) / 4) - 1 - src.dim(2) % 2;
    reads = times(op.dim(0) * h, w * 64);
    e.scalar_ops = n / 64 * 9;
  } else if (op.kind == Op::pool) {
    reads = e.scalar_ops = times(n, times(op.kh, op.kw));
  } else if (op.kind == Op::exp || op.kind == Op::gelu || op.kind == Op::silu) {
    e.scalar_ops = 8 * n;
  }
  if (a.groups || method == Method::softmax)
    e.loop_cycles = times(values, a.groups ? 36 : 86);
  else if (a.spatial_mean_tile) {
    const Count tile = a.spatial_mean_tile;
    const Count peak = round_up_div(n / tile, lanes);
    // One blocking strip read per pixel and a scalar load, add and
    // store per channel. Initialize and scale each accumulator once.
    e.loop_cycles = times(peak, plus(times(input / n, 288 + 8 * tile), 380 + 8 * tile));
  } else if (method == Method::reduction) e.loop_cycles = firmware::reduction(p, i, values);
  else if (op.kind == Op::transpose) {
    if (const auto planes = p.interleave(i)) {
      const unsigned tile = planes <= 32 ? 512 / planes / 16 * 16 : 512 / planes;
      const Count strips = round_up_div(n / planes / op.dim(0), tile) * op.dim(0);
      e.loop_cycles = plus(times(values, 8), times(round_up_div(strips, lanes), 220 * (planes + 1)));
    } else e.loop_cycles = firmware::transpose(p, i, values);
  } else if (p.pool_strip(i)) {
    // Four spatial outputs share an SFPU max and three input strips.
    e.loop_cycles = plus(40000, times(round_up_div(values, 4 * 64), 7500));
  } else if (op.kind == Op::pool) {
    const Count taps = times(op.kh, op.kw);
    const Count pixels = round_up_div(values, p.width(i));
    e.loop_cycles = plus(times(values, times(12, taps)), times(pixels, times(220, taps + 1)));
  } else if (op.kind == Op::embedding) {
    // One row lookup and pairs of 256-word IO calls per selected row.
    e.loop_cycles = times(round_up_div(input, lanes), 260 + 480 * round_up_div(p.width(i), 256));
  } else if (op.kind == Op::interpolate) {
    // Each depth slice is read once and written to four neighbours.
    const auto pixels = round_up_div(values, 4ull * p.width(i));
    e.loop_cycles = times(pixels, 120 + 1100 * round_up_div(p.width(i), 128));
  } else e.loop_cycles = firmware::pointwise(p, i, values);

  // Elementwise always loads the left strip, reuses identical operands
  // and can cache a trailing right-hand bias of at most one 512-word strip.
  const bool pointwise = !a.groups && method == Method::pointwise;
  // A zero-stride scalar uses io.get, which fetches an entire cache
  // line once on every participating worker, even without tuning.
  const Count scalar_words = 16ull * workers * p.shard_count(i);
  if (pointwise && input == 1) reads = scalar_words;
  else if (pointwise && op.rank() && input == p.width(i)) reads = n;
  e.access(p, a.args[0], times(4, reads));
  const int second = a.args[1];
  if (second < 0 || (pointwise && p.root(second) == p.root(a.args[0]) &&
                     p.nodes[second].same_shape(p.nodes[a.args[0]]))) return;
  Count count = op.kind == Op::embedding ? n : p.volumes[second];
  if (pointwise && count == 1) count = scalar_words;
  else if (pointwise && op.rank() && count == p.width(i))
    count = count > 512 ? n : std::min(n, count * workers * p.shard_count(i));
  e.access(p, second, 4 * count);
}

// Reuse the stage grid but adjust participation within a pointwise
// operation. The launch grid still owns the stripes and all barriers.
constexpr void try_pointwise(Estimate& winner, const Estimate& initial, auto& p, int i, const Traffic& t, Rates rates) {
  auto& a = p.actions[i];
  const auto& op = p.nodes[i];
  const int lhs = a.args[0], rhs = a.args[1];
  if (a.split || a.groups || p.steps[i].method != Method::pointwise || !op.same_shape(p.nodes[lhs])) return;
  const auto n = p.volumes[i];
  unsigned trials = 1;
  auto consider = [&](Estimate& trial, unsigned workers, unsigned tile) {
    trial.finish(t, workers, 1, rates);
    ++trials;
    if (trial.estimated_cycles < winner.estimated_cycles) {
      winner = trial;
      a.workers = workers;
      a.bias_columns = tile;
    }
  };
  if (rhs < 0 || op.same_shape(p.nodes[rhs]) || p.volumes[rhs] == 1) {
    // Small vectors need not leave most of a larger grid idle. Assign
    // at least one 64-byte line to each worker and price the longest
    // strip. Each broadcast scalar fetched via io.get costs a full line.
    const bool scalar = rhs >= 0 && p.volumes[rhs] == 1;
    const unsigned workers = std::min<unsigned>(scalar ? std::min(initial.grid, 32u) : initial.grid, n / 16);
    if (workers > a.workers && n % 16 == 0) {
      auto trial = initial;
      other_cost(trial, p, i, workers);
      trial.scalar_ops = times(trial.scalar_ops / n, round_up_div(n / 16, workers) * 16 * workers);
      consider(trial, workers, 0);
    }
  } else if (op.rank() >= 2 && p.nodes[rhs].rank() && p.nodes[p.root(rhs)].kind == Op::Input &&
             p.actions[rhs].address < p.local && p.width(rhs) == p.width(i) && p.volumes[rhs] == p.width(i)) {
    // Try narrower strips when replicating a channel vector to many
    // teams overloads one DRAM bank. Prefer longer transfers on ties.
    const unsigned width = p.width(i), rows = n / width;
    for (unsigned tile : {64u, 32u, 16u}) {
      // Narrow writes to final outputs or spills would multiply DRAM
      // commands. Keep the original 256-byte minimum for those stores.
      if (width % tile || (tile < 64 && a.address < p.local)) continue;
      const unsigned columns = width / tile, teams = std::min(rows, initial.grid / columns);
      if (!teams || teams == rows) continue;
      const unsigned workers = teams * columns;
      auto trial = initial;
      trial.access(p, lhs, n * 4);
      trial.access(p, rhs, Count(width) * teams * 4);
      trial.scalar_ops = round_up_div(rows, teams) * tile * workers;
      trial.loop_cycles = times(round_up_div(rows, teams), 460 + tile * (op.kind == Op::divide ? 70 : 8));
      consider(trial, workers, tile);
    }
  }
  winner.alternatives = trials;
}
}  // namespace sonic::blackhole
