#pragma once

#include "fusion.hpp"
#include <cstdint>

namespace sonic::blackhole {
using graph::Op;
using graph::Method;
using graph::Node;

// The front end is the same expression table as the CPU compiler. Keep
// hardware decisions here so shared results and requested intermediates are
// visible when deciding whether the score and probability buffers can vanish.
struct Action {
  int args[5]{-1, -1, -1, -1, -1};  // Flash uses Q, K, V, scale and optional mask.
  bool flash{}, divide{}, transpose_key{}, causal{};
  unsigned stage{}, readers{}, address{}, workers{1};
  bool split{}, distributed{};  // Compute on all ranks, keep the result in slices.
  unsigned groups{};  // Nonzero for spatial GroupNorm, before the affine transform.
  int load_before{-1};
  unsigned blocking{};  // Index into the product kernel block shapes.
  unsigned preload{};  // DRAM source for a shared SRAM input, plus one.
};

// Each policy rebuilds ownership, lifetimes and addresses before scoring.
// Single-stage and pipeline policies execute all operations locally per stage.
enum class Policy { baseline, blocked, streaming, single_stage, pipeline, separate_norm, wider_shards };

template <const auto& Model, unsigned Chips, bool Reuse, std::size_t Limit>
struct Graph {
  static constexpr auto& nodes = Model.nodes;
  static constexpr auto& steps = Model.steps;
  static constexpr int size = Model.size;
  static_assert(Chips == 1 || Chips == 4 || Chips == 32);
  Action actions[size]{};
  bool skip[size]{};
  std::size_t volumes[size]{};
  unsigned consumers[size]{};
  int first_reader[size]{};
  unsigned stages{}, length{}, first_stage{};
  bool collective{}, fits{};
  std::array<arena::node, size> slots{};
  static constexpr unsigned cores = Chips == 32 ? 130 : 120;
  static constexpr unsigned local = 0xf0000000u, stripe = 4096;
  // Reserve at least 512 KiB for the image, tile kernels, stack and I/O.
  // The linker verifies their actual sizes against the remaining space.
  static constexpr std::size_t capacity = Limit > 524288 ?
      std::min<std::size_t>(1048576, (Limit - 524288) & ~4095uz) : 0;
  unsigned workers[Chips]{};
  std::size_t dram_bytes{}, sram_bytes{}, cached_input_bytes{};

  constexpr unsigned parallelism(int i) const {
    const auto& op = nodes[i];
    const auto& first = nodes[actions[i].args[0]];
    const auto n = op.rank() ? op.dim(op.rank()-1) : 1;
    const auto volume = volumes[i];
    // A matrix unit owns a whole 8x16 result tile, Flash a whole strip of
    // eight queries. Never split one softmax denominator across workers.
    std::size_t tasks;
    if (op.kind == Op::matmul) {
      const auto m = op.dim(op.rank()-2);
      tasks = volume / m / n * ((m + 7) / 8);
      if (!actions[i].flash) tasks *= (n + 15) / 16;
    } else if (op.kind == Op::convolution) {
      tasks = (volume / n + 7) / 8 * ((n + 15) / 16);
    } else {
      const auto work = steps[i].method == Method::reduction ? first.volume() : volume;
      tasks = std::min(volume, (work + 511) / 512);
      if (steps[i].method == Method::softmax || op.kind == Op::embedding ||
          op.kind == Op::interpolate || op.kind == Op::pool)
        tasks = std::min<std::size_t>(tasks, volume / n);
      if (op.kind == Op::interpolate) tasks = std::min<std::size_t>(tasks, first.volume() / n);
    }
    if (tasks < 4) return 1;
    return std::min<std::size_t>(cores, tasks);
  }

  // Divide M, never K. The resulting contiguous bands can be uploaded and
  // downloaded directly. Convolutions flatten batch and output pixels into M.
  // A partial tile at the end of a matrix must stay in that matrix.
  constexpr unsigned width(int i) const { return nodes[i].dim(nodes[i].rank() - 1); }
  constexpr unsigned row_width(int i) const {
    return actions[i].groups ? actions[i].groups * width(i) : width(i);
  }

  constexpr bool can_split(int i, bool wider = false) const {
    if constexpr (Chips != 32) return false;
    if (actions[i].groups) return true;
    const auto& op = nodes[i];
    if (actions[i].flash || (op.kind != Op::matmul && op.kind != Op::convolution)) return false;
    const auto n = width(i);
    const auto rows = volumes[i] / n;
    if (op.kind == Op::matmul) {
      const auto m = std::size_t(op.dim(op.rank() - 2));
      if (rows != m && m % 8) return false;
    }
    const auto strips = (rows + 7) / 8;
    const auto tiles = strips * ((n + 15) / 16);
    if (strips < Chips) return false;
    // A full grid on every chip is a heuristic. The tuner can also try
    // partial grids and price any extra data movement explicitly.
    if (wider) return tiles > cores;
    if (tiles < Chips * cores) return false;
    // Count potential scatters and gathers before eliding compatible ones.
    // Require at least four depth tiles per exchange. Direct host inputs
    // and terminal result slices never cross an Ethernet link.
    const auto& a = actions[i];
    const int lhs = root(a.args[0]), rhs = root(a.args[1]);
    const unsigned transfers = (nodes[lhs].kind != Op::Input) +
        (rhs != lhs && nodes[rhs].kind != Op::Input) + (a.readers != 0);
    const auto depth = width(a.args[0]) * std::size_t(op.kh) * op.kw;
    return depth >= 64 * transfers;
  }

  constexpr bool has_wider_shards() const {
    if constexpr (Chips == 32)
      for (int i = 0; i < size; ++i)
        if (!skip[i] && !actions[i].split && can_split(i, true)) return true;
    return false;
  }

  constexpr unsigned shard_count(int i) const { return actions[i].split ? Chips : 1; }

  constexpr unsigned row_cut(int i, unsigned rank) const {
    const std::size_t rows = volumes[i] / row_width(i), strips = (rows + 7) / 8;
    return std::min(rows, 8 * (rank * (strips / Chips) + std::min<std::size_t>(rank, strips % Chips)));
  }

  struct Window { unsigned begin, end; };

  constexpr Window result_slice(int i, unsigned rank) const {
    const unsigned pitch = 4 * row_width(i);
    return {row_cut(i, rank) * pitch, row_cut(i, rank + 1) * pitch};
  }

  // A scalar or channel bias may appear on either side of a pointwise
  // expression. Keep the original operand order for subtraction/division.
  constexpr int row_arg(int i) const {
    const auto& a = actions[i];
    return steps[i].method == Method::pointwise && a.args[1] >= 0 && volumes[a.args[1]] > volumes[a.args[0]];
  }
  constexpr int row_source(int i) const { return root(actions[i].args[row_arg(i)]); }
  constexpr int common_source(int i) const {
    const int other = actions[i].args[1 - row_arg(i)];
    return other < 0 ? -1 : root(other);
  }

  constexpr Window source_slice(int i, unsigned rank) const {
    if (steps[i].method == Method::pointwise) return result_slice(i, rank);
    const auto& op = nodes[i];
    const int src = actions[i].args[0];
    const unsigned pitch = 4 * width(src);
    const unsigned first = row_cut(i, rank), last = row_cut(i, rank + 1);
    if (op.kind == Op::interpolate) return {first / 4 * pitch, last / 4 * pitch};
    if (op.kind == Op::matmul) {
      // A broadcast LHS may be needed by several non-adjacent heads.
      if (volumes[src] / width(src) != volumes[i] / width(i))
        return {0, static_cast<unsigned>(volumes[src] * 4)};
      return {first * pitch, last * pitch};
    }
    if (op.kh == 1 && op.kw == 1 && op.sh == 1 && op.sw == 1 && !op.ph && !op.pw)
      return {first * pitch, last * pitch};
    // Include both vertical halos. Horizontal taps never leave the image
    // row. Clamp each side to its own batch, including extreme padding.
    const auto& image = nodes[src];
    const long long h = image.dim(1), w = image.dim(2), oh = op.dim(1), ow = op.dim(2);
    auto edge = [&](unsigned pixel, bool end) {
      const auto row = pixel / ow;
      const auto y = (row % oh) * op.sh - op.ph + (end ? op.kh : 0);
      return static_cast<unsigned>((row / oh * h + std::clamp(y, 0ll, h)) * w * pitch);
    };
    return {edge(first, false), edge(last - 1, true)};
  }

  // Only narrow an upload when every use is covered by this one band.
  constexpr Window input_slice(int i, unsigned rank) const {
    const int use = first_reader[i];
    if (actions[use].split && slots[i].last_use == std::size_t(use) &&
        row_source(use) == i && common_source(use) != i)
      return source_slice(use, rank);
    return {0, static_cast<unsigned>(volumes[i] * 4)};
  }
  constexpr unsigned input_begin(int i, unsigned rank) const { return input_slice(i, rank).begin; }
  constexpr unsigned input_end(int i, unsigned rank) const { return input_slice(i, rank).end; }
  constexpr unsigned output_end(int i, unsigned rank) const {
    const int src = root(i);
    return actions[src].distributed ? result_slice(src, rank).end : 0;
  }

  // A single consumer can exchange directly with the producer. Residuals
  // and requested intermediate outputs retain normal pipeline ownership.
  constexpr bool direct(int i) const {
    return actions[i].readers && slots[i].last_use == std::size_t(first_reader[i]) &&
           (actions[i].split || actions[first_reader[i]].split);
  }

  constexpr unsigned home(int i) const {
    return actions[i].split && direct(i) ? actions[first_reader[i]].stage : actions[i].stage;
  }

  constexpr bool rowwise(int i) const {
    if (skip[i] || steps[i].method != Method::pointwise || nodes[i].rank() < 2) return false;
    if (!nodes[i].same_shape(nodes[actions[i].args[row_arg(i)]])) return false;
    const int other = common_source(i);
    return other < 0 || (nodes[other].kind == Op::Input && volumes[other] <= width(i));
  }

  // With complete rows on each rank, 2x nearest-neighbour expansion
  // produces exactly four output pixels for every local input pixel.
  constexpr bool whole_rows(int i) const {
    const auto& op = nodes[i];
    return op.rank() == 4 && op.dim(0) == 1 && op.dim(1) % Chips == 0 &&
           op.dim(1) * op.dim(2) % (8 * Chips) == 0;
  }

  // Keep the interior rows local for same-size, unit-stride convolutions.
  // Only adjacent ranks can contribute to a halo of at most one band.
  constexpr unsigned halo_bytes(int i) const {
    const auto& op = nodes[i];
    if (op.kind != Op::convolution || !op.ph || op.kh != 2 * op.ph + 1 ||
        op.sh != 1 || op.sw != 1 || !whole_rows(i)) return 0;
    const int x = actions[i].args[0];
    if (nodes[x].dim(1) != op.dim(1) || nodes[x].dim(2) != op.dim(2) ||
        op.ph > op.dim(1) / Chips) return 0;
    const unsigned bytes = op.ph * op.dim(2) * width(x) * 4;
    return bytes % 16 == 0 ? bytes : 0;
  }

  // Check physical byte ranges after resolving reshapes. Both operands of
  // a residual must own the same pixels. A product's RHS is replicated.
  constexpr bool compatible(int i, int use) const {
    const bool row = row_source(use) == i;
    if (!row && (steps[use].method != Method::pointwise || volumes[i] != volumes[use])) return false;
    if (common_source(use) == i && steps[use].method != Method::pointwise) return false;
    // GroupNorm may expose [G,D] as a view of C. Equal pixel pitches
    // imply identical cuts because a reshape preserves the byte count.
    if (halo_bytes(use)) return row_width(i) == width(actions[use].args[0]);
    if (row_width(i) == row_width(use) && volumes[i] == volumes[use] &&
        steps[use].method == Method::pointwise) return true;
    for (unsigned r = 0; r < Chips; ++r) {
      const auto have = result_slice(i, r), need = source_slice(use, r);
      if (need.begin < have.begin || need.end > have.end) return false;
    }
    return true;
  }

  consteval void partition(bool wider) {
    if constexpr (Chips == 32) {
      for (int i = 0; i < size; ++i) {
        if (skip[i] || !can_split(i, wider)) continue;
        collective = actions[i].split = true;
      }
      if (!collective) return;
      // A bias before GroupNorm often feeds a residual branch as well.
      // Scatter once before adding it so both branches own the same rows.
      for (int i = 0; i < size; ++i) {
        if (!actions[i].groups) continue;
        const int src = row_source(i);
        if (rowwise(src) && slots[src].last_use != size && compatible(src, i))
          actions[src].split = true;
      }
      // Carry spatial ownership through affine transforms, residual
      // branches and upsampling. Never expand a broadcast into a row band.
      for (int i = 0; i < size; ++i) {
        if (skip[i] || actions[i].split) continue;
        const bool upsample = nodes[i].kind == Op::interpolate && whole_rows(nodes[i].input());
        const bool residual = steps[i].method == Method::pointwise && actions[i].args[1] >= 0 &&
            nodes[i].same_shape(nodes[actions[i].args[0]]) && nodes[i].same_shape(nodes[actions[i].args[1]]);
        if (!rowwise(i) && !upsample && !residual) continue;
        const int src = row_source(i);
        if (!actions[src].split || slots[src].last_use == size || !compatible(src, i)) continue;
        if (residual) {
          const int other = common_source(i);
          if (!actions[other].split || slots[other].last_use == size || !compatible(other, i)) continue;
        }
        actions[i].split = true;
      }
      for (int i = size; i-- > 0;) {
        if (actions[i].split || !rowwise(i)) continue;
        const int use = first_reader[i];
        if (actions[use].split && slots[i].last_use == std::size_t(use) && row_source(use) == i &&
            nodes[i].same_shape(nodes[actions[use].args[row_arg(use)]]) &&
            compatible(i, use)) actions[i].split = true;
      }
      // Place a short local pipeline near the centre of the chain. Scatters
      // and gathers then reach both ends without traversing all 31 links.
      first_stage = (Chips - stages) / 2;
      for (auto& a : actions) {
        a.stage += first_stage;
        a.readers <<= first_stage;
      }
      stages = Chips;
      for (auto& count : workers) count = cores;
      for (int i = 0; i < size; ++i) {
        auto& a = actions[i];
        if (!a.split) continue;
        a.workers = cores;
        // The small broadcast operand is reused by all local rows.
        // Only the row operand stays sliced across the chips.
        if (steps[i].method == Method::pointwise) {
          const int bias = common_source(i);
          if (bias >= 0 && nodes[bias].kind == Op::Input) shared[bias] = true;
        }
        for (int arg : a.args) {
          if (arg >= 0 && nodes[root(arg)].kind == Op::Input) actions[root(arg)].readers = ~0u;
        }
        a.distributed = !a.readers || slots[i].last_use != size;
      }
      // One incompatible reader requires a conventional gathered copy.
      // Otherwise even a long-lived skip connection stays distributed.
      for (int use = 0; use < size; ++use) {
        if (skip[use]) continue;
        for (int arg : actions[use].args) {
          if (arg < 0) continue;
          const int src = root(arg);
          if (actions[src].distributed && (!actions[use].split || !compatible(src, use)))
            actions[src].distributed = false;
        }
      }
    }
  }

  // Nudge each pipeline cut toward a smaller set of live activations.
  // Disjoint search intervals keep all stages occupied and limit how
  // far work can move from the initial equal-operation partition.
  consteval void reduce_traffic() {
    const unsigned radius = length / (3 * stages);
    if (stages == 1 || !radius) return;
    int order[size]{}, last[size]{};
    bool fixed[size]{};
    unsigned n = 0;
    for (int i = 0; i < size; ++i) {
      if (skip[i]) continue;
      order[n++] = i;
      for (int arg : actions[i].args)
        if (arg >= 0) last[root(arg)] = i;
      if (!actions[i].split) continue;
      // Keep each scatter/gather endpoint fixed. Its distance to the
      // outer ranks is independent of the local pipeline cost below.
      if (!actions[i].distributed) fixed[direct(i) ? first_reader[i] : i] = true;
      const int src = row_source(i);
      if (nodes[src].kind != Op::Input && !actions[src].distributed)
        fixed[direct(src) ? src : i] = true;
    }

    // live[i] is the number of bytes crossing a cut just before i.
    // Count a residual once per hop, even with several later consumers.
    std::size_t live[size]{}, expired[size]{}, bytes = 0;
    for (unsigned j = 0; j < length; ++j) {
      const int i = order[j];
      live[i] = bytes;
      bytes -= expired[i];
      if (last[i] && !actions[i].distributed && !direct(i)) {
        const auto count = arena::detail::align(slots[i].bytes);
        bytes += count;
        expired[last[i]] += count;
      }
    }
    for (unsigned s = 1; s < stages; ++s) {
      const unsigned cut = (s * length + stages - 1) / stages;
      unsigned best = cut;
      for (unsigned j = cut; j < cut + radius && !fixed[order[j]]; ++j)
        if (live[order[j+1]] < live[order[best]]) best = j+1;
      for (unsigned j = cut; j > cut - radius && !fixed[order[j-1]]; --j)
        if (live[order[j-1]] < live[order[best]]) best = j-1;
      for (unsigned j = best; j < cut; ++j) actions[order[j]].stage = s;
      for (unsigned j = cut; j < best; ++j) actions[order[j]].stage = s-1;
    }
    // Rebuild stage-local launch sizes and consumer masks before sizing
    // shared memory. The operation order and lifetimes have not changed.
    for (auto& count : workers) count = collective ? cores : 1;
    for (int i = 0; i < size; ++i)
      actions[i].readers = nodes[i].kind == Op::Input && slots[i].last_use == size ? 1u : 0u;
    for (unsigned j = 0; j < length; ++j) {
      const auto& a = actions[order[j]];
      workers[a.stage] = std::max(workers[a.stage], a.workers);
      for (int arg : a.args) {
        if (arg < 0) continue;
        const int src = root(arg);
        actions[src].readers |= a.split && nodes[src].kind == Op::Input ? ~0u : 1u << a.stage;
      }
    }
  }

  consteval void allocate(std::size_t inputs) {
    std::array<arena::node, size> live{}, spilled{};
    std::size_t room[size]{}, high[Chips]{};
    for (int i = 0; i < size; ++i) {
      if (!slots[i].bytes) continue;
      const auto last = slots[i].last_use;
      if (last < size) {
        // A value crossing a stage boundary has the same logical address
        // on both chips. Physical stripe ownership may differ.
        room[i] = capacity * cores;
        for (unsigned s = actions[i].stage; s <= actions[last].stage; ++s)
          room[i] = std::min(room[i], capacity * workers[s]);
      }
      if (slots[i].bytes <= room[i]) live[i] = slots[i];
      else spilled[i] = slots[i];
    }
    const auto cache = arena::plan<~0uz>(live, 0, Reuse);
    for (int i = 0; i < size; ++i) {
      if (!live[i].bytes) continue;
      auto end = cache.offsets[i] + arena::detail::align(slots[i].bytes);
      if (end > room[i]) {
        spilled[i] = slots[i];
        continue;
      }
      actions[i].address = local + cache.offsets[i];
      for (unsigned s = actions[i].stage; s <= actions[slots[i].last_use].stage; ++s)
        high[s] = std::max(high[s], end);
    }
    auto common_top = [&] {
      if (collective) {
        const auto top = *std::max_element(high, high + Chips);
        for (auto& h : high) h = top;
      }
    };
    common_top();
    // Inputs used across several operations stay resident for the stage.
    // Give operands of a single operation a shorter lifetime. In a stack of
    // projections, the same SRAM can hold a different weight at each layer.
    for (int i = 0; i < size; ++i) {
      auto& a = actions[i];
      if (!shared[i] || nodes[i].kind != Op::Input || slots[i].last_use == size) continue;
      if (Reuse && first_reader[i] == int(slots[i].last_use)) continue;
      std::size_t start = 0, space = capacity * cores;
      for (unsigned s = 0; s < stages; ++s) {
        if (!(a.readers & (1u << s))) continue;
        start = std::max(start, high[s]);
        space = std::min(space, capacity * workers[s]);
      }
      if (!cache_input(i, start, space)) continue;
      if (first_reader[i] == int(slots[i].last_use) && actions[first_reader[i]].split)
        a.load_before = first_reader[i];
      for (unsigned s = 0; s < stages; ++s)
        if (a.readers & (1u << s)) high[s] = start;
    }
    // A collective can read or write a live tensor on any rank. Temporary
    // preloads must start above *every* rank's persistent data.
    common_top();
    auto reserve = [&](unsigned stage, std::size_t bytes) {
      const auto round = workers[stage] * stripe;
      sram_bytes = std::max(sram_bytes, (bytes + round - 1) / round * stripe);
    };
    for (unsigned s = 0; s < stages; ++s) reserve(s, high[s]);
    if constexpr (Reuse) {
      for (int i = 0; i < size; ++i) {
        if (skip[i]) continue;
        const unsigned stage = actions[i].stage;
        auto top = high[stage];
        for (int j : actions[i].args) {
          if (j < 0) continue;
          const int src = root(j);
          if (!shared[src] || nodes[src].kind != Op::Input || actions[src].preload ||
              first_reader[src] != i || slots[src].last_use != std::size_t(i)) continue;
          if (cache_input(src, top, capacity * workers[stage])) actions[src].load_before = i;
        }
        reserve(stage, top);
      }
    }
    const auto dram = arena::detail::try_plan<local>(spilled, inputs, Reuse);
    fits = dram.fits;
    if (!fits) return;
    dram_bytes = dram.required_bytes;
    for (int i = 0; i < size; ++i) {
      if (spilled[i].bytes) actions[i].address = inputs + dram.offsets[i];
      if (root(i) != i) {
        actions[i].address = actions[root(i)].address;
        actions[i].stage = actions[root(i)].stage;
      }
    }
  }
  bool shared[size]{};

  constexpr bool cache_input(int i, std::size_t& start, std::size_t space) {
    const auto bytes = arena::detail::align(volumes[i] * 4);
    if (start + bytes > space) return false;
    auto& a = actions[i];
    a.preload = a.address + 1;
    a.address = local + start;
    start += bytes;
    cached_input_bytes += volumes[i] * 4;
    return true;
  }

  static constexpr int root(int i) {
    return steps[i].method == Method::view ? steps[i].source : i;
  }

  constexpr bool private_result(int i) const {
    return steps[i].output < 0 && consumers[i] == 1;
  }

  // Recognize Composit's NHWC GroupNorm before its final reshape and
  // affine transform. Preserve any observable intermediate or extra use.
  constexpr void group_norm(int i) {
    const auto& out = nodes[i];
    // Two global reductions need enough local work to amortize them.
    // Require a full output strip per rank and 128 FP32 values per worker.
    if (skip[i] || steps[i].method != Method::pointwise || out.kind != Op::divide ||
        out.rank() != 5 || out.dim(0) != 1 || out.dim(1) * out.dim(2) < 8 * Chips ||
        volumes[i] < Chips * cores * 128) return;
    const auto groups = out.dim(3), channels = out.dim(4);
    if (groups % 4 || groups > 64 || channels % 4 || channels > 32) return;
    const int centered = out.input(), denom = out.input(1);
    if (nodes[centered].kind != Op::subtract || nodes[denom].kind != Op::sqrt) return;
    const int data = nodes[centered].input(), mean = nodes[centered].input(1);
    const int sum = nodes[denom].input();
    if (nodes[data].kind != Op::reshape || !out.same_shape(nodes[data]) ||
        nodes[sum].kind != Op::add) return;
    const int src = nodes[data].input(), var = nodes[sum].input(), eps = nodes[sum].input(1);
    const auto& image = nodes[src];
    if (image.rank() != 4 || image.dim(0) != 1 || image.dim(1) != out.dim(1) ||
        image.dim(2) != out.dim(2) || image.dim(3) != groups * channels ||
        nodes[eps].kind != Op::Input || volumes[eps] != 1) return;
    for (int j : {mean, var}) {
      const auto& op = nodes[j];
      if (op.kind != Op::mean || !op.keepdims || op.axes.size() != 3 ||
          op.axes.begin()[0] != 1 || op.axes.begin()[1] != 2 || op.axes.begin()[2] != 4) return;
    }
    const int square = nodes[var].input();
    if (nodes[mean].input() != data || nodes[square].kind != Op::multiply ||
        nodes[square].input() != centered || nodes[square].input(1) != centered ||
        steps[centered].output >= 0 || consumers[centered] != 3) return;
    for (int j : {mean, square, var, sum, denom}) if (!private_result(j)) return;
    for (int j : {mean, centered, square, var, sum, denom}) skip[j] = true;
    actions[i].args[0] = src;
    actions[i].args[1] = eps;
    actions[i].groups = groups;
  }

  constexpr void attention(int i) {
    if (nodes[i].kind != Op::matmul) return;
    const int probs = nodes[i].input(), v = nodes[i].input(1);
    if (steps[probs].method != Method::softmax || !private_result(probs)) return;
    int score = steps[probs].inputs[0], mask = -1, scale = -1;
    const int original = score;
    const bool causal = nodes[original].kind == Op::causal_mask;
    if (causal) score = nodes[original].input();
    const int masked = score;
    if (nodes[score].kind == Op::add) {
      mask = nodes[score].input(1);
      score = nodes[score].input();
    }
    const int scaled = score;
    const bool divide = nodes[score].kind == Op::divide;
    if (divide || nodes[score].kind == Op::multiply) {
      scale = nodes[score].input(1);
      score = nodes[score].input();
      if (!divide && nodes[score].volume() == 1 && nodes[scale].kind == Op::matmul)
        std::swap(score, scale);
      if (nodes[scale].volume() != 1) return;
    }
    // A previous FlashAttention result is no longer a plain Q @ K.
    if (actions[score].flash || nodes[score].kind != Op::matmul || !nodes[score].same_shape(nodes[probs])) return;
    for (int j : {original, masked, scaled, score}) if (!private_result(j)) return;
    // A score reused as its own mask/scale is not an independent operand.
    if (mask == score || mask == scaled || scale == score) return;
    const int q = nodes[score].input();
    int k = nodes[score].input(1);
    const auto& key = nodes[k];
    bool transpose = key.kind == Op::transpose && private_result(k);
    if (transpose) {
      const int rank = key.rank();
      for (int axis = 0; axis < rank; ++axis) {
        const int expected = axis < rank - 2 ? axis : 2 * rank - 3 - axis;
        if (key.axes.begin()[axis] != expected) transpose = false;
      }
    }
    if (transpose) {
      skip[k] = true;
      k = key.input();
    }
    for (int j : {probs, original, masked, scaled, score}) skip[j] = true;
    actions[i] = {{q, k, v, scale, mask}, true, divide, transpose, causal};
  }

  consteval Graph() : Graph(Policy::baseline) {
    if (!fits) arena::detail::SONIC_MEMORY_BUDGET_EXCEEDED();
  }

  consteval explicit Graph(Policy policy) {
    const bool shard = policy != Policy::single_stage && policy != Policy::pipeline;
    for (int i = 0; i < size; ++i) {
      volumes[i] = nodes[i].volume();
      // GCC 14 can zero these sentinels on repeated constexpr construction.
      actions[i] = Action{};
      const auto& step = steps[i];
      skip[i] = !step.materialized();
      for (int j = 0; j < step.count; ++j) {
        actions[i].args[j] = step.inputs[j];
        ++consumers[step.inputs[j]];
      }
    }
    if (Model.fused) for (int i = 0; i < size; ++i) attention(i);
    if constexpr (Chips == 32 && Model.fused)
      if (shard && policy != Policy::separate_norm) for (int i = 0; i < size; ++i) group_norm(i);
    for (bool erased : skip) length += !erased;
    stages = policy == Policy::single_stage ? 1 : std::max(1u, std::min(Chips, length));
    // More than one stage shares a firmware image. Its stage ID selects a
    // statically compiled sequence, connected to the next by Ethernet.
    for (auto& n : workers) n = 1;
    unsigned ordinal = 0;
    std::size_t inputs = 0;
    for (int i = 0; i < size; ++i) {
      auto& action = actions[i];
      if (nodes[i].kind == Op::Input) {
        action.address = inputs;
        inputs = arena::detail::add(inputs, arena::detail::align(nodes[i].volume() * sizeof(float)));
      }
      if (skip[i]) continue;
      action.stage = ordinal++ * stages / length;
      action.workers = parallelism(i);
      workers[action.stage] = std::max(workers[action.stage], action.workers);
      slots[i] = {nodes[i].volume() * sizeof(float), static_cast<std::size_t>(i)};
      for (int j : action.args) {
        if (j < 0) continue;
        const int source = root(j);
        if (!actions[source].readers) first_reader[source] = i;
        actions[source].readers |= 1u << action.stage;
        if ((nodes[i].kind == Op::matmul || nodes[i].kind == Op::convolution) && action.workers > 1)
          shared[source] = true;
        slots[source].last_use = i;
      }
    }
    for (int i = 0; i < size; ++i) {
      if (nodes[i].output < 0) continue;
      const int source = root(i);
      slots[source].last_use = size;
      if (nodes[source].kind == Op::Input) actions[source].readers |= 1u;
    }
    // Integer embedding IDs are bounds checked and stored as one word on chip.
    // All other tensors contain FP32 words. Inputs have fixed independent slots.
    if (shard) partition(policy == Policy::wider_shards);
    reduce_traffic();
    if (policy == Policy::streaming) for (bool& cache : shared) cache = false;
    allocate(inputs);
  }

  constexpr const char* method(int i) const {
    if (actions[i].flash) return "flash_attention";
    if (actions[i].groups) return "group_norm";
    if (skip[i] && steps[i].materialized()) return "inline";
    if (steps[i].method == Method::softmax) return "online_softmax";
    return graph::name(steps[i].method);
  }
};
}  // namespace sonic::blackhole
