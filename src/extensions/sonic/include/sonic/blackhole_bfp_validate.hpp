#pragma once

#include "blackhole_graph.hpp"
#include "blackhole_bfp_order.hpp"
#include "blackhole_stem.hpp"

namespace sonic::blackhole {
namespace folded {

// BfpShard advances to the next whole page, then packs each owner's
// chunks contiguously in local memory. Map its final byte back to the
// original striped allocation, including the partially filled last round.
constexpr bool shard_fits(const auto& p, int i) {
  constexpr unsigned bytes = 144;
  const auto base = p.actions[i].address;
  if (base < p.local || p.volumes[i] % 128) return false;
  const auto first = (std::size_t(base - p.local) + p.stripe - 1) / p.stripe;
  const auto chunks = p.volumes[i] / 128 * folded_tiles_per_pass(p.batch_tiles);
  const ResidualLayout layout(chunks * 128 / p.width(i), p.width(i));
  const auto full = chunks / (8 * p.cores), rest = chunks % (8 * p.cores);
  for (unsigned r = 0; r < p.cores; ++r) {
    const auto n = layout.teams ? layout.owned(r) : full * 8 + std::clamp<int>(int(rest) - int(8 * r), 0, 8);
    if (!n) break;
    const auto last = n * bytes - 1;
    const auto page = first + r + last / p.stripe * p.cores;
    if (page * p.stripe + last % p.stripe >= base - p.local + p.slots[i].bytes) return false;
  }
  return true;
}

template <class Plan>
constexpr bool storage(const Plan& p) {
  // Pinned filters and biases live across every batch tile. The single
  // private replica tail is outside the addressable striped arena.
  struct Range {
    int id;
    std::size_t begin, end, last;
  };
  Range ranges[Plan::size]{};
  int count = 0;
  unsigned tail = 0;
  std::size_t dram = 0, high = 0;
  constexpr int output = Plan::size - 1;
  for (int i = 0; i < output; ++i) {
    const auto& a = p.actions[i];
    const auto& slot = p.slots[i];
    if (p.nodes[i].kind == Op::Input) {
      if ((a.pinned && a.preload != dram + 1) || (i == p.batch_input && a.address != dram)) return false;
      dram += arena::detail::align(p.volumes[i] * sizeof(float) * (i == p.batch_input ? p.batch_tiles : 1));
    }
    if (p.skip[i] && !a.pinned) continue;
    if (a.address < p.local || a.address % 64) return false;
    // The pool stores BF16 panels, the head stores packed means.
    // Both are contiguous, unlike the per-worker BFP8_B shards.
    const auto tiles = folded_tiles_per_pass(p.batch_tiles);
    if (p.nodes[i].kind == Op::pool && p.volumes[i] * tiles * 2 > slot.bytes) return false;
    if (a.spatial_mean_tile && p.volumes[i] / 128 * tiles * 144 > slot.bytes) return false;
    if (!a.pinned) {
      if (!slot.bytes || slot.last_use <= std::size_t(i) || slot.last_use >= std::size_t(p.size)) return false;
      // Validate packed ranges by the final byte on every physical
      // owner, independently of the allocator's rounded reservation.
      if (a.stream || a.local_residual) {
        if (!shard_fits(p, i)) return false;
      } else if (slot.bytes != p.volumes[i] * sizeof(float)) return false;
    }
    tail = std::max(tail, a.replica_bytes);
    const std::size_t start = a.address - p.local;
    const auto end = start + (a.pinned ? a.storage_bytes : slot.bytes);
    for (int j = 0; j < count; ++j) {
      const auto& r = ranges[j];
      if (r.end <= start || end <= r.begin || (!a.pinned && r.last < std::size_t(i))) continue;
      // Only a local add may overwrite an entire operand on its last read.
      if (!a.local_residual || r.last != std::size_t(i) || start != r.begin || end != r.end ||
          (r.id != a.args[0] && r.id != a.args[1])) return false;
    }
    high = std::max(high, end);
    ranges[count++] = {i, start, end, a.pinned ? std::size_t(p.size) : slot.last_use};
  }
  const auto& y = p.actions[output];
  return y.address == dram && p.slots[output].last_use == std::size_t(p.size) &&
         dram + std::size_t(y.storage_bytes) * p.batch_tiles <= p.dram_bytes && p.dram_bytes <= p.local &&
         p.sram_bytes <= p.capacity && tail <= p.sram_bytes && high <= (p.sram_bytes - tail) * p.cores;
}
}  // namespace folded

// The folded emitter replaces whole subgraphs, including the final three
// commands, with layout-specific kernels. Match the scheduled dataflow
// before emitting any firmware. Expression IDs and weight order can vary.
template <class Plan>
consteval bool valid_folded_plan(const Plan& p) {
  constexpr int input = Plan::batch_input, last = Plan::size - 1;
  if (!p.fits || std::size(p.workers) != 1 || p.stages != 1 || p.collective || p.cores != folded_workers ||
      p.workers[0] != p.cores || input < 0 || p.batch_tiles < 2 || p.batch_tiles != Plan::Batch::layout.count ||
      Plan::Batch::layout.width != 8) return false;

  auto shape = [&](int i, graph::Dims dims) {
    return i >= 0 && i < p.size && std::ranges::equal(p.nodes[i].shape, dims);
  };
  if (!shape(input, {8, 3, 224, 224}) || p.actions[input].storage_bytes != 8 * 3 * 224 * 224 * 2) return false;
  int ops[2 + 52 + 16 + 3]{};
  unsigned count = 0, pins = 0, streams = 0, residuals = 0;
  for (int i = 0; i < p.size; ++i) {
    const auto& n = p.nodes[i];
    const auto& a = p.actions[i];
    if (n.integer || n.output != (i == last ? 0 : -1) || a.pinned != bool(a.preload) || a.prefetch_id) return false;
    if (a.pinned) {
      if (n.kind != Op::Input || n.weight_slot < 0 || !a.storage_bytes || a.load_before != -1 ||
          a.readers != 1 || !p.skip[i]) return false;
      ++pins;
    }
    if (p.skip[i]) continue;
    if (count >= std::size(ops) || a.stage || a.split || a.distributed || a.defer_barrier || a.prepare_norm ||
        a.groups || a.channel_chain || a.layer_norm || a.flash || a.pooled_projection ||
        (i < last - 1 && a.workers != p.cores) || p.volumes[i] != n.volume()) return false;
    const int arity = a.convolution >= 0 ? 6 : (n.kind == Op::pool || n.kind == Op::mean ? 1 : 2);
    for (int j = 0; j < 6; ++j) {
      const int arg = a.args[j];
      if (j < arity ? arg < 0 || arg >= i || p.slots[arg].last_use < std::size_t(i) : arg != -1) return false;
    }
    if ((a.convolution >= 0) != (a.stream || count == 0) || a.convolution >= i ||
        a.local_residual != a.residual_relu || (a.local_residual && a.stream) ||
        bool(a.replica_bytes) != a.stream || (a.replica_for >= 0 && !a.local_residual) ||
        bool(a.spatial_mean_tile) != (n.kind == Op::mean)) return false;
    streams += a.stream;
    residuals += a.local_residual;
    ops[count++] = i;
  }
  if (count != std::size(ops) || streams != 52 || residuals != 16 || pins != 2 * 53 + 2) return false;

  auto operand = [&](int id, int consumer, unsigned bytes, bool packed) {
    if (id < 0 || id >= consumer) return false;
    const auto& w = p.actions[id];
    return p.nodes[id].kind == Op::Input && p.nodes[id].weight_slot >= 0 && p.first_reader[id] == consumer &&
           p.slots[id].last_use == std::size_t(consumer) && w.pinned == bool(bytes) && w.storage_bytes == bytes &&
           p.packed_input[id] == packed;
  };
  auto conv = [&](int i, int src, int side, int channels, int k, int stride, bool relu) {
    const auto& a = p.actions[i];
    const auto [x, w, mean, inv, gain, bias] = a.args;
    const bool stem = k == 7;
    if (a.convolution < 0 || !p.skip[a.convolution] || a.stream == stem || !a.packed_rhs || x != src ||
        !shape(i, {8, side, side, channels}) || p.nodes[i].kind != (relu ? Op::relu : Op::add)) return false;
    const auto& op = p.kernel(i);
    if (op.kind != Op::convolution || !op.channels_last || op.inputs.size() != 2 ||
        op.input() != src || op.input(1) != w ||
        !op.same_shape(p.nodes[i]) || op.kh != k || op.kw != k || op.sh != stride || op.sw != stride ||
        op.ph != k / 2 || op.pw != k / 2) return false;
    const unsigned c = p.width(src);
    if (!shape(w, {channels, k, k, c}) || !shape(inv, {channels}) || !p.skip[inv] ||
        !p.actions[inv].prepare_norm) return false;
    const auto& norm = p.actions[inv];
    if (!shape(norm.args[1], {}) || p.nodes[norm.args[1]].kind != Op::Input ||
        !shape(norm.args[0], {channels}) || !operand(norm.args[0], inv, 0, false)) return false;
    for (int id : {mean, gain})
      if (!shape(id, {channels}) || !operand(id, i, 0, false)) return false;
    const auto& filter = p.actions[w];
    const auto block = filter.bfp_columns;
    if (!block || block > 128 || block % 16 || channels % block ||
        !shape(bias, {channels}) || !operand(bias, i, channels + channels / block * 16, false)) return false;
    if (stem)
      return block == 64 && filter.bfp_depth == RgbStem::pooled_pitch &&
             filter.bfp_group_tiles == RgbStem::pooled_pitch / 4 &&
             operand(w, i, RgbStem::pooled_filter_bytes, true);
    const unsigned bytes = k * k * c * channels / 16 * 17;
    if (!operand(w, i, bytes, true) || filter.bfp_group_tiles || filter.bfp_depth != bfp_slice_depth(k, c) ||
        !a.channel_teams || a.channel_teams > p.cores || channels % a.channel_teams ||
        a.replica_bytes != bytes / a.channel_teams) return false;
    const ResidualLayout layout(side * side * 8 * folded_tiles_per_pass(p.batch_tiles), channels);
    if (layout.teams && a.channel_teams != layout.teams) return false;
    const auto width = channels / a.channel_teams;
    if (width % block || width / block * (block + 16) > 320) return false;
    // Spatial expansion and shortcut sampling borrow an input bank.
    // Their source shards retain the packed BFP8_B layout.
    if (k == 3 && p.slots[src].last_use != std::size_t(i)) return false;
    return true;
  };

  const int stem = ops[0], pool = ops[1], t = p.actions[stem].args[0];
  if (!shape(t, {8, 224, 224, 3}) || !p.skip[t] || p.nodes[t].kind != Op::transpose ||
      p.nodes[t].axes.size() != 4 || p.actions[t].args[0] != input || !conv(stem, t, 112, 64, 7, 2, true) ||
      pool != stem + 1 || !shape(pool, {8, 56, 56, 64}) || !p.nodes[pool].channels_last ||
      !RgbStem::pooled(p, stem) || RgbStem::planar_source(p, stem, p.cores) != input) return false;

  int x = pool, side = 56, c = 64, pos = 2;
  for (int blocks : {3, 4, 6, 3}) {
    for (int b = 0; b < blocks; ++b) {
      const int stride = !b && c > 64 ? 2 : 1;
      const int shortcut = b ? x : ops[pos++];
      const int reduce = ops[pos++], spatial = ops[pos++], expand = ops[pos++], sum = ops[pos++];
      if ((!b && !conv(shortcut, x, side / stride, 4 * c, 1, stride, false)) ||
          !conv(reduce, x, side, c, 1, 1, true) || !conv(spatial, reduce, side / stride, c, 3, stride, true) ||
          !conv(expand, spatial, side / stride, 4 * c, 1, 1, false)) return false;
      side /= stride;
      const auto& a = p.actions[sum];
      // Each complete local stripe advances pack L1 Z by eight chunks.
      // Blackhole has an 18-bit byte offset from the packer base.
      const auto chunks = p.volumes[sum] / 128 * folded_tiles_per_pass(p.batch_tiles);
      const auto stripes = (chunks + 8 * p.cores - 1) / (8 * p.cores);
      const ResidualLayout layout(chunks * 128 / (4 * c), 4 * c);
      const auto peak = layout.teams ? layout.owned(0) : stripes * 8;
      if (peak * 144 > (1u << 18)) return false;
      if (!a.local_residual || p.nodes[sum].kind != Op::relu || !shape(sum, {8, side, side, 4 * c}) ||
          a.args[0] != shortcut || a.args[1] != expand) return false;
      for (int id : {shortcut, expand, sum})
        if ((p.actions[id].address - p.local) % (p.stripe * p.cores)) return false;
      if (a.replica_for >= 0 && (a.replica_for != ops[pos] || !p.actions[ops[pos]].stream)) return false;
      x = sum;
    }
    c *= 2;
  }

  // The mean launches the entire head. Both BF16 operands must already
  // be resident, including the zero-padded final 16-column FC panel.
  const int mean = ops[pos++], fc = ops[pos++];
  const auto& m = p.actions[mean];
  const auto& f = p.actions[fc];
  const auto& y = p.actions[last];
  const int w = f.args[1], bias = y.args[1];
  return mean == last - 2 && fc == last - 1 && ops[pos] == last && m.args[0] == x && m.spatial_mean_tile &&
         shape(mean, {8, 2048}) && p.nodes[fc].kind == Op::matmul && f.args[0] == mean &&
         f.packed_rhs && f.row_input && !f.broadcast_lhs && shape(fc, {8, 1000}) &&
         shape(w, {2048, 1000}) && !p.actions[w].bfp_columns && operand(w, fc, 2048 * 1008 * 2, true) &&
         p.nodes[last].kind == Op::add && y.args[0] == fc && shape(last, {8, 1000}) && shape(bias, {1000}) &&
         !p.actions[bias].bfp_columns && operand(bias, last, 1000 * 2, false) &&
         y.storage_bytes == 8 * 1000 * 2 && folded::storage(p);
}
}  // namespace sonic::blackhole
