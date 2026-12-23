#pragma once

#include "blackhole_estimate.hpp"
#include "blackhole_report.hpp"
#include "blackhole_prefetch.hpp"
#include "blackhole_layout.hpp"
#include "blackhole_batch_cost.hpp"
#include "blackhole_precision.hpp"
#ifdef SONIC_BFP8_FOLDED
#include "blackhole_bfp_validate.hpp"
#include "blackhole_folded_cost.hpp"
#include "blackhole_folded_noc.hpp"
#endif

namespace sonic::blackhole {

// The candidate's product shapes depend only on placement. Compute all
// worker cuts once, independently of the rate model and the two unpack
// modes. These tables exist only during constant evaluation.
struct ProductChoices {
  struct Team {
    ProductWork work;
    blocking::Reads footprints[blocking::count];
  };
  Team teams[3];  // Original grid, half grid and quarter grid.
  unsigned count, blocks;
};

template <class Plan>
consteval auto product_choices(const Plan& plan, Policy policy) {
  constexpr auto products = std::ranges::count_if(Plan::expressions, [](const auto& n) {
    return n.kind == Op::matmul || n.kind == Op::convolution;
  });
  std::array<ProductChoices, products> result{};
  if (!plan.fits) return result;
  blocking::Footprints cache;
  unsigned next = 0;
  for (int i = 0; i < Plan::size; ++i) {
    const auto& a = plan.actions[i];
    const auto kind = plan.kernel(i).kind;
    if (plan.skip[i] || a.flash || (kind != Op::matmul && kind != Op::convolution)) continue;
    const auto layout = blocking::window_layout(plan, i);
    auto& choices = result[next++];
    choices.blocks = policy == Policy::baseline ? 1 : !a.packed_rhs ? blocking::ordinary_count :
                     a.convolution >= 0 ? blocking::count : blocking::packed_count;
    for (unsigned w = a.workers; ; w = (w + 1) / 2) {
      auto& team = choices.teams[choices.count++];
      team.work = product_work(plan, i, w);
      const auto* reads = team.work.footprints(cache, choices.blocks, layout);
      for (unsigned b = 0; b < choices.blocks; ++b) team.footprints[b] = reads[b];
      // Collectives have fixed barrier participation.
      if (policy == Policy::baseline || a.split || w <= (a.workers + 3) / 4) break;
    }
  }
  return result;
}

// The allocator owns the launch grid, which also determines the SRAM
// stripe owners. Only change participation inside an operation's grid.
template <class Plan>
struct Candidate {
  Plan plan;
  Policy policy;
  Estimate total{}, operations[Plan::size]{};
  Traffic network{};
  Roofline roofline{};

  static constexpr const char* name(Policy policy) {
    constexpr const char* names[]{"baseline", "blocked", "streaming", "single_stage", "pipeline", "separate_norm", "wider_shards", "shard_flash",
                                    "fused_stage", "fused_shards", "conv_norm", "image_tiles"};
    return names[static_cast<unsigned>(policy)];
  }

  // Charge a cached input only at its first use on each rank. Single-use
  // row operands are preloaded by band, including any convolution halos.
  constexpr unsigned preload(Estimate& e, int i, unsigned* loaded) const {
    const auto& a = plan.actions[i];
    unsigned barriers = 0;
    for (int arg : a.args) {
      if (arg < 0) continue;
      const int id = plan.root(arg);
      const auto& input = plan.actions[id];
      if (!input.preload) continue;
      const unsigned ranks = (a.split ? ~0u : 1u << a.stage) & ~loaded[id];
      if (!ranks) continue;
      loaded[id] |= ranks;
      if (a.split && input.load_before == i) ++barriers;
      else barriers = std::max(barriers, 1u);
      const Count span = plan.volumes[id] * 4;
      if (a.split && input.load_before == i && plan.row_source(i) == id && plan.row_only(i)) {
        for (unsigned r = 0; r < plan.stages; ++r) {
          const auto band = plan.source_slice(i, r);
          const auto bytes = band.end - band.begin;
          if (bytes) e.dram(false, input.preload - 1 + band.begin, bytes, bytes);
        }
      } else {
        const unsigned copies = std::popcount(ranks);
        e.dram(false, input.preload - 1, span, span * copies);
        if (plan.packed_input[id]) e.packed_ports(input.preload - 1, input.address, span, copies);
      }
    }
    return barriers;
  }

  consteval Candidate(const Plan& placement, Policy policy, Rates rates, const auto& products)
      : plan(placement), policy(policy) {
    if (!plan.fits) return;
#ifdef SONIC_BFP8_FOLDED
    if (policy != Policy::image_tiles || plan.stages != 1 || plan.batch_tiles < 2) {
      plan.fits = false;
      return;
    }
#endif
    unsigned loaded[Plan::size]{};
    unsigned next_product = 0, replica_bytes = 0;
    NormRun<Plan::cores> prep;
    int previous = -1;
    Estimate previous_initial, mean_initial;
    std::array<Estimate, Plan::size> before_team{};
    for (int i = 0; i < Plan::size; ++i) {
      if (plan.skip[i]) continue;
      auto& a = plan.actions[i];
      Estimate initial;
      const auto t = traffic(plan, i, [&](int id, bool write, std::size_t offset, std::size_t bytes) {
        initial.dram(write, plan.actions[id].address + offset, bytes, bytes);
      });
      network += t;
      initial.grid = plan.workers[a.stage];
      const unsigned grid = initial.grid;
      const unsigned cached = preload(initial, i, loaded);
      if (a.spatial_mean_tile) mean_initial = initial;
      if (!a.local_residual) initial.access(plan, i, plan.volumes[i] * 4, true);
      const unsigned barrier = firmware::barrier_events(grid);
      initial.sync_events = barrier * (plan.barrier_after(i) + cached + (t.commands != 0));
      // GroupNorm preserves the four-way reduction order for FP32 sums.
      if (a.groups) initial.sync_events += 8 * ((std::bit_width(3 * (grid - 1) + 1) - 1) / 2);
      auto& winner = operations[i];
      const auto kind = plan.kernel(i).kind;
      const auto chips = plan.shard_count(i);
      if (a.prepare_norm) {
        prepare_cost(winner, initial, plan, i, t, rates);
        if (cached || t.commands) prep = {};
        prep.schedule(a, winner, rates);
      } else if (a.residual_relu) {
        winner = initial;
        residual_cost(winner, plan, i);
        winner.finish(t, a.workers, chips, rates);
      } else if (a.channel_chain) {
        if (!channel_cost(winner, initial, plan, i, t, rates)) {
          plan.fits = false;
          return;
        }
      } else if (a.flash || (kind != Op::matmul && kind != Op::convolution)) {
        winner = initial;
        if (a.flash) flash_cost(winner, plan, i);
        else if (a.layer_norm) layer_norm_cost(winner, plan, i);
        else other_cost(winner, plan, i, a.workers);
        winner.finish(t, a.workers, chips, rates);
        if (a.flash && a.split) try_flash_teams(winner, plan, i, t, rates, barrier);
        if (policy != Policy::baseline && !a.flash && !a.groups && !a.layer_norm) {
          try_pointwise(winner, initial, plan, i, t, rates);
          try_sfpu(winner, initial, plan, i, t, rates);
        }
      } else {
        const auto& choices = products[next_product++];
        unsigned trials = 0;
        for (unsigned j = 0; j < choices.count; ++j) {
          const auto& [work, footprints] = choices.teams[j];
          const unsigned w = work.workers;
          for (unsigned b = 0; b < choices.blocks; ++b) {
            auto reads = footprints[b];
            reads.lhs *= work.k;
            reads.rhs *= work.k;
            for (unsigned mode = a.convolution >= 0; mode <= unsigned(policy != Policy::baseline); ++mode) {
              auto trial = initial;
              product_cost(trial, plan, i, work, reads, b, mode != 0, rates.fidelity_phases);
              trial.finish(t, w, chips, rates);
              // Padded final panels can make the projection DRAM bound.
              // Break a tie by removing dummy rows and scalar packing.
              const bool less_packing = a.packed_rhs && work.n % 16 &&
                  trial.estimated_cycles == winner.estimated_cycles && trial.scalar_ops < winner.scalar_ops;
              if (!trials || trial.estimated_cycles < winner.estimated_cycles || less_packing) {
                winner = trial;
                a.workers = w;
                a.blocking = b;
                a.row_input = mode != 0;
                a.broadcast_lhs = a.row_input && work.broadcast_lhs();
              }
              ++trials;
            }
          }
        }
        // Revisit the selected stream with cuts aligned to complete
        // columns. Charge the actual peak tile count, including extra
        // work on the busiest worker, against the reduced panel reads.
        if (winner.defer_stores) {
          auto work = choices.teams[0].work;
          const auto height = blocking::block(a.blocking, true).rows / 8;
          const auto peak = round_up_div(work.peak, height) * height;
          if (height > 1 && work.strips % height == 0 && work.peak % height != 0 &&
              peak <= StreamLayout::output_tiles && work.strips * work.nt >= work.workers * height) {
            work.peak = peak;
            const auto reads = blocking::reads(work.rows, work.k, work.n, work.workers, true, a.blocking, {}, height);
            auto aligned = initial;
            product_cost(aligned, plan, i, work, reads, a.blocking, true, rates.fidelity_phases);
            aligned.finish(t, work.workers, chips, rates);
            if (aligned.defer_stores && aligned.estimated_cycles < winner.estimated_cycles) {
              winner = aligned;
              a.cut_strips = height;
            }
            ++trials;
          }
        }
        if (winner.stream && !winner.replica_bytes)
          trials += try_rectangles(winner, initial, plan, i, choices.teams[0].work, t, rates);
        // The serial window cache saves activation reads, but has to
        // reload a large filter. Also try splitting resident filters
        // across teams and gathering their activations asynchronously.
        const bool cached = a.convolution >= 0 && a.row_input && a.workers == grid &&
                            plan.stages == 1 && blocking::patch_channels(plan, i, a.blocking, true);
        // A filter that fits in full can still be cheaper to partition.
        // One depth panel then feeds every output of a channel team.
        const auto& work = choices.teams[0].work;
        const bool panel = winner.stream && work.k == StreamLayout::depth &&
                           work.n >= 2 * StreamLayout::columns && work.n % StreamLayout::columns == 0;
        if (((winner.stream || cached) && !winner.replica_bytes) || panel)
          trials += try_channel_teams(winner, initial, plan, i, choices.teams[0].work, t, rates);
        // Four strips share a filter unpack. A shallow expansion can
        // keep its complete activation in one bank across output panels.
        const bool contraction = work.n == StreamLayout::columns && work.k > work.n &&
                                 work.k % StreamLayout::depth == 0;
        const bool expansion = work.n > StreamLayout::columns && work.n % StreamLayout::columns == 0 &&
                               work.k < StreamLayout::depth;
        if (winner.stream && winner.replica_bytes && a.channel_teams == 1 && (contraction || expansion) &&
            work.strips >= 4 * work.workers && plan.kernel(i).kh == 1 && plan.kernel(i).kw == 1) {
          constexpr unsigned index = 8;
          static_assert(blocking::block(index, true).rows == 32 &&
                        blocking::block(index, true).columns == StreamLayout::columns);
          auto trial = initial;
          strip_cost(trial, plan, i, index, rates);
          ++trials;
          // A replicated expansion overlaps stores with the following
          // panel. Compare both cuts with that overlap included, keeping
          // their original estimates for graph-wide layout selection.
          auto score = [&](Estimate cost, unsigned block) {
            if (expansion) {
              auto cut = a;
              cut.blocking = block;
              cut.replica_bytes = cost.replica_bytes;
              cut.defer_stores = cost.defer_stores;
              finalize_stream_cost(cost, plan, i, cut, rates);
            }
            return cost.estimated_cycles;
          };
          if (trial.stream && trial.replica_bytes == winner.replica_bytes &&
              score(trial, index) < score(winner, a.blocking)) {
            a.blocking = index;
            a.cut_strips = StreamLayout::spatial_cut;
            winner = trial;
          }
        }
        winner.alternatives = trials;
      }
      if (i && kind == Op::matmul && plan.actions[i - 1].spatial_mean_tile)
        try_pooled_projection(plan, i, mean_initial, initial, operations[i - 1], winner, rates);
      // The input's DRAM range has graph lifetime. Drop the private
      // transpose only after selecting its direct planar consumer.
      if (RgbStem::pooled(plan, i) && RgbStem::planar_source(plan, i, a.workers) >= 0)
        plan.skip[a.args[0]] = true;
      if (a.channel_teams > 1 && winner.replica_bytes) before_team[i] = initial;
      a.defer_stores = winner.defer_stores;
      a.stream = winner.stream;
      if (winner.replica_bytes) {
        a.replica_bytes = winner.replica_bytes;
        replica_bytes = std::max(replica_bytes, winner.replica_bytes);
      }
      if (a.stream && previous >= 0)
        try_stream_pair(plan, previous, i, operations, previous_initial, initial, rates);
      previous = a.stream ? i : -1;
      if (a.stream) previous_initial = initial;
    }
    // A local pair can change the schedule of both adjacent streams.
    select_stream_layout(plan);
    for (int i = 0; i < Plan::size; ++i) {
      if (plan.skip[i]) continue;
      // Tiling is a graph-wide decision. Revisit the spatial cut
      // only after all residual branches agree on the layout.
      auto& a = plan.actions[i];
      if (a.tiled_input && a.channel_teams > 1 && a.replica_bytes &&
          plan.width(a.args[0]) == StreamLayout::max_pitch && plan.kernel(i).sh == 1 && plan.kernel(i).sw == 1) {
        auto& op = operations[i];
        const auto work = product_work(plan, i, a.workers);
        const auto previous_trials = op.alternatives;
        const auto added = try_channel_teams(op, before_team[i], plan, i, work, {}, rates);
        op.alternatives = previous_trials + added;
        a.defer_stores = op.defer_stores;
      }
      if (a.stream) finalize_stream_cost(operations[i], plan, i, a, rates);
      if (const auto bytes = plan.actions[i].sampled_bytes) {
        // Compaction precedes the projection and has its own barrier.
        Estimate gather;
        gather.grid = plan.actions[i].workers;
        gather.local_bytes = bytes;
        gather.sync_events = firmware::barrier_events(gather.grid);
        gather.finish({}, gather.grid, 1, rates);
        auto& op = operations[i];
        // The phase runs serially. Keep the portion of its transfer
        // hidden by the combined resource maximum in the serial cost.
        const Count before = std::max({op.compute_cycles, op.dram_cycles, op.noc_cycles});
        op.accumulate(gather);
        const Count after = std::max(before, op.noc_cycles);
        const Count serial = gather.noc_cycles - (after - before);
        const Count cost = Cost::firmware_cost(serial, rates);
        op.firmware_cycles = plus(op.firmware_cycles, cost);
        op.estimated_cycles = plus(op.estimated_cycles - serial, cost);
      }
    }
    // All replicas share one tail reservation. A barrier separates uses.
#ifdef SONIC_BFP8_WEIGHTS
    replica_bytes = compact_filters(plan, operations, rates);
    if (!plan.fits) return;
#endif
    plan.sram_bytes += replica_bytes;
    if constexpr (Plan::Batch::layout.count > 1) {
      if (plan.batch_tiles > 1) batch_cost(plan, operations, rates);
      if (!plan.fits) return;
    }
    for (int i = 0; i < Plan::size; ++i) {
      if (plan.skip[i]) continue;
      total.accumulate(operations[i]);
      roofline.add(operations[i], plan.shard_count(i), plan.actions[i].workers, rates);
    }
    total.busiest_link_bytes = network.busiest_link_bytes;
    roofline.aggregate(total, std::size(plan.workers), plan.stages, Plan::cores, rates, total.secondary_reads());
  }
};

template <class Plan, Rates rates, bool Tune, unsigned Rejected = 0, bool Resident = false>
struct Search {
  // Placement, operand traffic and scoring are independent constant expressions.
  // Each gets the compiler's normal evaluation budget. Keep alternatives
  // uninstantiated on the default path.
  template <Policy P>
  static constexpr Plan placement{P};
  template <Policy P>
  static constexpr auto products = product_choices(placement<P>, P);
  template <Policy P>
  static constexpr Candidate<Plan> trial{placement<P>, P, rates, products<P>};

  static constexpr auto options = [] consteval {
    constexpr auto& base = trial<Policy::baseline>;
    std::array<const Candidate<Plan>*, 12> list{&base};
    if constexpr (Tune) {
      list[1] = &trial<Policy::blocked>;
      if constexpr (Plan::fuse && Plan::Batch::layout.count > 1) list[11] = &trial<Policy::image_tiles>;
      if constexpr (base.plan.cached_input_bytes) list[2] = &trial<Policy::streaming>;
      if constexpr (base.plan.stages > 1) list[3] = &trial<Policy::single_stage>;
      if constexpr (base.plan.collective) list[4] = &trial<Policy::pipeline>;
      if constexpr (std::ranges::any_of(base.plan.actions, [](const auto& a) { return a.groups != 0; }))
        list[5] = &trial<Policy::separate_norm>;
      if constexpr (base.plan.has_wider_shards()) list[6] = &trial<Policy::wider_shards>;
      if constexpr (base.plan.has_sharded_flash()) list[7] = &trial<Policy::shard_flash>;
      // Retain the same placements without fusion. Tight L1 budgets,
      // small tensors or different rates can favor separate operations.
      if constexpr (Plan::fuse && std::ranges::any_of(Plan::expressions, [](const auto& op) {
        if (op.rank() < 2) return false;
        if (op.kind == Op::mean) return Plan::expressions[op.input()].kind == Op::transpose;
        if (op.kind == Op::divide) return Plan::expressions[op.input()].kind == Op::subtract;
        if (op.kind == Op::add) return Plan::expressions[op.input()].kind == Op::multiply;
        return (op.kind == Op::relu || op.kind == Op::gelu || op.kind == Op::silu) &&
               Plan::expressions[op.input()].kind == Op::add;
      })) {
        list[8] = &trial<Policy::fused_stage>;
        if constexpr (std::ranges::any_of(placement<Policy::fused_stage>.actions, [](const auto& a) {
          return a.channel_chain && a.args[4] >= 0 && Plan::expressions[a.args[0]].kind == Op::convolution;
        })) list[10] = &trial<Policy::conv_norm>;
        if constexpr (base.plan.collective || base.plan.has_wider_shards() || base.plan.has_sharded_flash())
          list[9] = &trial<Policy::fused_shards>;
      }
    }
    return list;
  }();

  // Only the linker can give the exact code size. On a failed link,
  // reconsider the remaining policies without changing their scores.
  static constexpr unsigned bit(const Candidate<Plan>& c) {
    return 1u << static_cast<unsigned>(c.policy);
  }

  static constexpr bool feasible(const Candidate<Plan>& c) {
    return c.plan.fits && !(Rejected & bit(c));
  }

  static constexpr auto& best = *[] consteval {
    const Candidate<Plan>* winner = nullptr;
    for (const auto* c : options)
      if (c && feasible(*c) && (!winner || c->total.estimated_cycles < winner->total.estimated_cycles)) winner = c;
    if (!winner) arena::detail::SONIC_MEMORY_BUDGET_EXCEEDED();
    return winner;
  }();

  static constexpr auto scheduled = [] consteval {
    if constexpr (best.plan.batch_tiles > 1) {
      auto p = best.plan;
      p.resident = Resident;
      return prefetch_plan(p, p.batch_arena);
    } else if constexpr (Resident) return prefetch_plan(pin_inputs(best.plan), best.plan.sram_bytes);
    else return prefetch_plan(best.plan);
  }();

  static constexpr Count shared_inputs = [] consteval {
    Count bytes = 0;
    for (int i = 0; i < Plan::size; ++i)
      if (scheduled.actions[i].pinned) bytes += scheduled.input_bytes(i);
    return bytes;
  }();
  static constexpr Count pinned = Resident ? shared_inputs : 0;
  static_assert(shared_inputs <= best.total.dram_read_bytes && shared_inputs <= best.total.noc_bytes);
#ifdef SONIC_BFP8_FOLDED
  // Charge the exact transfers only after placement. The generic search
  // score still ranks the full set of candidates before the folded layout
  // has been validated. No counting code is emitted on device.
  static constexpr bool valid = valid_folded_plan(scheduled);
  static constexpr auto traffic = [] consteval {
    if constexpr (valid) return folded_noc::count(scheduled, best.operations);
    else return folded_noc::Traffic<Plan::size>{};
  }();
  static constexpr Count prepare_noc = shared_inputs + folded_noc::barrier;
  static constexpr Count cold_noc = traffic.warm.total() + prepare_noc;
  static constexpr Count forward_noc = Resident ? traffic.warm.total() : cold_noc;
  static_assert(!valid || traffic.warm.dram + shared_inputs == best.total.dram_read_bytes + best.total.dram_write_bytes);
  static_assert([] consteval {
    Count total = 0;
    for (const auto bytes : traffic.prepare) total += bytes;
    return !valid || total == prepare_noc;
  }());
  static constexpr auto filters = folded_filters(scheduled);
  static constexpr bool calibrated = valid && folded_cost::calibrated(rates, scheduled.batch_tiles, Plan::cores);
  static constexpr auto warm = [] consteval {
    if constexpr (calibrated) return folded_cost::predict(scheduled, best.operations);
    else return folded_cost::Prediction<Plan::size>{};
  }();
  static constexpr auto pipeline = [] consteval {
    if constexpr (calibrated) return folded_cost::predict<folded_cost::Profile::pipeline>(scheduled, best.operations);
    else return folded_cost::Prediction<Plan::size>{};
  }();
#endif

  static constexpr auto launch_roofline = [] consteval {
    auto result = best.roofline;
#ifdef SONIC_BFP8_FOLDED
    traffic.issue(result.issue, cold_noc, rates);
#endif
    return result;
  }();
  static constexpr auto forward_issue = [] consteval {
    auto result = launch_roofline.issue;
    result.aggregate(best.total, scheduled.stages, Plan::cores, rates, pinned);
#ifdef SONIC_BFP8_FOLDED
    traffic.issue(result, forward_noc, rates);
#endif
    return result;
  }();

  static void write_selected_cost(std::ostringstream& out, Cost cost, int i = -1) {
#ifdef SONIC_BFP8_FOLDED
    const auto& bytes = i < 0 ? traffic.warm : traffic.operations[i];
    const auto init = i < 0 ? prepare_noc : traffic.prepare[i];
    out << "\"search_noc_bytes\":" << cost.noc_bytes;
    if (i >= 0) out << ",\"max_mvmul_per_core\":" << traffic.max_mvmul[i];
    bytes.report(out);
    cost.noc_bytes = bytes.total() + init;
    out << ",\"prepare_noc_bytes\":" << init
        << ",\"forward_noc_bytes\":" << (Resident ? bytes.total() : cost.noc_bytes) << ",";
#else
    (void)i;
#endif
    write_cost(out, cost);
  }

  static consteval unsigned next_search() {
    for (const auto* c : options)
      if (c && c != &best && feasible(*c)) return Rejected | bit(best);
    return 0;
  }

  static std::string report() {
    std::ostringstream out;
    out << "{";
    write_selected_cost(out, best.total);
#ifdef SONIC_BFP8_FOLDED
    if constexpr (calibrated)
      out << ",\"warm_calibration\":\"folded_b16_sim_v4\",\"warm_estimated_cycles\":" << warm.total
          << ",\"warm_pipeline_estimated_cycles\":" << pipeline.total;
    out << ",\"batch_tiles_per_pass\":" << folded_tiles_per_pass(scheduled.batch_tiles)
        << ",\"mvmul\":" << traffic.mvmul;
#endif
    write_roofline(out, launch_roofline);
    if constexpr (scheduled.batch_tiles > 1)
      out << ",\"batch_tiles\":" << scheduled.batch_tiles << ",\"batch_tile_size\":" << Plan::Batch::layout.width
          << ",\"batch_shared_input_bytes\":" << shared_inputs;
    out << ",\"selected\":\"" << best.name(best.policy) << "\",\"baseline_cycles\":";
    if (feasible(*options[0])) out << options[0]->total.estimated_cycles;
    else out << "null";
    out << ",\"idle_mma_slots\":" << best.total.idle_mma_slots;
    auto banks = [&](const char* key, const auto& values) {
      out << ",\"" << key << "\":[";
      for (unsigned b = 0; b < 8; ++b) out << (b ? "," : "") << values[b];
      out << "]";
    };
    banks("dram_read_bytes_per_bank", best.total.reads);
    banks("dram_read_bytes_port1_per_bank", best.total.port1);
    banks("dram_write_bytes_per_bank", best.total.writes);
    out << ",\"candidates\":[";
    for (const auto* c : options) {
      if (!c) continue;
      if (c != options[0]) out << ",";
      out << "{\"name\":\"" << c->name(c->policy) << "\",\"stages\":" << c->plan.stages
          << ",\"sram_bytes_per_core\":" << c->plan.sram_bytes << ",\"dram_bytes\":" << c->plan.dram_bytes
          << ",\"feasible\":" << (feasible(*c) ? "true," : "false,");
      if (c->plan.batch_tiles > 1)
        out << "\"batch_tiles\":" << c->plan.batch_tiles << ",\"batch_tile_size\":" << Plan::Batch::layout.width << ",";
      if (Rejected & bit(*c)) out << "\"rejected\":\"l1_bytes\",";
      if (c->plan.fits) {
        if (c == &best) {
          write_selected_cost(out, c->total);
          write_roofline(out, launch_roofline);
        } else {
          write_cost(out, c->total);
          write_roofline(out, c->roofline);
        }
      } else out << "\"estimated_cycles\":null";
      out << "}";
    }
    out << "],\"serial_commands\":" << best.network.serial_commands
        << ",\"controller_copy_bytes\":" << best.network.controller_bytes
        << ",\"links\":[";
    bool comma = false;
    for (unsigned j = 0; j < std::size(best.network.links); ++j) {
      const auto& link = best.network.links[j];
      if (!link.commands) continue;
      if (comma) out << ",";
      comma = true;
      out << "{\"from_stage\":" << j / 2 + (j & 1) << ",\"to_stage\":" << j / 2 + 1 - (j & 1)
          << ",\"payload_bytes\":" << link.payload_bytes << ",\"wire_bytes\":" << link.wire_bytes
          << ",\"commands\":" << link.commands << ",\"acknowledgments\":" << link.acknowledgments << "}";
    }
    out << "],\"prefetches\":[";
    comma = false;
    const auto& plan = scheduled;
    for (int i = 0; i < Plan::size; ++i) {
      const auto& a = plan.actions[i];
      if (!a.prefetch_id) continue;
      if (comma) out << ",";
      comma = true;
      out << "{\"input\":" << i << ",\"issue_before\":" << a.prefetch_at
          << ",\"consume_at\":" << a.load_before << ",\"transaction_id\":" << a.prefetch_id
          << ",\"bytes\":" << plan.input_bytes(i) << ",\"sram_offset\":" << a.address - plan.local
          << ",\"original_offset\":" << best.plan.actions[i].address - plan.local << "}";
    }
    out << "],\"persistent_inputs\":[";
    comma = false;
    for (int i = 0; i < Plan::size; ++i) {
      const auto& a = plan.actions[i];
      if (!Resident || !a.pinned) continue;
      if (comma) out << ",";
      comma = true;
      out << "{\"input\":" << i << ",\"bytes\":" << plan.input_bytes(i)
          << ",\"sram_offset\":" << a.address - plan.local << "}";
    }
    out << "],\"forward_issue_roofline\":";
    write_issue_roofline(out, forward_issue);
    out << ",\"persistent_input_bytes\":" << pinned
        << ",\"forward_dram_read_bytes\":" << best.total.dram_read_bytes - pinned
        << ",\"operations\":[";
    comma = false;
    for (int i = 0; i < Plan::size; ++i) {
      if (plan.skip[i]) continue;
      if (comma) out << ",";
      comma = true;
      const auto& a = plan.actions[i];
      const auto& op = best.operations[i];
      out << "{\"index\":" << i << ",\"method\":\"" << plan.method(i) << "\",\"workers\":" << a.workers
          << ",\"chips\":" << plan.shard_count(i) << ",\"stage\":" << a.stage
          << ",\"grid_workers\":" << op.grid << ",\"alternatives\":" << op.alternatives << ",\"idle_mma_slots\":" << op.idle_mma_slots;
      out << ",\"band_bytes\":" << a.band_bytes
          << ",\"bias_tiles\":" << (a.bias_columns ? "true" : "false");
      if (a.bias_columns) out << ",\"bias_columns\":" << a.bias_columns;
      if (plan.pool_strip(i)) out << ",\"pool_strip_pixels\":4";
      if (a.replica_for >= 0) out << ",\"prefetch_filter_for\":" << a.replica_for;
      if (a.tiled_output) out << ",\"output_tile\":[8,128]";
#ifdef SONIC_BFP8_FOLDED
      constexpr int last = Plan::size - 1;
      if (filters.op[i].next >= 0) out << ",\"prefetch_filter_for\":" << filters.op[i].next;
      if constexpr (calibrated)
        out << ",\"warm_estimated_cycles\":" << warm.operations[i]
            << ",\"warm_pipeline_estimated_cycles\":" << pipeline.operations[i];
      const bool stem = RgbStem::selected(plan, i);
      const bool pool = plan.nodes[i].kind == Op::pool;
      const bool bf16_src = stem || (a.stream && plan.nodes[a.args[0]].kind == Op::pool);
      out << ",\"input_format\":\"" << (bf16_src ? "bf16" : "bfp8_b") << "\""
          << ",\"output_format\":\"" << (pool || i == last ? "bf16" : "bfp8_b") << "\""
          << ",\"mvmul\":" << (i == last - 2 ? 1 : 2) * op.mma;
      if (stem || a.stream)
        out << ",\"weight_format\":\"bfp8_b\",\"bias_format\":\"bfp8_b\"";
      if (stem) out << ",\"patch_format\":\"bfp8_b\",\"partial_format\":\"bfp8_b\"";
      if (i == last - 1) out << ",\"weight_format\":\"bf16\",\"bias_format\":\"bf16\"";
      if (op.mma) out << ",\"accumulator_format\":\"bf16\",\"fidelity_phases\":" << (i == last - 2 ? 1 : 2);
#endif
      if (a.stream) {
#ifdef SONIC_BFP8_FOLDED
        const auto& image = plan.kernel(i);
        const auto partial = bfp_partial_tiles(plan, i);
        const auto group = StreamLayout::replica_group(a.workers, a.channel_teams, a.replica_bytes);
        const bool multicast = filters.op[i].prefetched &&
            FilterColumns<folded_workers>::selected(a.channel_teams, a.replica_bytes);
        const bool push = filters.op[i].prefetched && FilterColumns<folded_workers>::push(a.channel_teams, a.replica_bytes);
        const auto tags = !filters.op[i].prefetched ? "[]" : !multicast && !push && group > 1 ? "[6,12]" : "[6]";
        if (push) out << ",\"filter_push\":true";
        if (multicast) {
          const FilterColumns<folded_workers> columns(a.channel_teams);
          out << ",\"filter_multicast_senders\":" << columns.broadcasts << ",\"filter_multicast_tag\":15";
        }
        const auto& deliveries = traffic.operations[i];
        const bool handoff = image.kh == 1 && image.sh == 1 && deliveries.assembly;
        const bool prepared = image.kh == 3 && !deliveries.assembly;
        if (handoff) out << ",\"halo_handoff\":true";
        if (prepared) out << ",\"halo_prepared\":true";
        if (prepared && !deliveries.gathers) out << ",\"direct_rows\":true";
        const auto readers = !deliveries.activations && !deliveries.gathers ? 0 : bfp_readers(image.kh, plan.width(a.args[0]));
        const unsigned width = plan.width(i) / a.channel_teams;
        const unsigned columns = plan.actions[a.args[1]].bfp_columns;
        out << ",\"riscv_cores_per_worker\":5,\"buffer_slots\":2"
            << ",\"spatial_waves\":" << folded_waves(image.dim(0) * folded_tiles_per_pass(plan.batch_tiles),
                   image.kh, image.sh, plan.width(a.args[0]), width, a.channel_teams)
            << ",\"filter_nocs\":" << (filters.op[i].direct ? "[0,1]" : "[1]")
            << ",\"activation_readers\":" << readers
            << ",\"reduction_step\":" << bfp_reduction_step(image.kh, image.sh, plan.width(a.args[0]), partial)
            << ",\"noc_transaction_ids\":{\"activation\":" << (readers == 2 ? "[1,3,7,9]" : readers ? "[1,3]" : "[]")
            << ",\"filter\":" << tags
            << ",\"bias\":[10],\"output\":" << (deliveries.outputs ? "[4,5]" : "[]")
            << (handoff ? ",\"halo\":[4,5,11,13,14]}" : image.kh == 3 && !prepared ? ",\"halo\":[11,13,14]}"
                : image.kh == 1 && image.sh == 2 ? ",\"halo\":[11,12,13,14]}" : "}")
            << ",\"partial_format\":\"" << (partial ? "bf16" : "bfp8_b") << "\""
            << ",\"partial_channels\":" << (partial ? partial * 16 : plan.width(a.args[0]) * image.kh * image.kw)
            << ",\"resident_norm_bytes\":" << width + width / columns * 16
            << ",\"channel_teams\":" << a.channel_teams;
#else
        if (a.sampled_bytes) out << ",\"sampled_input_bytes\":" << a.sampled_bytes;
        if (a.tiled_input) out << ",\"input_tile\":[8,128]";
        const auto& image = plan.kernel(i);
        const auto block = a.channel_teams > 1 ? blocking::team_block(plan, i, a.blocking, a.channel_teams)
                                                : blocking::block(a.blocking, true);
        const auto channels = plan.width(a.args[0]);
        const auto shift = (a.channel_teams > 1 || (a.replica_bytes && channels == 64)) &&
                           StreamLayout::shift_window(channels, image, plan.width(i) / a.channel_teams);
        const auto pitch = shift ? channels * image.sw : StreamLayout::input_pitch(block.rows, channels, image.kh, image.kw, a.tiled_input);
        if (shift) out << ",\"shift_window\":true";
        if (shift && a.replica_bytes && StreamLayout::vertical_window(channels, image.sw, image.dim(2), block.rows))
          out << ",\"vertical_window\":true,\"activation_slots\":1";
        if (shift && a.replica_bytes && !a.tiled_input && !a.sampled_bytes &&
            StreamLayout::vertical_window(channels, image.sw, image.dim(2), block.rows) &&
            StreamLayout::halo_window(channels, image.dim(1), image.dim(2), plan.volumes[i] / plan.width(i),
                                      block.rows, plan.width(i) / a.channel_teams))
          out << ",\"halo_row_pixels\":" << image.dim(2) + 1;
        if (shift && !a.replica_bytes)
          out << ",\"activation_slots\":1,\"staged_filter\":true,\"filter_slices_in_flight\":1";
        if (shift && !a.tiled_input && !a.sampled_bytes &&
            StreamLayout::staged_filter(channels, image.sw, block.columns) &&
            StreamLayout::staged_halo(plan.nodes[a.args[0]].dim(1), plan.nodes[a.args[0]].dim(2),
                                      plan.volumes[i] / plan.width(i), block.rows))
          out << ",\"halo_row_pixels\":16";
        out << ",\"riscv_cores_per_worker\":5,\"buffer_slots\":2,\"activation_pitch\":" << pitch;
        out << ",\"noc_transaction_ids\":{\"activation\":[" << StreamLayout::lhs_id(0) << "," << StreamLayout::lhs_id(1)
            << "],\"filter\":[" << StreamLayout::rhs_id(0) << "," << StreamLayout::rhs_id(1)
            << "],\"output\":[" << StreamLayout::out_id(0) << "," << StreamLayout::out_id(1) << "]}";
        if (a.defer_stores) out << ",\"defer_stores\":true,\"cut_strips\":" << a.cut_strips;
        if (a.cut_strips == StreamLayout::spatial_cut) out << ",\"whole_strips\":true";
        if (!a.cut_strips) out << ",\"worker_bands\":" << round_up_div(plan.volumes[i] / plan.width(i), block.rows);
        if (a.replica_bytes) out << ",\"resident_norm_bytes\":" << 16 * (plan.width(i) / a.channel_teams);
        if (a.channel_teams > 1) out << ",\"channel_teams\":" << a.channel_teams;
        if (a.retain_words) out << ",\"retained_output_bytes\":" << 4 * a.retain_words;
        if (a.consume_words) out << ",\"retained_input_bytes\":" << 4 * a.consume_words
                                 << ",\"retained_from\":" << a.args[0];
#endif
      }
      if (a.replica_bytes) {
        out << ",\"filter_replica_bytes\":" << a.replica_bytes;
        auto group = StreamLayout::replica_group(a.workers, a.channel_teams, a.replica_bytes);
#ifdef SONIC_BFP8_FOLDED
        if (filters.op[i].prefetched && FilterColumns<folded_workers>::selected(a.channel_teams, a.replica_bytes))
          group = 1;
#endif
        out << ",\"filter_replica_group\":" << group;
      }
      if (a.sfpu) out << ",\"sfpu\":true";
      if (a.local_residual) {
        out << ",\"local_residual\":true";
        for (int j : {0, 1})
          if (a.address == plan.actions[a.args[j]].address) {
            out << ",\"reuse_operand\":" << j;
            break;
          }
      }
      if (a.residual_relu) out << ",\"residual_relu\":true,\"fused_ops\":2";
      if (a.prepare_norm) out << ",\"prepare_norm\":true,\"fused_ops\":2,\"first_worker\":" << a.norm_first;
      if (a.spatial_mean_tile) out << ",\"spatial_mean_tile\":" << a.spatial_mean_tile << ",\"fused_ops\":2";
      if (a.pooled_projection) out << ",\"pooled_projection\":true";
      if (const auto bytes = op.secondary_reads()) out << ",\"dram_read_bytes_port1\":" << bytes;
      if (op.replay_words) out << ",\"replay_words_per_mma\":" << op.replay_words;
      if (op.padding_tiles) out << ",\"packer_zero_tiles\":" << op.padding_tiles;
      if (a.convolution >= 0)
#ifdef SONIC_BFP8_FOLDED
        out << ",\"conv_norm\":true,\"folded_normalization\":true,\"convolution_index\":" << a.convolution
#else
        out << ",\"conv_norm\":true,\"prepared_inverse\":true,\"convolution_index\":" << a.convolution
#endif
            << ",\"fused_ops\":" << 5 + (plan.nodes[i].kind == Op::relu);
      if (a.channel_chain) {
        const auto kind = plan.kernel(i).kind;
        if (a.args[4] >= 0 && plan.actions[a.args[4]].prepare_norm) out << ",\"prepared_inverse\":true";
        out << ",\"channel_chain\":true,\"fused_ops\":"
            << 1 + (a.args[2] >= 0) + 2 * (a.args[3] >= 0) + (kind != Op::add);
        if (a.sfpu && vector_nonlinear(kind, a.args[2] >= 0, a.args[3] >= 0))
          out << ",\"sfpu_activation\":\"" << (kind == Op::gelu ? "gelu" : "silu") << "\"";
      }
      if (a.groups) out << ",\"centered_cache_bytes\":" << plan.norm_capacity * 4;
      const auto kind = plan.kernel(i).kind;
      if (a.flash) out << ",\"value_workers\":" << a.value_workers;
      if (!a.flash && (kind == Op::matmul || kind == Op::convolution)) {
        out << ",\"packed_rhs\":" << (a.packed_rhs ? "true" : "false");
        out << ",\"row_input\":" << (a.row_input ? "true" : "false");
        if (a.broadcast_lhs) out << ",\"broadcast_lhs\":true";
        if (a.packed_rhs && plan.width(i) % 16) {
          const int rhs = a.args[1];
          out << ",\"rhs_padding_bytes\":" << std::size_t(plan.nodes[rhs].dim(0)) * (16 - plan.width(i) % 16)
              * (plan.actions[rhs].storage_bytes && !plan.actions[rhs].bfp_columns ? 2 : 4);
        }
#ifdef SONIC_BFP8_FOLDED
        const auto& w = plan.actions[a.args[1]];
        const auto b = stem ? blocking::Block{8, 64, RgbStem::pooled_pitch}
                     : a.stream ? blocking::Block{64, w.bfp_columns, w.bfp_depth}
                                : blocking::Block{8, 16, 2048};
#else
        const auto b = a.pooled_projection ? blocking::Block{8, 16, 256}
                     : a.channel_teams > 1 ? blocking::team_block(plan, i, a.blocking, a.channel_teams)
                                           : blocking::block(a.blocking, kind == Op::convolution);
#endif
        out << ",\"block\":[" << b.rows << "," << b.columns << "," << b.depth << "]";
        if (RgbStem::selected(plan, i)) {
          const bool pooled = RgbStem::pooled(plan, i);
          if (pooled && RgbStem::planar_source(plan, i, a.workers) >= 0)
            out << ",\"fused_interleave_index\":" << a.args[0];
          if (pooled)
            out << ",\"fused_pool_index\":" << i + 1 << ",\"gather_harts\":" << RgbStem::gather_harts << ",\"stem_multicast_bytes\":"
                << RgbStem::multicast_bytes << ",\"pool_halo_bytes\":"
                << (RgbStem::stem_width + 1) * RgbStem::channels * RgbStem::pool_sample_bytes;
          out << ",\"rgb_stem\":true,\"patch_cache_bytes\":" << (pooled ? RgbStem::pooled_cache_bytes : sizeof(RgbStem::ring))
              << ",\"resident_norm_bytes\":" << (pooled ? RgbStem::pooled_param_bytes : sizeof(RgbStem::params))
              << ",\"resident_filter_bytes\":" << (pooled ? RgbStem::pooled_filter_bytes : sizeof(RgbStem::filter) + sizeof(RgbStem::last));
        }
#ifndef SONIC_BFP8_FOLDED
        else if (kind == Op::convolution)
          out << ",\"patch_cache_bytes\":" << blocking::patch_strips(plan, i) * (a.row_input ? 10 : 8)
              * blocking::patch_channels(plan, i, a.blocking, a.row_input) * 4;
#endif
      }
      out << ",";
      write_selected_cost(out, op, i);
      out << "}";
    }
    out << "]}";
    return out.str();
  }
};
}  // namespace sonic::blackhole
