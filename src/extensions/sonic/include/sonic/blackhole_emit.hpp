#pragma once

#include "blackhole_graph.hpp"
#include "blackhole_bfp_order.hpp"
#include "blackhole_blocking.hpp"
#include "blackhole_stem.hpp"
#include <set>
#include <sstream>
#include <vector>

namespace sonic::blackhole {
// Only the host uses the standard library. The generated translation unit is
// freestanding and contains direct calls with literal offsets, never an op interpreter.
using Shape = std::vector<unsigned>;

inline Shape strides(const Node& node, int rank) {
  Shape result(rank);
  unsigned stride = 1;
  for (int j = node.rank(), axis = rank; j;) {
    const unsigned d = node.dim(--j);
    result[--axis] = d == 1 ? 0 : stride;
    stride *= d;
  }
  return result;
}

inline std::string dimensions(const Shape& values) {
  std::ostringstream text;
  text << "dims<";
  for (unsigned i = 0; i < values.size(); ++i) text << (i ? "," : "") << values[i];
  return text.str() + ">";
}

template <const auto& Plan>
class Emitter {
#ifdef SONIC_BFP8_FOLDED
  static constexpr unsigned tiles_per_pass = folded_tiles_per_pass(Plan.batch_tiles);
#else
  static constexpr unsigned tiles_per_pass = 1;
#endif
  static constexpr auto& nodes = Plan.nodes;
  static constexpr auto& steps = Plan.steps;
  static constexpr auto& actions = Plan.actions;
  static constexpr bool streaming = std::ranges::any_of(actions, [](const auto& a) { return a.stream; });
  static constexpr bool stem_pool = [] {
    for (int i = 0; i < Plan.size; ++i)
      if (!Plan.skip[i] && RgbStem::pooled(Plan, i)) return true;
    return false;
  }();
  // A stream launch persists across jobs. Every worker in the grid
  // must participate from launch through the final stop.
  static_assert([] {
    for (const auto& a : actions)
      if (a.stream && (a.split || a.workers != Plan.workers[a.stage])) return false;
    return true;
  }(), "a stream requires the complete stage grid");
  std::ostringstream code;
  std::set<std::string> scratch;

  // Instantiate just the selected block shapes. Different shapes share
  // the same union storage and need no schedule lookup on the device.
  std::string product(int i) {
    if (RgbStem::selected(Plan, i)) {
      scratch.insert("RgbStem stem");
      return "work.stem";
    }
    const bool image = Plan.kernel(i).kind == Op::convolution;
    std::string type = image ? "Image" : "Product", field = image ? "image" : "product";
    const auto& task = actions[i];
    if (task.blocking || task.packed_rhs || task.row_input) {
      const auto b = blocking::block(task.blocking, image);
      type += "Block<" + std::to_string(b.rows) + "," + std::to_string(b.columns);
      field += "_" + std::to_string(task.blocking);
      if (task.packed_rhs || task.row_input) {
        type += task.packed_rhs ? ",true" : ",false";
        if (task.packed_rhs) field += "_packed";
        const auto channels = image ? blocking::patch_channels(Plan, i, task.blocking, task.row_input) : 0;
        if (image && (channels || task.row_input)) {
          type += "," + std::to_string(channels);
          if (channels) field += "_patch" + std::to_string(channels);
        }
        if (task.row_input) {
          type += ",true";
          field += "_rows";
          if (task.broadcast_lhs) {
            type += ",true";
            field += "_broadcast";
          }
        }
        if (channels) {
          const bool seam = nodes[i].dim(2) % 8;
          const unsigned strips = blocking::patch_strips(Plan, i);
          if (!task.row_input) type += ",false";
          type += seam ? ",true," : ",false,";
          type += std::to_string(strips);
          if (seam) field += "_seams";
          field += "_strips" + std::to_string(strips);
        }
      }
      type += ">";
    }
    if (task.convolution >= 0) {
      type = "NormalizedImage<" + type + ">";
      field += "_norm";
    }
    scratch.insert(type + " " + field);
    return "work." + field;
  }

  // Batch dimensions of the RHS and any mask may be broadcast independently.
  // Kernels use global offsets, even for a spatial band. Subtract the
  // rank's logical origin once so the effective address lands in its
  // local arena. Arithmetic stays unsigned until DeviceIO decodes it.
  std::string address(int id) const {
    const auto root = Plan.root(id);
    const auto& a = actions[root];
    auto base = std::to_string(a.address) + "u";
    if constexpr (Plan.batch_tiles > 1)
      if (root == Plan.batch_input || root == Plan.size - 1)
        return "(" + base + "+batch_index*" + std::to_string(Plan.input_bytes(root)) + "u)";
    if (a.band_bytes) return "(" + base + "-state.stage*" + std::to_string(a.band_bytes) + "u)";
    return base;
  }

  std::string head_address(int id, const Shape& shape) {
    if (id < 0) return "~0u";
    auto stride = strides(nodes[id], shape.size());
    std::ostringstream out;
    out << address(id);
    if (shape.size() > 2) {
      const Shape batch(shape.begin(), shape.end() - 2);
      out << "+4*Elementwise::offset(head," << batch.size() << "," << dimensions(batch)
          << "," << dimensions(stride) << ")";
    }
    return out.str();
  }

  void project(int i, const Shape& shape) {
    const auto& task = actions[i];
    auto [q, k, v, scale, mask, unused] = task.args;
    const unsigned rank = shape.size(), rows = shape[rank - 2], width = shape.back();
    const unsigned heads = Plan.volumes[i] / rows / width;
    const unsigned depth = nodes[q].dim(nodes[q].rank() - 1);
    if (task.split && !task.flash) {
      // A rank can start or end partway through a batch of matrices. Preserve
      // the original strides (including broadcast operands) between heads.
      const auto kernel = product(i);
      if (heads == 1) {
        code << "constexpr unsigned head=0;\n"
             << kernel << ".run(io," << head_address(q, shape) << "+first*" << depth*4 << ","
             << head_address(k, shape) << "," << head_address(i, shape) << "+first*" << width*4
             << ",last-first," << depth << "," << width << ",index," << task.workers << ");\n";
      } else {
        code << "pipeline::for_heads<" << rows << "," << task.workers << ">(first,last,index,"
             << "[&](unsigned head,unsigned offset,unsigned count,unsigned worker,unsigned workers){\n"
             << kernel << ".run(io," << head_address(q, shape) << "+offset*" << depth*4 << ","
             << head_address(k, shape) << "," << head_address(i, shape) << "+offset*" << width*4
             << ",count," << depth << "," << width << ",worker,workers);\n});\n";
      }
      return;
    }
    code << "for(unsigned head=index%" << heads << ";head<" << heads << ";head+=" << task.workers << "){\n";
    const auto lhs = head_address(q, shape), rhs = head_address(k, shape);
    const auto out = head_address(i, shape);
    if (task.flash) {
      const auto keys = nodes[v].dim(nodes[v].rank() - 2);
      const auto kind = "Flash<" + std::to_string(rows) + "," + std::to_string(keys) + "," +
                        std::to_string(depth) + "," + std::to_string(width) + "," +
                        std::to_string(!task.transpose_key) + "," + std::to_string(task.causal) +
                        (task.value_workers ? "," + std::to_string(task.value_workers) : "") + ">";
      const auto field = "attention_" + std::to_string(i);
      scratch.insert(kind + " " + field);
      code << "io.bias=" << head_address(mask, shape) << ";\n";
      if (mask >= 0) {
        const auto dm = strides(nodes[mask], rank);
        code << "io.row_stride=" << dm[rank - 2] << "; io.col_stride=" << dm.back() << ";\n";
      }
      code << "work." << field << (task.value_workers ? ".run_team(io," : ".run(io,") << lhs << "," << rhs << "," << head_address(v, shape)
           << "," << out << ",";
      if (scale == -1) code << "1.0f";
      else {
        if (task.divide) code << "Elementwise::divide(1.0f,";
        code << "io.get(" << address(scale) << ")";
        if (task.divide) code << ")";
      }
      if (task.value_workers) {
        code << ",state.grid,first,last);\n}\n";
        return;
      }
    } else {
      const auto method = actions[k].storage_bytes ? ".run_bf16(io," : ".run(io,";
      code << product(i) << method << lhs << "," << rhs << "," << out << ","
           << rows << "," << depth << "," << width;
    }
    // Partition independent heads first, then split the tiles of a head
    // among its remaining workers. Uneven groups differ by at most one.
    code << ",index/" << heads << ",(" << task.workers + heads - 1 << "-index%" << heads << ")/" << heads;
    if (task.split) code << ",first,last";
    code << ");\n}\n";
  }

  void command(int i) {
    const auto& task = actions[i];
    const auto& node = Plan.kernel(i);
    const int first = task.args[0], second = task.args[1], rank = node.rank();
    const auto& source = nodes[first];
    const auto a = address(first), b = second >= 0 ? address(second) : "0u";
    const auto out = address(i);
    const Shape shape(node.shape.begin(), node.shape.end());
#ifdef SONIC_BFP8_FOLDED
    if (task.local_residual) {
      code << "work.stream.residual(io," << a << "," << b << "," << out << "," << Plan.volumes[i] / 128 * tiles_per_pass
           << ",index," << Plan.width(i) << ");\n";
      return;
    }
    if (task.spatial_mean_tile) {
      const int fc = Plan.size - 2, last = Plan.size - 1;
      code << "work.stream.head(io,state.grid," << a << "," << out << "," << address(actions[fc].args[1])
           << "," << address(actions[last].args[1]) << "," << address(last)
           << "," << Plan.volumes[first] / Plan.volumes[i] << "," << shape[0] * tiles_per_pass << "," << Plan.width(i)
           << "," << Plan.width(last) << "," << task.workers << ");\n";
      return;
    }
#endif
    if (task.prepare_norm) {
      scratch.insert("Elementwise element");
      if (task.norm_first)
        code << "if(const unsigned lane=index>=" << task.norm_first << "?index-" << task.norm_first
             << ":index+" << Plan.workers[task.stage] - task.norm_first << ";lane<" << task.workers << "){\n";
      code << "work.element.prepare_norm(io," << a << "," << b << "," << out << "," << Plan.volumes[i]
           << (task.norm_first ? ",lane," : ",index,") << task.workers << ");\n";
      if (task.norm_first) code << "}\n";
      return;
    }
    if (task.pooled_projection) {
      const int mean = task.spatial_mean_tile ? i : i - 1;
      const auto& pool = actions[mean];
      const auto field = "pooled_" + std::to_string(mean);
      scratch.insert("PooledProjection<" + std::to_string(Plan.width(mean)) + "," +
                     std::to_string(Plan.volumes[pool.args[0]] / Plan.volumes[mean]) + "," +
                     std::to_string(pool.spatial_mean_tile) + "> " + field);
      if (i == mean) code << "work." << field << ".mean(io," << a << ",index);\n";
      else code << "work." << field << ".project<" << shape.back() << ">(io," << b << "," << out << ",index);\n";
      return;
    }
    // Streams and local residuals bypass the scalar read cache.
    if (!task.stream && !task.local_residual) code << "io.invalidate();\n";
    if (node.kind == Op::add && second >= 0 && actions[second].storage_bytes && nodes[second].rank() == 1) {
      code << "classifier_output(io,work.element.scratch," << a << "," << b << "," << out
           << "," << shape.front() << "," << shape.back() << ",index," << task.workers << ");\n";
      return;
    }
    if (RgbStem::pooled(Plan, i)) {
      scratch.insert("StemPool stem_pool");
      if constexpr (streaming) code << "stem_active() = 1;\n";
      const int source = RgbStem::planar_source(Plan, i, task.workers);
      const unsigned images = shape[0] * tiles_per_pass;
      const unsigned first = RgbStem::first_wave(images, task.workers);
      for (unsigned start = 0; start < images;) {
        const unsigned count = start ? images - start : first;
        if (start) code << "state.grid.barrier();\n";
        code << "work.stem_pool.run(io,";
        for (int j = 2; j < 6; ++j) code << address(task.args[j]) << ",";
        code << (source < 0 ? a : address(source)) << "+" << start * Plan.volumes[task.args[0]] / shape[0] * (source < 0 ? 4 : RgbStem::planar_sample_bytes)
#ifdef SONIC_BFP8_FOLDED
             << "u," << b << "," << address(i + 1) << "+" << start * 56 * 56 * 16 * 2
             << "u," << count << ",index," << task.workers << ",state.grid," << images * 56 * 56 << ");\n";
#else
             << "u," << b << "," << address(i + 1) << "+" << start * Plan.volumes[i+1] / images * 4
             << "u," << count << ",index," << task.workers << ",state.grid);\n";
#endif
        start += count;
      }
      return;
    }
    if (task.channel_chain) {
      scratch.insert("Channels channels");
      auto param = [&](int j) { return task.args[j] < 0 ? std::string{"0u"} : address(task.args[j]); };
      const auto act = node.kind == Op::add ? Op::none : node.kind;
      code << "work.channels.run<Op(" << int(act) << ")," << task.bias_columns << ","
           << (task.args[3] >= 0) << "," << (task.args[2] >= 0) << "," << task.sfpu;
      if (task.args[4] >= 0 && actions[task.args[4]].prepare_norm) code << ",true";
      code << ">(io," << a << ","
           << param(3) << "," << param(4) << "," << param(2) << "," << b << "," << out << ","
           << shape.back() << "," << (task.split ? "last-first" : std::to_string(Plan.volumes[i] / shape.back()))
           << ",index," << task.workers << (task.split ? ",first" : "") << ");\n";
      return;
    }
    if (task.groups) {
      scratch.insert(Plan.norm_capacity ? "GroupNormBlock<" + std::to_string(Plan.norm_capacity) + "> norm"
                                        : "GroupNorm norm");
      code << "work.norm.run(io,state.grid,routes,state.stage,tx,rx," << a << "," << out
           << ",io.get(" << b << "),first,last," << Plan.volumes[i] / Plan.row_width(i)
           << "," << task.groups << "," << shape.back() << ");\n";
      return;
    }
    if (task.stream) {
      scratch.insert("ConvStream stream");
#ifdef SONIC_BFP8_FOLDED
      code << "static constexpr ConvStream::Geometry convolution_" << i << "{"
           << address(task.args[5]) << "," << (nodes[i].kind == Op::relu) << "," << a << "," << out;
      code << "," << source.dim(0) * tiles_per_pass;
      for (int axis = 1; axis < 4; ++axis) code << "," << source.dim(axis);
      code << "," << shape[1] << "," << shape[2] << "," << shape[3] << "," << node.kh << "," << node.sh
           << "," << actions[second].bfp_columns << "," << task.channel_teams
           << "," << actions[second].bfp_depth << "," << (nodes[first].kind == Op::pool) << ","
           << bfp_partial_tiles(Plan, i) << "};\n"
           << "static_assert(convolution_" << i << ".fits());\n"
           << "work.stream.run(io,convolution_" << i << ",index," << task.workers << ",state.grid);\n";
#else
      const auto block = task.channel_teams > 1 ? blocking::team_block(Plan, i, task.blocking, task.channel_teams)
                                                : blocking::block(task.blocking, true);
      code << "static constexpr ConvStream::Geometry convolution_" << i << "{";
      for (int j = 2; j < 6; ++j) code << address(task.args[j]) << ",";
      code << (nodes[i].kind == Op::relu) << "," << a << "," << b << "," << out;
      for (auto d : source.shape) code << "," << d;
      for (int j = 1; j < 4; ++j) code << "," << shape[j];
      for (auto d : {node.kh, node.kw, node.sh, node.sw, node.ph, node.pw}) code << "," << d;
      code << "," << block.rows << "," << block.columns << "," << (task.defer_stores || task.retain_words)
           << "," << task.cut_strips << "," << task.channel_teams << "," << task.retain_words << "," << task.consume_words
           << "," << task.tiled_input << "," << task.tiled_output << "," << bool(task.sampled_bytes) << "," << bool(task.replica_bytes);
#ifdef SONIC_BFP8_WEIGHTS
      code << "," << actions[second].bfp_depth;
#endif
      code << "};\n"
           << "work.stream.run(io,convolution_" << i << ",index," << task.workers << ",state.grid);\n";
#endif
      return;
    }
    if (node.kind == Op::matmul) return project(i, shape);
    if (node.kind == Op::embedding) {
      code << "io.embedding(" << a << "," << b << "," << out << "," << Plan.volumes[first] << "," << shape.back();
    } else if (node.kind == Op::convolution || node.kind == Op::pool || node.kind == Op::interpolate) {
      if (node.kind == Op::convolution) {
        code << product(i) << ".convolution(io,";
        if (task.convolution >= 0) {
          for (int j = 2; j < 6; ++j) code << address(task.args[j]) << ",";
          code << (nodes[i].kind == Op::relu) << ",";
        }
        code << a << "," << b;
      } else {
        scratch.insert("Image image");
        if (Plan.pool_strip(i)) code << "work.image.pool<true>(io," << a;
        else code << (node.kind == Op::pool ? "work.image.pool(io," : "work.image.interpolate(io,") << a;
      }
      code << "," << out;
      for (auto d : source.shape) code << "," << d;
      if (node.kind != Op::interpolate) {
        code << "," << shape[1] << "," << shape[2];
        if (node.kind == Op::convolution) code << "," << shape[3];
        for (auto d : {node.kh, node.kw, node.sh, node.sw, node.ph, node.pw}) code << "," << d;
      }
    } else {
      scratch.insert("Elementwise element");
      if (task.layer_norm) {
        code << "layer_norm<" << shape.back() << ">(work.element,io," << a << "," << b << ","
             << out << "," << Plan.volumes[i] / shape.back();
      } else if (steps[i].method == Method::softmax) {
        code << "work.element.softmax(io," << a << "," << out << "," << Plan.volumes[i] / shape.back()
             << "," << shape.back();
      } else if (task.spatial_mean_tile) {
        code << "work.element.spatial_mean<" << source.dim(3) << "," << Plan.volumes[first] / Plan.volumes[i]
             << "," << task.spatial_mean_tile << ">(io," << a << "," << out << "," << Plan.volumes[i];
      } else if (steps[i].method == Method::reduction) {
        const auto input = strides(source, source.rank());
        Shape keep, reduced, stride;
        for (int axis = 0; axis < source.rank(); ++axis) {
          if (std::ranges::find(node.axes, axis) == node.axes.end()) keep.push_back(input[axis]);
          else {
            reduced.push_back(source.dim(axis));
            stride.push_back(input[axis]);
            if (node.keepdims) keep.push_back(0);
          }
        }
        code << "work.element.reduce(io,Op(" << int(node.kind) << ")," << a << "," << out << ","
             << Plan.volumes[i] << "," << rank << "," << dimensions(shape) << "," << dimensions(keep)
             << "," << Plan.volumes[first] / Plan.volumes[i] << "," << reduced.size() << ","
             << dimensions(reduced) << "," << dimensions(stride);
      } else if (task.sfpu) {
        if (task.local_residual) {
          code << "work.element.residual_local(io," << a << "," << b << "," << out << ","
               << Plan.volumes[i] << ",index," << task.workers << ");\n";
          return;
        }
        if (task.residual_relu) code << "work.element.vector<Op::add,true>";
        else code << "work.element.vector<Op(" << int(node.kind) << ")>";
        code << "(io," << a << "," << b << "," << out << ",";
        if (task.split) code << "(last-first)*" << shape.back();
        else code << Plan.volumes[i];
        code << "," << shape.back() << "," << task.bias_columns << ",index," << task.workers
             << (task.split ? ",first" : "") << ");\n";
        return;
      } else if (const unsigned planes = Plan.interleave(i)) {
        code << "work.element.interleave<" << planes << "," << Plan.volumes[i] / source.dim(0) / planes
             << ">(io," << a << "," << out << "," << source.dim(0) << ",index," << task.workers << ");\n";
        return;
      } else if (task.bias_columns) {
        code << "work.element.bias_tiles<Op(" << int(node.kind) << ")," << shape.back() << ","
             << task.workers << "," << task.bias_columns << ">(io," << a << "," << b << "," << out << ","
             << Plan.volumes[i] / shape.back() << ",index);\n";
        return;
      } else {
        auto sa = strides(source, rank);
        if (node.kind == Op::transpose) {
          const auto original = sa;
          for (int axis = 0; axis < rank; ++axis) sa[axis] = original[node.axes.begin()[axis]];
        }
        code << "work.element.pointwise(io,Op(" << int(node.kind) << ")," << a << "," << b << ","
             << out << "," << Plan.volumes[i] << "," << rank << "," << dimensions(shape)
             << "," << dimensions(sa) << "," << (second < 0 ? "nullptr" : dimensions(strides(nodes[second], rank)));
      }
    }
    code << ",index," << task.workers;
    if (task.split) code << ",first,last-first";
    code << ");\n";
  }

  // Forward a value at every intervening cut up to its last reader. Inputs
  // are resident on their consumer chips and do not cross the pipeline.
  bool crossing(unsigned cut, bool send) {
    bool active = false;
    for (int i = 0; i < Plan.size; ++i) {
      const auto& action = actions[i];
      if (Plan.skip[i] || action.distributed || Plan.direct(i) || action.stage > cut ||
          !(action.readers >> (cut + 1))) continue;
      if (!active) code << "if(!index){\n";
      active = true;
      code << "pipeline::transfer<" << send << ">(io,routes[" << cut << "]."
           << (send ? "parent_port" : "child_port") << "," << action.address << ","
           << ((Plan.slots[i].bytes+63)&~63uz) << "," << (send ? "tx" : "rx") << ");\n";
    }
    if (active) code << "}\n";
    return active;
  }

  // Emit the partition once, shared by every chip. Only the rank lookup is
  // dynamic. The table contains byte offsets, independent of the L1 layout.
  void bands(int i, bool input) {
    code << "static constexpr pipeline::Band " << (input ? "in" : "out") << "[]={";
    for (unsigned r = 0; r < Plan.stages; ++r) {
      const auto span = input ? Plan.source_slice(i, r) : Plan.result_slice(i, r);
      code << "{" << span.begin << "u," << span.end << "u},";
    }
    code << "};\n";
  }

  void exchange(int id, unsigned owner, const char* spans, bool gather) {
    code << "if(!index) pipeline::exchange_bands<" << gather << ">(io,routes,state.stage,"
         << owner << "," << address(id) << "," << Plan.volumes[id] * 4 << "u,"
         << spans << ",tx,rx);\nstate.grid.barrier();\n";
  }

  void collective(int i) {
    const auto& op = actions[i];
    const int lhs = Plan.row_source(i);
    code << "{\n";
    bands(i, false);
    const unsigned pitch = 4 * Plan.row_width(i);
    code << "const unsigned first=out[state.stage].begin/" << pitch
         << ",last=out[state.stage].end/" << pitch << ";\n";
    for (int src : Plan.collective_sources(i)) {
      if (src < 0 || Plan.all_gather(src)) continue;
      const auto& a = actions[src];
      if (a.distributed) {
        if (src == lhs && Plan.halo_bytes(i))
          code << "if(!index) pipeline::halo(io,routes,state.stage," << address(src) << ","
               << Plan.volumes[src] * 4 / Plan.stages << "u," << Plan.halo_bytes(i)
               << "u,tx,rx);\nstate.grid.barrier();\n";
        continue;
      }
      if (nodes[src].kind == Op::Input && a.load_before != i) continue;
      const bool slice = src == lhs && Plan.row_only(i);
      if (slice) bands(i, true);
      if (nodes[src].kind == Op::Input) {
        code << "io.preload(" << address(src);
        if (slice) code << "+in[state.stage].begin";
        code << "," << a.preload - 1 << "u";
        if (slice) code << "+in[state.stage].begin,in[state.stage].end-in[state.stage].begin";
        else code << "," << Plan.input_bytes(src) << "u";
        if (Plan.packed_input[src]) code << ",true";
        code << ");\nstate.grid.barrier();\n";
      } else {
        // A residual kept whole for another reader can still be scattered
        // by output band on either side of a pointwise expression.
        const bool same = steps[i].method == Method::pointwise && Plan.volumes[src] == Plan.volumes[i];
        const char* spans = slice ? "in" : same ? "out" : "nullptr";
        exchange(src, Plan.direct(src) ? Plan.home(src) : op.stage, spans, false);
      }
    }
    // Flash teams use grid-wide barriers between score packets.
    const bool partial = op.workers < Plan.cores && !op.value_workers;
    if (partial) code << "if(index<" << op.workers << "){\n";
    command(i);
    if (partial) code << "}\n";
    code << "state.grid.barrier();\n";
    if (Plan.all_gather(i)) {
      code << "if(!index) pipeline::all_gather(io,routes,state.stage," << address(i) << ","
           << Plan.volumes[i] * 4 << "u,out,tx,rx);\nstate.grid.barrier();\n";
    } else if (!op.distributed) exchange(i, Plan.home(i), "out", true);
    code << "}\n";
  }

 public:
  std::string generate(unsigned chips) {
    std::ostringstream out;
#ifdef SONIC_BFP8_ACTIVATIONS
    out << "asm(\".equ SONIC_BFP8_ACTIVATIONS, 1\");\n"
           "#include \"blackhole_bfp_output.hpp\"\n";
#endif
    out << "#include \"blackhole_device.hpp\"\n";
    if constexpr (stem_pool) out << "#include \"blackhole_stem_pool.hpp\"\n";
#ifdef SONIC_BFP8_WEIGHTS
    out << "asm(\".equ SONIC_BFP8_WEIGHTS, 1\");\n";
#endif
#ifdef SONIC_BFP8_FOLDED
    if constexpr (tiles_per_pass == 1) out << "#define SONIC_BFP8_SINGLE_TILE 1\n";
    out << "asm(\".equ SONIC_BFP8_FOLDED, 1\");\n#include \"blackhole_bfp_stream.hpp\"\n";
#else
    if constexpr (streaming) out << "#include \"blackhole_stream.hpp\"\n";
#endif
    for (int i = 0; i < Plan.size; ++i)
      if (!Plan.skip[i] && RgbStem::selected(Plan, i)) {
        out << "#include \"blackhole_stem.hpp\"\n";
        break;
      }
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.pooled_projection; }))
      out << "#include \"blackhole_pooled_projection.hpp\"\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.replica_bytes; }))
      out << "#include \"blackhole_multicast.hpp\"\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.convolution >= 0; }))
      out << "#include \"blackhole_normalized_image.hpp\"\nasm(\".equ SONIC_EPILOGUE, 1\");\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.channel_chain; }))
      out << "#include \"blackhole_channels.hpp\"\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.layer_norm; }))
      out << "#include \"blackhole_layer_norm.hpp\"\n";
    if (Plan.collective)
      out << "#include \"blackhole_shard.hpp\"\n#include \"blackhole_halo.hpp\"\n"
             "#include \"blackhole_group_norm.hpp\"\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.local_residual; }))
      out << "asm(\".equ SONIC_RESIDUAL_LOCAL, 1\");\n";
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.sfpu || (a.storage_bytes && !a.bfp_columns); }))
      out << "asm(\".equ SONIC_VECTOR, 1\");\n";
    for (int i = 0; i < Plan.size; ++i) {
      if (!Plan.skip[i] && Plan.pool_strip(i)) {
        out << "asm(\".equ SONIC_POOL, 1\");\n";
        break;
      }
    }
    for (Op kind : {Op::gelu, Op::silu}) {
      for (int i = 0; i < Plan.size; ++i) {
        const auto& a = actions[i];
        if (a.sfpu && a.channel_chain && nodes[i].kind == kind &&
            vector_nonlinear(kind, a.args[2] >= 0, a.args[3] >= 0)) {
          out << "asm(\".equ " << (kind == Op::gelu ? "SONIC_ADD_GELU" : "SONIC_AFFINE_SILU") << ", 1\");\n";
          break;
        }
      }
    }
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.row_input; }))
      out << "asm(\".equ SONIC_ROW_INPUT, 1\");\n";
    for (int i = 0; i < Plan.size; ++i) {
      const auto& a = actions[i];
      if (a.row_input && Plan.kernel(i).kind == Op::convolution && blocking::patch_channels(Plan, i, a.blocking, true)) {
        out << "asm(\".equ SONIC_PATCH_ZERO, 1\");\n";
        break;
      }
    }
    if constexpr (std::ranges::any_of(actions, [](const auto& a) { return a.broadcast_lhs; }))
      out << "asm(\".equ SONIC_BROADCAST_LHS, 1\");\n";
    out << "namespace sonic::blackhole {\n";
    if (Plan.stages > 1) {
      out << "[[gnu::used,gnu::section(\".routes\")]] constexpr pipeline::Edge routes[]={\n";
      for (unsigned i = 1; i < Plan.stages; ++i)
        out << "pipeline::" << (chips == 4 ? "quietbox" : "galaxy") << "[" << i-1 << "],\n";
      out << "};\n";
    }
    if constexpr (Plan.resident || Plan.batch_tiles > 1) {
      // The host sets the third word of the completion line on every
      // launch. 0 runs cold, 1 reuses pinned pages and 2 only fills them.
      if constexpr (Plan.resident)
        code << "const auto mode=*reinterpret_cast<volatile unsigned*>(done+8);\n"
                "if(mode!=1){\n";
      for (int i = 0; i < Plan.size; ++i) {
        const auto& a = actions[i];
        if (!a.pinned) continue;
        code << "io.preload(" << a.address << "u," << a.preload - 1 << "u," << Plan.input_bytes(i)
             << (Plan.packed_input[i] ? ",true" : "") << ");\n";
      }
      code << "state.grid.barrier();\n";
      if constexpr (Plan.resident)
        code << "if(mode==2){ *reinterpret_cast<volatile unsigned*>(done)=1; return; }\n}\n";
    }
    if constexpr (Plan.batch_tiles > 1) {
      static_assert(Plan.stages == 1 && !Plan.collective && !actions[Plan.batch_input].preload);
      static_assert(Plan.barrier_after(Plan.size - 1));
      code << "for(unsigned batch_index=0;batch_index<" << Plan.batch_tiles << ";batch_index+=" << tiles_per_pass << "){\n";
    }
    if (Plan.collective) {
      // A later stage can participate in a shard before its local operations
      // run. Load persistent operands on every reader before any such use.
      bool barrier = false;
      for (int i = 0; i < Plan.size; ++i) {
        const auto& a = actions[i];
        if (!a.preload || a.load_before != -1) continue;
        code << "if((" << a.readers << "u>>state.stage)&1u) io.preload(" << a.address
             << "u," << a.preload-1 << "u," << Plan.input_bytes(i) << "u"
             << (Plan.packed_input[i] ? ",true" : "") << ");\n";
        barrier = true;
      }
      if (barrier) code << "state.grid.barrier();\n";
    } else code << "switch(state.stage) {\n";
    for (unsigned stage = 0; stage < Plan.stages; ++stage) {
      if (Plan.collective) {
        if (stage < Plan.first_stage || stage >= Plan.first_stage + Plan.length) continue;
        code << "if(state.stage==" << stage << "){\n";
      } else code << "case " << stage << ":{\n";
      const bool receive = stage && crossing(stage - 1, false);
      // All tagged reads for one consumer share a transaction ID.
      // Every stripe owner must drain its own counter before publishing.
      unsigned waits[Plan.size]{};
      for (const auto& a : actions)
        if (a.prefetch_id && (a.readers & (1u << stage))) waits[a.load_before] = a.prefetch_id;
      auto drain = [&](int op) {
        if (op < 0 || !waits[op]) return false;
        code << "io.wait_preload(" << waits[op] << ");\n";
        waits[op] = 0;
        return true;
      };
      auto preload = [&](int op) {
        bool loaded = false;
        for (int i = 0; i < Plan.size; ++i) {
          const auto& a = actions[i];
          if (!a.preload || a.pinned || !(a.readers & (1u << stage))) continue;
          if ((a.prefetch_id ? a.prefetch_at : a.load_before) != op) continue;
          code << "io.preload(" << a.address << "u," << a.preload - 1 << "u," << Plan.input_bytes(i);
          if (a.prefetch_id) code << (Plan.packed_input[i] ? ",true," : ",false,") << a.prefetch_id;
          else if (Plan.packed_input[i]) code << ",true";
          code << ");\n";
          loaded |= !a.prefetch_id;
        }
        return drain(op) || loaded;
      };
      bool pending = (!Plan.collective && preload(-1)) || receive;
      bool running = false;
      int prefetched = -1;
#ifdef SONIC_BFP8_FOLDED
      static constexpr auto filters = folded_filters(Plan);
#endif
      auto replica_target = [&](int op) -> std::string {
#ifdef SONIC_BFP8_FOLDED
        if (filters.op[op].alternate) return "work.stream.alternate";
#endif
        return "state.sram+" + std::to_string((Plan.sram_bytes - actions[op].replica_bytes) / 4);
      };
      auto replicate = [&](int op, bool async) {
        const auto& a = actions[op];
        const auto bytes = a.replica_bytes;
        code << "io.local_rhs=replicate_filter<"
             << (async ? 1 : StreamLayout::replica_group(a.workers, a.channel_teams, bytes))
             << (async ? ",true" : "") << ">(io,state.grid," << address(a.args[1])
             << "," << replica_target(op) << "," << bytes << "," << a.channel_teams;
#ifdef SONIC_BFP8_FOLDED
        if (async) code << ",index & 1";
#endif
        code << ");\n";
      };
      for (int i = 0; i < Plan.size; ++i) {
        if (Plan.skip[i] || actions[i].stage != stage) continue;
#ifdef SONIC_BFP8_FOLDED
        // The spatial mean dispatch also completed FC and bias. Their
        // operands were pinned and no further grid barriers are needed.
        if (i >= Plan.size - 2) continue;
#endif
        // BRISC can only push Tensix instructions when the matching
        // TRISC is in reset. Return ownership before the next kernel.
        bool stream = actions[i].stream;
#ifdef SONIC_BFP8_FOLDED
        stream |= actions[i].local_residual;
#endif
        if (running && !stream) {
          code << "harts::stop();\n";
          running = false;
        }
        if (actions[i].split) {
          if (pending) code << "state.grid.barrier();\n";
          pending = false;
          code << "}\n";
          collective(i);
          code << "if(state.stage==" << stage << "){\n";
          continue;
        }
        if ((preload(i) || pending) && Plan.workers[stage] > 1) code << "state.grid.barrier();\n";
        pending = false;
        const bool subset = !actions[i].norm_first && actions[i].workers < Plan.workers[stage];
        if (subset) code << "if(index<" << actions[i].workers << "){\n";
#ifdef SONIC_BFP8_FOLDED
        if (filters.op[i].prefetched) {
          const auto& action = actions[i];
          if (!FilterColumns<folded_workers>::push(action.channel_teams, action.replica_bytes) &&
              !FilterColumns<folded_workers>::selected(action.channel_teams, action.replica_bytes) &&
              StreamLayout::replica_group(action.workers, action.channel_teams, action.replica_bytes) > 1) {
            code << "work.stream.share_filter(io,state.grid," << address(actions[i].args[1]) << ","
                 << actions[i].replica_bytes << ");\n";
            const auto& kernel = Plan.kernel(i);
            const auto blocks = folded_peer_blocks(tiles_per_pass * kernel.dim(0),
                tiles_per_pass * Plan.volumes[i] / Plan.width(i), kernel.kh, kernel.sh,
                Plan.width(action.args[0]), Plan.width(i));
            if (blocks < action.workers)
              code << "if(index>=" << blocks << ") finish_filter(12);\n";
          }
          code << "io.local_rhs=work.stream.arriving;\n";
        } else
#endif
        if (actions[i].replica_for >= 0) {
          prefetched = actions[i].replica_for;
          replicate(prefetched, true);
        } else if (actions[i].replica_bytes && i != prefetched) {
          replicate(i, false);
        }
        if (stream && !running) {
          if constexpr (stem_pool) code << "stem_active() = 0;\n";
          code << "bh_split_init();\nwork.stream.launch();\n";
          running = true;
        }
#ifdef SONIC_BFP8_FOLDED
        if (const int j = filters.op[i].next; j >= 0) {
          const auto& next = actions[j];
          const auto bytes = next.replica_bytes;
          code << "work.stream.prefetch<" << next.channel_teams << "," << bytes << ">(state.grid,"
               << address(next.args[1]) << "," << replica_target(j) << ");\n";
        }
#endif
        // The paired stem already wrote this pool result. Keep the
        // scheduler's preload and barrier for the consumer.
        if (!i || !RgbStem::pooled(Plan, i - 1)) command(i);
#ifdef SONIC_BFP8_FOLDED
        if (filters.op[i].next >= 0) code << "work.stream.finish_prefetch();\n";
        if (actions[i].replica_for >= 0) code << "finish_filter(0, index & 1);\n";
#else
        if (actions[i].replica_for >= 0) code << "finish_filter();\n";
#endif
        if (actions[i].replica_bytes) code << "io.local_rhs=nullptr;\n";
        if (subset) code << "}\n";
        if (Plan.workers[stage] > 1 && Plan.barrier_after(i) && !RgbStem::pooled(Plan, i)) {
          // The next operation's tagged reads were issued no later than
          // this operation's entry. Publish them with its result. Fresh
          // uploads stay after the barrier, since they can reuse inputs.
          if constexpr (Plan.stages == 1 && !Plan.collective) {
            int next = i + 1;
            while (next < Plan.size && Plan.skip[next]) ++next;
            if (next < Plan.size) drain(next);
          }
          code << "state.grid.barrier();\n";
        }
      }
      if (running) code << "harts::stop();\n";
      const bool send = stage + 1 < Plan.stages && crossing(stage, true);
      if (Plan.collective && send) code << "state.grid.barrier();\n";
      code << (Plan.collective ? "}\n" : "break;}\n");
    }
    if (!Plan.collective) code << "}\n";
    if constexpr (Plan.batch_tiles > 1) code << "}\n";
#ifdef SONIC_BFP8_FOLDED
    out << "static_assert(sizeof(StemPool) <= sizeof(ConvStream));\n";
#endif
    out << "union Scratch {\n";
    for (const auto& field : scratch) out << field << ";\n";
    out << "};\nusing Memory = DeviceMemory<Scratch," << std::max<std::size_t>(16, Plan.sram_bytes / 4) << ">;\n";
    out << R"(
constexpr unsigned stack_bytes = 16384, completion_bytes = 64;
constexpr unsigned reserve = sizeof(Memory) + stack_bytes + completion_bytes;
static_assert(reserve < 1536 * 1024, "SONIC_MEMORY_BUDGET_EXCEEDED");
constexpr unsigned done = 1536 * 1024 - reserve;
[[gnu::section(".layout"),gnu::used]] constexpr Entry layout[] = {
  {"grid_address",done+completion_bytes},
  {"stage_address",done+completion_bytes+__builtin_offsetof(Memory,stage)},
  {"done",done}, {"reserved",reserve},
  {"l1_stack_bytes",stack_bytes}, {"l1_completion_bytes",completion_bytes},
  {"l1_scratch_bytes",sizeof(Scratch)}, {"l1_arena_bytes",sizeof(Memory::sram)},
  {"l1_state_bytes",sizeof(Memory) - sizeof(Scratch) - sizeof(Memory::sram)}
};
)";
    // BRISC selects a worker entry while the other harts are in reset.
    // The second word in the 64-byte completion area holds the selector.
    if constexpr (streaming && stem_pool) out << R"(
inline volatile unsigned& stem_active() {
  return *reinterpret_cast<volatile unsigned*>(done+4);
}
)";
    if constexpr (streaming || stem_pool) {
      out << R"(
extern "C" [[noreturn]] void bh_worker(unsigned role) {
  auto& work = reinterpret_cast<Memory*>(done+completion_bytes)->work;
)";
      if constexpr (streaming && stem_pool) out << "  if (stem_active())";
      if constexpr (stem_pool) out << "  work.stem_pool.worker(role);\n";
      if constexpr (streaming) out << "  work.stream.worker(role);\n";
      out << "}\n";
    }
    out << R"(extern "C" void block(){
  auto& state = *reinterpret_cast<Memory*>(done+completion_bytes);
  auto& io = state.io;
  auto& work = state.work;
  const unsigned index = state.grid.index;
  io.core_index = index;
  io.core_count = state.grid.count;
  io.arena = state.sram;
  io.local_rhs = nullptr;
  unsigned tx = 0, rx = 0;
)" << code.str() << R"(  *reinterpret_cast<volatile unsigned*>(done) = 1;
}
}
)";
    return out.str();
  }
};
}  // namespace sonic::blackhole
