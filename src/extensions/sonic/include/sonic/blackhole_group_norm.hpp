#pragma once

#include "blackhole_grid.hpp"
#include "blackhole_pipeline.hpp"
#include "blackhole_pointwise.hpp"

namespace sonic::blackhole {

// Single-image NHWC group normalization. Each worker owns complete channel
// groups within its chip's pixel band. Only group statistics cross links.
template <unsigned Resident>
struct alignas(64) GroupNormBlock {
  static constexpr unsigned capacity = Resident ? Resident : 8192, max_groups = 64;
  float data[capacity], mean[max_groups], variance[max_groups], other[max_groups];

  // Reduce from both ends of the chain to the middle, then return the
  // same sums to every rank. The two directions share a ticket per port.
  template <unsigned N>
  [[gnu::noinline]] static void all_reduce(const pipeline::Edge (&route)[N], unsigned rank,
                                          unsigned& right, unsigned& left, float* sums, unsigned groups) {
    constexpr unsigned middle = N / 2;
    const unsigned bytes = groups * sizeof(float);
    pipeline::Packet packet;
    auto merge = [&] {
      for (unsigned i = 0; i < groups; ++i) sums[i] += packet.data[i];
    };
    if (rank && rank <= middle) {
      pipeline::packet_exchange<false, false>(packet, route[rank-1].child_port, bytes, left, 0, true);
      merge();
    }
    if (rank >= middle && rank < N) {
      pipeline::packet_exchange<false, true>(packet, route[rank].parent_port, bytes, right, 0, true);
      merge();
    }
    for (unsigned i = 0; i < groups; ++i) packet.data[i] = sums[i];
    if (rank < middle) {
      const unsigned port = route[rank].parent_port;
      pipeline::packet_exchange<true, true>(packet, port, bytes, right, 0, true);
      pipeline::packet_exchange<false, true>(packet, port, bytes, right, 0, true);
    } else if (rank > middle) {
      const unsigned port = route[rank-1].child_port;
      pipeline::packet_exchange<true, false>(packet, port, bytes, left, 0, true);
      pipeline::packet_exchange<false, false>(packet, port, bytes, left, 0, true);
    }
    for (unsigned i = 0; i < groups; ++i) sums[i] = packet.data[i];
    if (rank && rank <= middle)
      pipeline::packet_exchange<true, false>(packet, route[rank-1].child_port, bytes, left, 0, true);
    if (rank >= middle && rank < N)
      pipeline::packet_exchange<true, true>(packet, route[rank].parent_port, bytes, right, 0, true);
  }

  // Keep the original four-way sum order using Grid epochs. All cores
  // have this scratch at the same address. Children publish partial sums
  // before signalling, and the parent writes the result before release.
  template <unsigned N>
  void combine(grid::Grid& team, const pipeline::Edge (&route)[N], unsigned rank,
               unsigned& right, unsigned& left, float* sums, unsigned groups) {
    const auto addr = reinterpret_cast<__UINTPTR_TYPE__>(sums);
    const unsigned bytes = groups * sizeof(float), first = 4 * team.index + 1;
    const unsigned epoch = ++team.generation;
    for (unsigned j = 0; j < 4 && first + j < team.count; ++j) {
      grid::Grid::wait(team.arrived[j], epoch);
      noc::transfer<false>(grid::coord(first + j), reinterpret_cast<__UINTPTR_TYPE__>(other), addr, bytes);
      for (unsigned g = 0; g < groups; ++g) sums[g] += other[g];
    }
    if (team.index) {
      asm volatile("fence iorw, iorw" ::: "memory");
      auto& slot = team.arrived[(team.index - 1) % 4];
      slot = epoch;
      grid::Grid::signal((team.index - 1) / 4, slot);
      grid::Grid::wait(team.released, epoch);
      asm volatile("fence iorw, iorw" ::: "memory");
    } else {
      all_reduce(route, rank, right, left, sums, groups);
    }
    team.released = epoch;
    for (unsigned j = 0; j < 4 && first + j < team.count; ++j) {
      noc::transfer<true>(grid::coord(first + j), addr, addr, bytes);
      grid::Grid::signal(first + j, team.released);
    }
  }

  template <class IO, unsigned N>
  [[gnu::noinline]] void run(IO& io, grid::Grid& team, const pipeline::Edge (&route)[N], unsigned rank,
                            unsigned& right, unsigned& left, unsigned src, unsigned dst, float epsilon,
                            unsigned first, unsigned last, unsigned pixels, unsigned groups, unsigned width) {
    // Assign whole 64-byte aligned runs, even when a worker begins or
    // ends partway through a pixel. Groups and widths are multiples of 4.
    const unsigned unit = width % 8 ? 4 : width % 16 ? 2 : 1;
    const unsigned units = (last - first) * groups / unit;
    const unsigned share = units / team.count, extra = units % team.count;
    const unsigned start = first * groups + unit * (share * team.index + (team.index < extra ? team.index : extra));
    const unsigned count = unit * (share + (team.index < extra));
    const float scale = reciprocal(static_cast<float>(pixels * width));

    // With a fully resident band, save centered values as we compute
    // variance. The last pass then performs just one multiply per value.
    // The streaming path instead keeps a prefix and rereads the tail.
    const unsigned chunk = capacity / 4 / (unit * width) * unit;
    const unsigned held = count * width <= capacity ? count : 3 * chunk;
    for (unsigned pass = 0; pass < 3; ++pass) {
      float* sums = pass == 0 ? mean : variance;
      if (pass != 2) {
        for (unsigned g = 0; g < groups; ++g) sums[g] = 0;
      }
      for (unsigned k = 0; k < count;) {
        const unsigned n = k == 0 ? held : (count - k < chunk ? count - k : chunk);
        float* line = data + (k ? held * width : 0);
        const unsigned offset = (start + k) * width * sizeof(float), bytes = n * width * sizeof(float);
        if (!pass || k) io.read(src + offset, line, bytes);
        unsigned group = (start + k) % groups;
        for (unsigned j = 0; j < n; ++j) {
          float* x = line + j * width;
          if (pass == 2) {
            for (unsigned d = 0; d < width; ++d)
              x[d] = (Resident ? x[d] : x[d] - mean[group]) * variance[group];
          } else {
            float sum = 0;
            // Read the mean once before overwriting any centered values.
            const float center = pass ? mean[group] : 0;
            for (unsigned d = 0; d < width; ++d) {
              if (pass == 0) sum += x[d];
              else {
                const float delta = x[d] - center;
                sum += delta * delta;
                if constexpr (Resident) x[d] = delta;
              }
            }
            sums[group] += sum;
          }
          if (++group == groups) group = 0;
        }
        if (pass == 2) io.write(dst + offset, line, bytes);
        k += n;
      }
      if (pass == 2) break;
      combine(team, route, rank, right, left, sums, groups);
      for (unsigned g = 0; g < groups; ++g) {
        const float avg = sums[g] * scale;
        sums[g] = pass == 0 ? avg : Elementwise::divide(1.f, Elementwise::unary(Op::sqrt, avg + epsilon));
      }
    }
  }
};

using GroupNorm = GroupNormBlock<0>;
}  // namespace sonic::blackhole
