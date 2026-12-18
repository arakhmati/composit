#pragma once

#include "blackhole_grid.hpp"
#include "blackhole_io.hpp"

namespace sonic::blackhole {

// Every matrix spans these eight physical DRAM endpoints at the same
// per-bank byte interval. The assembly walks the table when a worker's
// contiguous run of 16-column output strips crosses a bank boundary.
inline constexpr unsigned dram_coord(unsigned bank) {
  return (17 + bank / 4) | ((12 + 3 * (bank % 4)) << 6);
}
inline constexpr unsigned dram_coords[] = {
    dram_coord(0), dram_coord(1), dram_coord(2), dram_coord(3),
    dram_coord(4), dram_coord(5), dram_coord(6), dram_coord(7)};
struct WeightRange {
  unsigned begin, end;
};

extern "C" void bh_matvec(const float*, unsigned, const unsigned*, float*, unsigned, unsigned, float*, const WeightRange*);
extern "C" void bh_batch(const float*, unsigned, const unsigned*, float*, unsigned, unsigned, float*, const WeightRange*);

// A worker owns all K for its output strips, so neither partial reductions
// nor extra DRAM trips are needed. The controller owns strip 0.
template <unsigned Capacity>
struct alignas(64) Projection {
  struct alignas(64) Job {
    unsigned input, output, lanes, workers;
    WeightRange weights;
    unsigned k, strips;
    bool resident;
  } job;
  alignas(16) unsigned reset;
  volatile unsigned complete[Capacity];

  // Workers use exactly the controller's L1 offsets. Activations and results
  // travel directly over NoC, independent of the DRAM panel streams.
  template <bool Write>
  static void copy(unsigned address, unsigned bytes, unsigned peer = 0) {
    for (unsigned i = 0; i < bytes; i += noc::max_transfer) {
      const unsigned n = bytes - i < noc::max_transfer ? bytes - i : noc::max_transfer;
      noc::transfer<Write>(grid::coord(peer), address + i, address + i, n);
    }
  }

  void execute(unsigned index, float* panel) const {
    const unsigned start = index * job.strips / job.workers;
    const unsigned strips = (index + 1) * job.strips / job.workers - start;
    const unsigned first = start * job.k * 16 * sizeof(float);
    const unsigned stripe = job.weights.end - job.weights.begin;
    const unsigned bank = first / stripe;
    const unsigned offset = job.weights.begin + first - bank * stripe;
    const unsigned out = job.output + start * job.lanes * 16 * sizeof(float);
    if (index && !job.resident) copy<false>(job.input, job.k * job.lanes * sizeof(float));
    auto* x = reinterpret_cast<const float*>(job.input);
    auto* y = reinterpret_cast<float*>(out);
    if (job.lanes == 1) bh_matvec(x, offset, dram_coords + bank, y, job.k, strips * 16, panel, &job.weights);
    else bh_batch(x, offset, dram_coords + bank, y, job.k, strips * 16, panel, &job.weights);
    if (index) copy<true>(out, strips * job.lanes * 16 * sizeof(float));
#ifdef SONIC_PROFILE
    // The image initializes each core's counters once per phase. SRAM
    // survives BRISC reset, so successive projections accumulate locally.
    auto& p = *reinterpret_cast<volatile Profile*>(0x40);
    constexpr unsigned tile_bytes = 16 * 16 * sizeof(float);
    constexpr unsigned tiles_per_read = noc::max_transfer / tile_bytes;
    const unsigned depth = job.k / 16;
    const unsigned tiles = strips * depth;
    p.mma = p.mma + tiles;
    p.dram_reads = p.dram_reads + strips * ((depth + tiles_per_read - 1) / tiles_per_read);
    unsigned remaining = tiles * tile_bytes, available = job.weights.end - offset;
    for (unsigned b = bank; remaining; ++b) {
      const unsigned count = remaining < available ? remaining : available;
      auto& bytes = p.dram_read_bytes_per_bank[b];
      bytes = bytes + count;
      remaining -= count;
      available = stripe;
    }
#endif
  }

  void worker(unsigned index, float* panel) {
    copy<false>(reinterpret_cast<unsigned>(&job), sizeof(job));
    execute(index, panel);
    // Nonposted writes finish before announcing completion. The controller
    // reasserts reset as soon as every worker's output is visible.
    complete[index] = 1;
    grid::Grid::signal(0, complete[index]);
    for (;;) asm volatile(".word 0x0100000f" ::: "memory");  // PAUSE
  }

  void workers(unsigned value) {
    // SOFT_RESET_0. Only BRISC is released. Workers spend the controller's
    // scalar, KV and Ethernet work in reset, with no persistent polling.
    reset = value;
    for (unsigned i = 1; i < job.workers; ++i)
      noc::transfer<true>(grid::coord(i), reinterpret_cast<unsigned>(&reset), 0xffb121b0, sizeof(reset));
  }

  template <class Matrix>
  void run(unsigned count, unsigned lanes, const float* x, Matrix w, float* y, float* panel, bool resident) {
    if (!count || count > Capacity) __builtin_trap();
    const unsigned strips = w.n / 16;
    const unsigned active = count < strips ? count : strips;
    job = {reinterpret_cast<unsigned>(x), reinterpret_cast<unsigned>(y), lanes, active,
           {w.offset, w.offset + w.stripe()}, w.k, strips, resident};
    for (unsigned i = 1; i < active; ++i) complete[i] = 0;
    asm volatile("fence iorw, iorw" ::: "memory");
    workers(0x47000);
    execute(0, panel);
    for (unsigned i = 1; i < active; ++i) grid::Grid::wait(complete[i], 1);
    workers(0x47800);
    asm volatile("fence iorw, iorw" ::: "memory");
  }
};

}  // namespace sonic::blackhole
