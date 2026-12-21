#pragma once

#include "blackhole_flash.hpp"
#include "blackhole_image.hpp"
#include "blackhole_grid.hpp"
#include "blackhole_io.hpp"
#include "blackhole_pipeline.hpp"
#include "blackhole_pointwise.hpp"

namespace sonic::blackhole {
template <unsigned... Dims>
inline constexpr unsigned dims[] = {Dims..., 0};

struct GraphIO : DeviceIO {
  unsigned bias, row_stride, col_stride;
  const float* local_rhs;

  float mask(unsigned row, unsigned col) {
    return bias == ~0u ? 0.0f : get(bias + 4 * (row * row_stride + col * col_stride));
  }

  // Each core owns every core_count-th stripe. The read destination is
  // already its final local address, so prefetch needs no extra copies.
  [[gnu::noinline]] void preload(unsigned addr, unsigned src, unsigned bytes, bool dual_port = false, unsigned id = 0) {
    const unsigned first = addr - sram_base;
    const unsigned first_page = first / sram_stripe;
    // Find the first page owned by this worker at or after first_page.
    unsigned group = page_group(first_page + core_count - 1 - core_index);
    const unsigned begin = group * core_count + core_index;
    const unsigned end = first + bytes;
    if (begin * sram_stripe >= end) return;
    auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    // Every stripe preserves low address bits. Only aligned reads can
    // run ahead, since a staging buffer would be shared across requests.
    const bool direct = ((first ^ src) & 63) == 0;
    if (direct) {
      asm volatile("" ::: "memory");
      noc[5] = noc[0x148 / 4] & 0xfff;
      noc[6] = id << 10;
      noc[7] = 0x2090;
    }
    const unsigned step = core_count * sram_stripe;
    unsigned pending = 0;
    for (unsigned page = begin * sram_stripe; page < end; page += step, ++group) {
      const unsigned start = page < first ? first : page;
      const unsigned stop = end < page + sram_stripe ? end : page + sram_stripe;
      const unsigned count = stop - start;
      auto* dest = arena + (group * sram_stripe + start - page) / sizeof(float);
      const unsigned address = src + (start - first);
      const unsigned port = dual_port ? (page / sram_stripe) % 2 : 0;
      if (!direct) {
        copy<false>(address, dest, count, port);
        continue;
      }
      dram<false>(address, dest, count, port, sram_stripe, [&](unsigned target, unsigned offset, float* ptr, unsigned n) {
        noc[0] = offset;
        noc[2] = target;
        noc[3] = reinterpret_cast<__UINTPTR_TYPE__>(ptr);
        noc[8] = n;
        noc[16] = 1;
        while (noc[16]) {}
        // Tagged groups are bounded across all arguments by prefetch_plan.
        if (!id && ++pending == 128) {
          wait_preload(id);
          pending = 0;
        }
      });
    }
    if (id) noc[6] = 0;
    else if (pending) wait_preload(0);
    asm volatile("" ::: "memory");
  }

  static void wait_preload(unsigned id) {
    auto* const noc = reinterpret_cast<volatile unsigned*>(0xffb20000);
    while (noc[0x240 / 4 + id] & 255) {}
    asm volatile("" ::: "memory");
  }

  // IDs are checked on the host before conversion to unsigned device words.
  void embedding(unsigned indices, unsigned table, unsigned out, unsigned count, unsigned width, unsigned index, unsigned cores) {
    alignas(64) float strip[256];
    for (unsigned i = index; i < count; i += cores) {
      // With a stride of one cache line or more, this worker never
      // reuses another ID in the line. Fetch only its own 32-bit word.
      if (cores >= 16) read(indices + 4 * i, strip, sizeof(float));
      const unsigned row = __builtin_bit_cast(unsigned, cores >= 16 ? strip[0] : get(indices + 4 * i));
      for (unsigned col = 0; col < width; col += 256) {
        const unsigned bytes = 4 * (width - col > 256 ? 256 : width - col);
        read(table + (row * width + col) * 4, strip, bytes);
        write(out + (i * width + col) * 4, strip, bytes);
      }
    }
  }
};

// The linker checks the generated image below this data reservation. Scratch
// is a union of just the kernels selected by the expression compiler.
template <class Scratch, unsigned Elements>
struct alignas(64) DeviceMemory {
  grid::Grid grid;
  unsigned stage;
  GraphIO io;
  Scratch work;
  alignas(64) float sram[Elements];
};

struct Entry {
  char name[24];
  unsigned value;
};
}  // namespace sonic::blackhole
