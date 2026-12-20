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
  [[gnu::noinline]] void preload(unsigned addr, unsigned src, unsigned bytes, bool dual_port = false) {
    const unsigned first = addr - sram_base;
    const unsigned first_page = first / sram_stripe;
    const unsigned skip = (core_index + core_count - first_page % core_count) % core_count;
    for (unsigned page = first_page + skip; page * sram_stripe < first + bytes; page += core_count) {
      const unsigned inside = page == first_page ? first % sram_stripe : 0;
      const unsigned used = page * sram_stripe + inside - first;
      const unsigned available = sram_stripe - inside;
      const unsigned count = available < bytes - used ? available : bytes - used;
      const unsigned offset = page / core_count * sram_stripe + inside;
      // Alternate complete destination pages between two DRAM endpoints.
      // Even if the source crosses a bank boundary, keep its page on
      // the same port number of each bank without adding requests.
      copy<false>(src + used, arena + offset / sizeof(float), count, dual_port ? page % 2 : 0);
    }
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
