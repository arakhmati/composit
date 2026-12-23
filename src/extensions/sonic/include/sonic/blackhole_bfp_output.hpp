#pragma once

#include "blackhole_bfp_act.hpp"
#include "blackhole_bfp_pack.hpp"
#include "blackhole_vector.hpp"

namespace sonic::blackhole {

// Each worker owns complete 512-column panels. The bias has an even
// number of BF16 entries. Only private L1 scratch (two aligned panels)
// contains padding, so an incomplete panel cannot touch the next row.
template <class IO>
void classifier_output(IO& io, float* scratch, unsigned lhs, unsigned bias, unsigned output,
                       unsigned rows, unsigned width, unsigned index, unsigned workers) {
  if (index >= workers) return;
  constexpr unsigned panel = 512, chunks = panel / 128;
  const unsigned panels = (width + panel - 1) / panel;
  float* offset = scratch + panel;
  unsigned loaded = width;
  for (unsigned task = index; task < rows * panels; task += workers) {
    const unsigned col = task % panels * panel;
    const unsigned count = width - col < panel ? width - col : panel;
    const unsigned address = (task / panels * width + col) * sizeof(float);
    if (loaded != col) {
      io.read(bias + col * 2, offset, count * 2);
      for (unsigned i = count / 2; i < panel / 2; ++i) offset[i] = 0;
      bh_expand_bf16(offset, offset, chunks);
      loaded = col;
    }
    io.read(lhs + address, scratch, count * sizeof(float));
    for (unsigned i = count; i < panel; ++i) scratch[i] = 0;
    bh_add(scratch, offset, panel);
    bh_compress_bfp8(scratch, scratch, chunks);
    bh_expand_bfp8(scratch, scratch, chunks);
    io.write(output + address, scratch, count * sizeof(float));
  }
}

}  // namespace sonic::blackhole
