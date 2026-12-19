#pragma once

#include <initializer_list>

#include "graph_op.hpp"

namespace sonic::blackhole::isa {

// Blackhole SFPLOAD/SFPSTORE use four Dst rows, with address bit 1
// selecting the even or odd columns. Interleave the two halves to cover
// the two-cycle MAD latency. Each operand occupies at most 32 rows.
// https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/SFPMAD.md
consteval void vector_instructions(auto begin, auto end, auto issue, auto encode) {
  using graph::Op;
  using word = unsigned;
  begin("bh_vector_negative_zero");
  // A negative zero addend preserves the sign of a zero product. TTSim
  // does not support the NEGATE_VC modifier on SFPMUL.
  issue("SFPLOADI L4 = -0.0", encode(0x71, (4 << 20) | 0x8000));
  end();

  auto transfer = [&](bool store, word reg, word base) consteval {
    for (word h = 0; h < 2; ++h) {
      // The second store advances Dst by four rows using address mode 3.
      const word mode = store && h ? 3 : 0;
      issue(store ? "SFPSTORE" : "SFPLOAD",
            encode(store ? 0x72 : 0x70, ((reg + h) << 20) | (3 << 16) | (mode << 13) | (base + 2 * h)));
    }
  };
  auto kernel = [&](const char* name, const char* repeat, std::initializer_list<Op> ops) consteval {
    // Record and execute the first 64 floats. One REPLAY then handles
    // each remaining group using the same separately rounded operations.
    const word words = 4 + 4 * ops.size();
    begin(name);
    issue("REPLAY record and execute", encode(0x04, (words << 4) | 3));
    transfer(false, 0, 0);
    word base = 0;
    for (Op op : ops) {
      transfer(false, 2, base += 32);
      for (word h = 0; h < 2; ++h) {
        if (op == Op::multiply)
          issue("SFPMAD x*y + (-0)", encode(0x84, (h << 16) | ((2 + h) << 12) | (4 << 8) | (h << 4)));
        else
          issue(op == Op::subtract ? "SFPADD x-y" : "SFPADD x+y",
                encode(0x85, (10 << 16) | (h << 12) | ((2 + h) << 8) | (h << 4) | (op == Op::subtract ? 2 : 0)));
      }
    }
    transfer(true, 0, 0);
    end();
    begin(repeat);
    issue("REPLAY 64 floats", encode(0x04, words << 4));
    end();
  };
  kernel("bh_vector_add", "bh_repeat_add", {Op::add});
  kernel("bh_vector_sub", "bh_repeat_sub", {Op::subtract});
  kernel("bh_vector_mul", "bh_repeat_mul", {Op::multiply});
  kernel("bh_vector_affine", "bh_repeat_affine", {Op::multiply, Op::add});
  kernel("bh_vector_normalize_affine", "bh_repeat_normalize_affine",
         {Op::subtract, Op::multiply, Op::multiply, Op::add});
}
}  // namespace sonic::blackhole::isa
