#pragma once

#include <initializer_list>

#include "blackhole_activation.hpp"
#include "graph_op.hpp"

namespace sonic::blackhole::isa {

// Blackhole SFPLOAD/SFPSTORE use four Dst rows, with address bit 1
// selecting the even or odd columns. Interleave the two halves to cover
// the two-cycle MAD latency. Allocate 32 rows per strip operand or
// 64 rows per operand for an eight-row convolution panel.
// https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/SFPMAD.md
consteval void vector_instructions(auto begin, auto end, auto issue, auto encode) {
  using graph::Op;
  using word = unsigned;
  begin("bh_vector_negative_zero");
  // A negative zero addend preserves the sign of a zero product. TTSim
  // does not support the NEGATE_VC modifier on SFPMUL.
  issue("SFPLOADI L4 = -0.0", encode(0x71, (4 << 20) | 0x8000));
  end();
  begin("bh_vector_end_relu");
  issue("SFPENCC disable lane masking", encode(0x8a, (2 << 12) | 10));
  end();

  auto transfer = [&](bool store, word reg, word base) consteval {
    for (word h = 0; h < 2; ++h) {
      // The second store advances Dst by four rows using address mode 3.
      const word mode = store && h ? 3 : 0;
      issue(store ? "SFPSTORE" : "SFPLOAD",
            encode(store ? 0x72 : 0x70, ((reg + h) << 20) | (3 << 16) | (mode << 13) | (base + 2 * h)));
    }
  };
  auto kernel = [&](const char* name, const char* repeat, std::initializer_list<Op> ops,
                    bool relu = false, word stride = 32) consteval {
    // Record and execute the first 64 floats. One REPLAY then handles
    // each remaining group using the same separately rounded operations.
    const word words = 4 + 4 * ops.size() + (relu ? 10 : 0);
    begin(name);
    if (relu) issue("SFPENCC enable all lanes", encode(0x8a, (3 << 12) | 10));
    issue("REPLAY record and execute", encode(0x04, (words << 4) | 3));
    transfer(false, 0, 0);
    word base = 0;
    for (Op op : ops) {
      transfer(false, 2, base += stride);
      for (word h = 0; h < 2; ++h) {
        if (op == Op::multiply)
          issue("SFPMAD x*y + (-0)", encode(0x84, (h << 16) | ((2 + h) << 12) | (4 << 8) | (h << 4)));
        else
          issue(op == Op::subtract ? "SFPADD x-y" : "SFPADD x+y",
                encode(0x85, (10 << 16) | (h << 12) | ((2 + h) << 8) | (h << 4) | (op == Op::subtract ? 2 : 0)));
      }
    }
    if (relu) {
      // ReLU clears exactly 0x80000001..0xff800000. The packer sign
      // test alone would lose -0 and negative NaNs. Intersect the sign
      // bits of x-1 and x-1+0x00800000 using predicated integer adds.
      for (word h = 0; h < 2; ++h) {
        issue("SFPLOADI L5 = 0x00800000", encode(0x71, (5 << 20) | 0x80));
        issue("SFPIADD L3 = x-1, set negative lanes", encode(0x79, (0xfff << 12) | (h << 8) | (3 << 4) | 1));
        issue("SFPIADD L5 += L3, keep negative lanes", encode(0x79, (3 << 8) | (5 << 4)));
        issue("SFPMOV zero to selected lanes", encode(0x7c, (9 << 8) | (h << 4)));
        issue("SFPENCC enable all lanes", encode(0x8a, (3 << 12) | 10));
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
  kernel("bh_vector_add_relu", "bh_repeat_add_relu", {Op::add}, true);
  kernel("bh_vector_affine_relu", "bh_repeat_affine_relu", {Op::multiply, Op::add}, true);
  kernel("bh_vector_normalize_affine_relu", "bh_repeat_normalize_affine_relu",
         {Op::subtract, Op::multiply, Op::multiply, Op::add}, true);
  kernel("bh_vector_epilogue", "bh_repeat_epilogue", {Op::subtract, Op::multiply, Op::multiply, Op::add}, false, 64);
  kernel("bh_vector_epilogue_relu", "bh_repeat_epilogue_relu",
         {Op::subtract, Op::multiply, Op::multiply, Op::add}, true, 64);
  begin("bh_vector_activation_setup");
  issue("SFPENCC all lanes", encode(0x8a, (3 << 12) | 10));
  word reg = 11;
  for (float f : {2.f, -0.f, 0x1.8p23f, 1.44269504f}) {
    const word bits = __builtin_bit_cast(word, f);
    issue("SFPLOADI high", encode(0x71, bits >> 16));
    if (bits & 0xffff) issue("SFPLOADI low", encode(0x71, (10 << 16) | (bits & 0xffff)));
    issue("SFPCONFIG broadcast constant", encode(0x91, reg++ << 4));
  }
  end();
  begin("bh_vector_add_gelu");
  activation_group<Op::gelu>(issue);
  end();
  begin("bh_vector_affine_silu");
  activation_group<Op::silu>(issue);
  end();
}
}  // namespace sonic::blackhole::isa
