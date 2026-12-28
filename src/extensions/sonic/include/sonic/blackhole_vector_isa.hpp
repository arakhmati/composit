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
  auto add_relu = [&](word scratch) consteval {
    // Blackhole SFPADD canonicalizes every NaN to 0x7fc00000
    // (SFPMAD.md, IEEE754 conformance). Thus x-1 has its high bit
    // set only for strictly negative results and +0. Clearing those
    // lanes preserves -0 and the canonical NaN. Raw inputs would
    // also need an explicit check for negative NaNs.
    for (word h = 0; h < 2; ++h) {
      issue("SFPIADD x-1, set negative lanes", encode(0x79, (0xfff << 12) | (h << 8) | (scratch << 4) | 1));
      issue("SFPMOV zero to selected lanes", encode(0x7c, (9 << 8) | (h << 4)));
      issue("SFPENCC enable all lanes", encode(0x8a, (3 << 12) | 10));
    }
  };
  auto kernel = [&](const char* name, const char* repeat, std::initializer_list<Op> ops,
                    bool relu = false, word stride = 32) consteval {
    // Record and execute the first 64 floats. One REPLAY then handles
    // each remaining group using the same separately rounded operations.
    const word words = 4 + 4 * ops.size() + (relu ? 6 : 0);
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
      if (!ops.size() || *(ops.end() - 1) != Op::add) __builtin_trap();
      add_relu(3);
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
  kernel("bh_vector_residual", "bh_repeat_residual", {Op::add}, true, 64);
  kernel("bh_vector_affine_relu", "bh_repeat_affine_relu", {Op::multiply, Op::add}, true);
  kernel("bh_vector_normalize_affine_relu", "bh_repeat_normalize_affine_relu",
         {Op::subtract, Op::multiply, Op::multiply, Op::add}, true);
  kernel("bh_vector_epilogue", "bh_repeat_epilogue", {Op::subtract, Op::multiply, Op::multiply, Op::add}, false, 64);
  kernel("bh_vector_epilogue_relu", "bh_repeat_epilogue_relu",
         {Op::subtract, Op::multiply, Op::multiply, Op::add}, true, 64);
  // In a 64- or 128-channel block, four 32-lane groups recur every
  // 128 words. Keep one group's mean, inverse, gain and bias in LRegs
  // while visiting every row of the panel. L0/L1 interleave two rows.
  begin("bh_epilogue_load_params");
  word addr = 256;
  for (word reg : {2u, 3u, 5u, 6u}) {
    issue("SFPLOAD FP32 parameter", encode(0x70, (reg << 20) | (3 << 16) | addr));
    addr += 8;
  }
  end();
  auto wide = [&](const char* record, const char* repeat, bool relu) consteval {
    const word words = 12 + (relu ? 6 : 0);
    begin(record);
    if (relu) issue("SFPENCC enable all lanes", encode(0x8a, (3 << 12) | 10));
    issue("REPLAY record and execute two rows", encode(0x04, (words << 4) | 3));
    for (word h : {0u, 1u})
      issue("SFPLOAD sums", encode(0x70, (h << 20) | (3 << 16) | (h * 8)));
    for (word h : {0u, 1u})
      issue("SFPADD x-mean", encode(0x85, (10 << 16) | (h << 12) | (2 << 8) | (h << 4) | 2));
    for (word reg : {3u, 5u})
      for (word h : {0u, 1u})
        issue("SFPMAD x*y + (-0)", encode(0x84, (h << 16) | (reg << 12) | (4 << 8) | (h << 4)));
    for (word h : {0u, 1u})
      issue("SFPADD x+bias", encode(0x85, (10 << 16) | (h << 12) | (6 << 8) | (h << 4)));
    if (relu) add_relu(7);
    for (word h : {0u, 1u})
      issue("SFPSTORE sums", encode(0x72, (h << 20) | (3 << 16) | ((h * 3) << 13) | (h * 8)));
    end();
    begin(repeat);
    issue("REPLAY two rows", encode(0x04, words << 4));
    end();
  };
  wide("bh_epilogue_rows", "bh_repeat_rows", false);
  wide("bh_epilogue_rows_relu", "bh_repeat_rows_relu", true);
  // Each input pixel occupies four Dst rows. Visit the 3x3 taps in
  // reverse so the first zero and last NaN from a forward traversal
  // survive. SFPSWAP alone ranks -0 below +0 and negative NaNs below
  // -Inf. Keep the exceptional values in L6 and L2 for a final select.
  // The stem has already applied ReLU, so its first tap supplies the
  // sign of zero if every tap is zero. Duplicate top/left edges there
  // instead of padding with -Inf. A forward scan saves the last NaN.
  auto pool = [&](bool relu) consteval {
    begin(relu ? "bh_pool_relu_strip" : "bh_pool_strip");
    auto enable = [&] consteval { issue("SFPENCC all lanes", encode(0x8a, 0x300a)); };
    enable();
    issue("SFPLOADI L3 = magnitude mask", encode(0x71, (3 << 20) | 0x7fff));
    issue("SFPLOADI L3 low bits", encode(0x71, (3 << 20) | (10 << 16) | 0xffff));
    issue("SFPLOADI L4 = +Inf", encode(0x71, (4 << 20) | 0x7f80));
    bool record = true;
    for (word pixel = 0; pixel < 4; ++pixel) {
      for (word half : {0u, 2u}) {
        issue("SFPLOADI L1 = -Inf", encode(0x71, (1 << 20) | 0xff80));
        issue("SFPLOADI L2 = no NaN", encode(0x71, 2 << 20));
        if (!relu) issue("SFPLOADI L6 = zero", encode(0x71, 6 << 20));
        for (word offset : {0u, 1u, 2u, 9u, 10u, 11u, 18u, 19u, 20u}) {
          const auto tap = relu ? offset : 20 - offset;
          issue("SFPLOAD FP32", encode(0x70, (4 << 16) | ((pixel * 2 + tap) * 4 + half)));
          if (relu && !tap) issue("SFPMOV save first tap", encode(0x7c, 6 << 4));
          const word words = relu ? 5 : 9;
          if (record) {
            record = false;
            issue("REPLAY record pool tap", encode(0x04, (words << 4) | 3));
            issue("SFPAND L5 = magnitude", encode(0x7e, (3 << 12) | (5 << 4) | 1));
            if (!relu) {
              issue("SFPSETCC L5 == 0", encode(0x7b, (5 << 8) | 6));
              issue("SFPMOV save signed zero", encode(0x7c, 6 << 4));
              enable();
            }
            issue("SFPGT L5 > +Inf", encode(0x97, (4 << 8) | (5 << 4) | 1));
            if (!relu) issue("SFPSETCC L2 == 0", encode(0x7b, (2 << 8) | 6));
            issue("SFPMOV save NaN bits", encode(0x7c, 2 << 4));
            enable();
            issue("SFPSWAP L1 = max", encode(0x92, (1 << 4) | 9));
          } else issue("REPLAY pool tap", encode(0x04, words << 4));
        }
        issue("SFPAND L5 = magnitude", encode(0x7e, (3 << 12) | (1 << 8) | (5 << 4) | 1));
        issue("SFPSETCC L5 == 0", encode(0x7b, (5 << 8) | 6));
        issue("SFPMOV restore signed zero", encode(0x7c, (6 << 8) | (1 << 4)));
        enable();
        issue("SFPSETCC L2 != 0", encode(0x7b, (2 << 8) | 2));
        issue("SFPMOV restore NaN", encode(0x7c, (2 << 8) | (1 << 4)));
        enable();
        // Mode 4 stores full FP32, preserving subnormal values.
        issue("SFPSTORE pooled FP32", encode(0x72, (1 << 20) | (4 << 16) | (pixel * 4 + half)));
      }
    }
    end();
  };
  pool(false);
  pool(true);
  begin("bh_pool_pack");
  for (word i = 0; i < 4; ++i)
    issue("PACR four FP32 rows", encode(0x41, (((i == 3) ? 2u : 1u) << 15) | (i == 3)));
  end();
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
