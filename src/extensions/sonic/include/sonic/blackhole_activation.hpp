#pragma once

#include <initializer_list>

#include "graph_op.hpp"

namespace sonic::blackhole::isa {

// Schedule two independent groups of 32 floats together. The second
// instruction covers the two-cycle MAD latency of the first. L8..10
// are hardware constants. Set L11..14 once per strip via SFPCONFIG.
template <graph::Op activation>
consteval unsigned activation_group(auto issue) {
  static_assert(activation == graph::Op::gelu || activation == graph::Op::silu);
  constexpr bool gelu = activation == graph::Op::gelu;
  constexpr unsigned one = 10, zero = 9, two = 11, negative_zero = 12, bias = 13, log2e = 14;
  unsigned count = 0;
  auto emit = [&](const char* name, unsigned bits) {
    issue(name, bits);
    ++count;
  };
  auto constant = [&](unsigned reg, float f) {
    const unsigned bits = __builtin_bit_cast(unsigned, f);
    emit("SFPLOADI high", 0x71000000 | reg << 20 | (bits >> 16));
    if (bits & 0xffff) emit("SFPLOADI low", 0x710a0000 | reg << 20 | (bits & 0xffff));
  };
  auto load = [&](unsigned reg, unsigned row) {
    for (unsigned h : {0u, 1u})
      emit("SFPLOAD pair", 0x70030000 | (reg + h) << 20 | (row + 2 * h));
  };
  auto store = [&](unsigned reg, unsigned row, bool advance = false) {
    for (unsigned h : {0u, 1u}) {
      const unsigned mode = advance && h ? 3 : 0;
      emit("SFPSTORE pair", 0x72030000 | (reg + h) << 20 | mode << 13 | (row + 2 * h));
    }
  };
  // Even registers name pairs. Temporaries used as shared coefficients
  // are loaded into the odd member while both registers are free.
  auto mad = [&](unsigned dst, unsigned a, unsigned b, unsigned c, unsigned mod = 0) {
    for (unsigned h : {0u, 1u}) {
      auto lane = [h](unsigned reg) { return reg < 8 && !(reg & 1) ? reg + h : reg; };
      emit("SFPMAD", 0x84000000 | lane(a) << 16 | lane(b) << 12 | lane(c) << 8 | (dst + h) << 4 | mod);
    }
  };
  // Match reciprocal() in blackhole_math.hpp. Keep the numerator in
  // L0:1. L2:3 is positive, L4:5 receives its reciprocal.
  auto inverse = [&] {
    constant(7, __builtin_bit_cast(float, 0x7ef311c3u));
    for (unsigned h : {0u, 1u}) {
      emit("SFPMOV denominator", 0x7c000240 | h << 8 | h << 4);
      emit("SFPIADD seed - denominator", 0x79000746 | h << 4);
    }
    for (unsigned j = 0; j < 4; ++j) {
      mad(6, 2, 4, two, 1);
      mad(4, 4, 6, zero);
    }
  };
  auto reset = [&] { emit("SFPENCC all lanes", 0x8a00300a); };

  // Reuse the three unpacked Dst regions for the original signed
  // argument, the GELU polynomial factor and the exponential argument.
  // No partial result needs an L1 round trip.
  load(0, 0);
  load(2, 32);
  if constexpr (!gelu) {
    mad(0, 0, 2, negative_zero);
    load(2, 64);
  }
  mad(0, one, 0, 2);
  store(0, 0);
  for (unsigned h : {0u, 1u}) emit("SFPABS magnitude", 0x7d000001 | h << 8 | h << 4);
  if constexpr (gelu) {
    // Elementwise::gelu uses the small Gaussian tail for negative x.
    constant(7, 0.2316419f);
    mad(2, 0, 7, one);
    inverse();
    constant(7, 1.330274429f);
    constant(3, -1.821255978f);
    mad(2, 4, 7, 3);
    for (float coefficient : {1.781477937f, -0.356563782f, 0.319381530f}) {
      constant(7, coefficient);
      mad(2, 2, 4, 7);
    }
    constant(7, 0.3989422804f);
    mad(4, 4, 7, zero);
    mad(4, 4, 2, zero);
    store(4, 32);
    constant(7, -0.5f);
    mad(2, 0, 7, zero);
    mad(0, 2, 0, zero);
  } else {
    for (unsigned h : {0u, 1u}) emit("SFPMOV negative magnitude", 0x7c000001 | h << 8 | h << 4);
  }
  store(0, 64);

  // exp(z), z <= 0. Split off n = round(z / ln 2). The bias has
  // zero low 9 bits, so shifting (rounded + 127) gives 2^n.
  mad(2, 0, log2e, bias);
  mad(6, one, 2, bias, 2);
  for (unsigned h : {0u, 1u}) {
    emit("SFPIADD exponent bias", 0x7907f225 | h << 8 | h << 4);
    emit("SFPSHFT exponent", 0x7a017221 | h << 8 | h << 4);
  }
  for (float coefficient : {0.693145751953125f, 1.42860677e-6f}) {
    constant(5, coefficient);
    mad(0, 6, 5, 0, 1);
  }
  constant(5, 1.f / 720.f);
  constant(7, 1.f / 120.f);
  mad(6, 0, 5, 7);
  for (float coefficient : {1.f / 24.f, 1.f / 6.f, 0.5f}) {
    constant(5, coefficient);
    mad(6, 0, 6, 5);
  }
  mad(6, 0, 6, one);
  mad(6, 0, 6, one);
  mad(0, 6, 2, zero);
  load(2, 64);
  constant(7, 87.336545f);
  mad(2, one, 2, 7);
  if constexpr (gelu) {
    load(4, 32);
    mad(0, 0, 4, zero);
  }
  for (unsigned h : {0u, 1u}) {
    emit("SFPSETCC below normal range", 0x7b000200 | h << 8);
    emit("SFPMOV zero tail", 0x7c000900 | h << 4);
    reset();
  }
  if constexpr (!gelu) {
    mad(2, one, 0, one);
    inverse();
  }
  load(6, 0);
  for (unsigned h : {0u, 1u}) {
    if constexpr (gelu) {
      emit("SFPSETCC positive", 0x7b000604 | h << 8);
      emit("SFPMAD 1 - tail", 0x840aa002 | h << 8 | h << 4);
    } else {
      emit("SFPSETCC negative", 0x7b000600 | h << 8);
      emit("SFPMAD exp * reciprocal", 0x84004940 | h << 16 | h << 12 | h << 4);
    }
    reset();
  }
  mad(0, 6, gelu ? 0 : 4, negative_zero);
  store(0, 0, true);
  return count;
}

template <graph::Op activation>
inline constexpr auto activation_words = activation_group<activation>([](const char*, unsigned) {});

}  // namespace sonic::blackhole::isa
