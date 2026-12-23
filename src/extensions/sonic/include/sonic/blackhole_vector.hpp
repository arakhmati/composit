#pragma once

#include "graph_op.hpp"

namespace sonic::blackhole {

// In-place FP32 strips in L1, aligned to 64 bytes. count is 64..512 in
// multiples of 64. Aliasing the inputs is safe: all loads precede packing.
extern "C" void bh_add(float* lhs, const float* rhs, unsigned count);
extern "C" void bh_sub(float* lhs, const float* rhs, unsigned count);
extern "C" void bh_mul(float* lhs, const float* rhs, unsigned count);
extern "C" void bh_affine(float* lhs, const float* gain, const float* bias, unsigned count);
extern "C" void bh_normalize_affine(float* lhs, const float* means, const float* inverses,
                                    const float* gain, const float* bias, unsigned count);
extern "C" void bh_add_relu(float* lhs, const float* rhs, unsigned count);
extern "C" void bh_affine_relu(float* lhs, const float* gain, const float* bias, unsigned count);
extern "C" void bh_add_gelu(float* lhs, const float* bias, unsigned count);
extern "C" void bh_affine_silu(float* lhs, const float* gain, const float* bias, unsigned count);
extern "C" void bh_normalize_affine_relu(float* lhs, const float* means, const float* inverses,
                                         const float* gain, const float* bias, unsigned count);

// Direct SRAM-to-SRAM residual connection. Both operands and the output
// start at local page boundaries. count is a positive multiple of 64.
extern "C" void bh_residual_local(const float* lhs, const float* rhs, float* out, unsigned count);

// Round up the fixed issue counts (call, operand setup, one pass through
// each completion poll and state restoration). Per 64 values charge the
// expanded SFPU sequence, one REPLAY and one PACR, including the first
// group executed as it is recorded. Device stalls are not measured here.
constexpr unsigned vector_cost(graph::Op, unsigned count) { return 72 + (8 + 2) * (count / 64); }
constexpr unsigned affine_cost(unsigned count) { return 88 + (12 + 2) * (count / 64); }
constexpr unsigned normalized_cost(unsigned count) { return 112 + (20 + 2) * (count / 64); }

// Each tile issues two groups of 64 values. In a 32-, 64- or
// 128-channel panel the four vectors stay in LRegs across a batch of
// strips, saving eight loads per group. Charge their initial loads
// and address updates to the fixed strip cost.
constexpr unsigned long long epilogue_cost(unsigned long long blocks, unsigned long long strips,
                                           unsigned long long tiles, unsigned long long register_tiles, bool relu) {
  return 112 * blocks + 24 * strips + (22 + (relu ? 6 : 0)) * (2 * tiles) - 16 * register_tiles;
}

constexpr bool vector_nonlinear(graph::Op op, bool scale, bool normalize) {
  return (op == graph::Op::gelu && !scale) || (op == graph::Op::silu && scale && !normalize);
}

}  // namespace sonic::blackhole
