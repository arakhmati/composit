#pragma once

// Shared by the host expression planner and freestanding RV32 kernels.
namespace sonic::graph {
enum class Op : unsigned char {
  none, Input, reshape, transpose, matmul, embedding, convolution, pool, interpolate,
  sum, mean, max, abs, exp, sqrt, relu, silu, gelu, add, subtract, multiply, divide, causal_mask
};

}  // namespace sonic::graph
