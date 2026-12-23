#pragma once

#include "blackhole_math.hpp"

// DeepSeek V4 Pro layer 0, one token at position zero. All arrays live in
// local L1. Shapes and sequencing follow DeepseekV4HyperConnection and
// DeepseekV4DecoderLayer in transformers/models/deepseek_v4/modeling_deepseek_v4.py.
namespace sonic::blackhole {

inline void normalize(float* data, unsigned width, const float* gain = nullptr) {
  // Only the head, query bottleneck, hidden and four-stream widths occur.
  // Keep the reciprocal constants in the image: BRISC has no FDIV.S.
  float inverse_width;
  switch (width) {
    case 512: inverse_width = 1.f / 512; break;
    case 1536: inverse_width = 1.f / 1536; break;
    case 7168: inverse_width = 1.f / 7168; break;
    case 28672: inverse_width = 1.f / 28672; break;
    default: __builtin_trap();
  }
  float squares[4]{};
  for (unsigned i = 0; i < width; i += 4)
    for (unsigned j = 0; j < 4; ++j) squares[j] += data[i + j] * data[i + j];
  const float sum = (squares[0] + squares[1]) + (squares[2] + squares[3]);
  const float inv = rsqrt(sum * inverse_width + 1.e-6f);
  for (unsigned i = 0; i < width; ++i) data[i] = data[i] * inv * (gain ? gain[i] : 1.f);
}

// The caller projects the RMS-normalized concatenated streams to 24 logits.
// Save four post gates and the 4x4 mixing matrix across the sublayer.
inline void collapse(const float* residual, const float* projected, const float* base,
                     const float* scale, float* gates, float* collapsed) {
  constexpr float eps = 1.e-6f;
  float pre[4];
  float* comb = gates + 4;
  for (unsigned i = 0; i < 4; ++i) {
    pre[i] = sigmoid(projected[i] * scale[0] + base[i]) + eps;
    gates[i] = 2.f * sigmoid(projected[i + 4] * scale[1] + base[i + 4]);
    float* row = comb + i * 4;
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned k = 8 + i * 4 + j;
      row[j] = projected[k] * scale[2] + base[k];
    }
    float maximum = row[0];
    for (unsigned j = 1; j < 4; ++j)
      if (row[j] > maximum) maximum = row[j];
    for (unsigned j = 0; j < 4; ++j) row[j] = exp(row[j] - maximum);
    const float inv = reciprocal(row[0] + row[1] + row[2] + row[3]);
    for (unsigned j = 0; j < 4; ++j) row[j] = row[j] * inv + eps;
  }

  // Sinkhorn starts with the row softmax above, then column normalization.
  // Each of the remaining 19 iterations normalizes both rows and columns.
  auto balance = [](float* p, unsigned stride) {
    const float inv = reciprocal(p[0] + p[stride] + p[stride * 2] + p[stride * 3] + eps);
    for (unsigned i = 0; i < 4; ++i) p[i * stride] *= inv;
  };
  for (unsigned step = 0; step < 20; ++step) {
    if (step)
      for (unsigned i = 0; i < 4; ++i) balance(comb + i * 4, 1);
    for (unsigned j = 0; j < 4; ++j) balance(comb + j, 4);
  }
  for (unsigned d = 0; d < 7168; ++d) {
    float value = 0;
    for (unsigned i = 0; i < 4; ++i) value += pre[i] * residual[i * 7168 + d];
    collapsed[d] = value;
  }
}

// comb^T @ residual + post * branch. Snapshot a column before overwriting it.
inline void expand(float* residual, const float* branch, const float* gates) {
  const float* comb = gates + 4;
  for (unsigned d = 0; d < 7168; ++d) {
    float inputs[4];
    for (unsigned i = 0; i < 4; ++i) inputs[i] = residual[i * 7168 + d];
    for (unsigned j = 0; j < 4; ++j) {
      float value = gates[j] * branch[d];
      for (unsigned i = 0; i < 4; ++i) value += comb[i * 4 + j] * inputs[i];
      residual[j * 7168 + d] = value;
    }
  }
}

// Position zero has identity RoPE and no completed 128-token compression
// groups. The two logits per head are the shared KV score and the learned
// sink. Their softmax weight for KV equals sigmoid(score - sink).
template <unsigned count>
inline void attend(float* queries, const float* kv, const float (&sinks)[count]) {
  constexpr float inv_sqrt_head_dim = 0.04419417382415922f;
  for (unsigned h = 0; h < count; ++h) {
    float* q = queries + h * 512;
    float squares = 0, dot = 0;
    for (unsigned j = 0; j < 512; ++j) {
      squares += q[j] * q[j];
      dot += q[j] * kv[j];
    }
    const float inv = rsqrt(squares * (1.f / 512) + 1.e-6f);
    const float score = sigmoid(dot * inv * inv_sqrt_head_dim - sinks[h]);
    for (unsigned j = 0; j < 512; ++j) q[j] = score * kv[j];
  }
}

}  // namespace sonic::blackhole
