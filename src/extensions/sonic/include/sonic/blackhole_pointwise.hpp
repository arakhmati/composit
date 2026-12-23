#pragma once

#include "blackhole_online.hpp"
#ifdef SONIC_BFP8_ACTIVATIONS
#include "blackhole_bfp_act.hpp"
#include "blackhole_bfp_pack.hpp"
#endif
#include "blackhole_vector.hpp"
#include "graph_op.hpp"

namespace sonic::blackhole {
using graph::Op;

// Byte addresses refer to DRAM. Shapes and strides are in elements, with
// zero strides for broadcast axes. Only two strips occupy L1 regardless of
// tensor size or the length of a reduced dimension.
struct Elementwise {
  static constexpr unsigned block = 512;
  alignas(64) float scratch[2 * block];

  struct Range {
    unsigned begin, end;
  };

  // Balance whole cache lines (or whole rows for softmax). For tiny
  // outputs with fewer lines than workers, assign individual elements.
  static constexpr Range partition(unsigned size, unsigned index, unsigned cores, unsigned unit = 16) {
    if (index >= cores) return {size, size};
    if ((size + unit - 1) / unit < cores) unit = 1;
    const unsigned n = (size + unit - 1) / unit;
    const unsigned quotient = n / cores, remainder = n % cores;
    const unsigned begin = (index * quotient + (index < remainder ? index : remainder)) * unit;
    const unsigned end = begin + (quotient + (index < remainder)) * unit;
    return {begin, end < size ? end : size};
  }

  // Avoid floating-point comparisons to infinity. GCC may otherwise emit
  // FFLAGS CSR reads and writes that BRISC does not implement.
  static bool positive_infinity(float x) { return __builtin_bit_cast(unsigned, x) == 0x7f800000u; }

  static float divide(float x, float y) {
    float magnitude = __builtin_fabsf(y);
    if (magnitude == 0) return x * __builtin_copysignf(__builtin_inff(), y);
    if (positive_infinity(magnitude)) return x * __builtin_copysignf(0.0f, y);
    // Keep the Newton seed and reciprocal in the normal range.
    if (magnitude >= 0x1p125f) {
      magnitude *= 0x1p-32f;
      x *= 0x1p-32f;
    }
    return x * __builtin_copysignf(reciprocal(magnitude), y);
  }

  static float gelu(float x) {
    // Standard normal upper tail (Abramowitz and Stegun 26.2.17).
    // Evaluate the small tail directly for negative inputs.
    const float t = __builtin_fabsf(x);
    if (t > 14) return x < 0 ? x * 0.0f : x;
    const float u = reciprocal(1.0f + 0.2316419f * t);
    float p = 1.330274429f * u - 1.821255978f;
    p = p * u + 1.781477937f;
    p = p * u - 0.356563782f;
    p = p * u + 0.319381530f;
    const float tail = (0.3989422804f * u * p) * exp(-0.5f * t * t);
    return x * (x < 0 ? tail : 1.0f - tail);
  }

  static float unary(Op op, float x) {
    switch (op) {
      case Op::abs: return __builtin_fabsf(x);
      case Op::relu: return x < 0 ? 0 : x;
      case Op::exp: return exp(x);
      case Op::sqrt:
        if (x == 0 || positive_infinity(x)) return x;
        return x < 0 ? __builtin_nanf("") : x * rsqrt(x);
      case Op::silu: return x * sigmoid(x);
      case Op::gelu: return gelu(x);
      default: return x;  // Transpose changes only the indexing.
    }
  }

  // Match the separate add, sqrt and channel reciprocal operations,
  // including their FP32 rounding. Even the largest finite FP32 square
  // root stays below divide's numerator-rescaling threshold.
  template <class IO>
  void prepare_norm(IO& io, unsigned variance, unsigned eps, unsigned out,
                    unsigned size, unsigned index, unsigned workers) {
    const auto [begin, end] = partition(size, index, workers);
    io.read(eps, scratch, sizeof(float));
    const float epsilon = scratch[0];
    for (unsigned j = begin; j < end; j += block) {
      const unsigned count = end - j < block ? end - j : block;
      io.read(variance + j * 4, scratch, count * 4);
      for (unsigned k = 0; k < count; ++k) {
        const float sum = __builtin_assoc_barrier(scratch[k] + epsilon);
        scratch[k] = divide(1.0f, unary(Op::sqrt, sum));
      }
      io.write(out + j * 4, scratch, count * 4);
    }
  }

  // Flatten the largest suffix with a constant input stride. Most
  // elementwise expressions collapse to a single contiguous traversal.
  static unsigned span(unsigned rank, const unsigned* shape, const unsigned* strides, unsigned& step) {
    unsigned width = 1;
    step = 0;
    while (rank) {
      --rank;
      if (shape[rank] == 1) continue;
      if (width == 1) step = strides[rank];
      if (strides[rank] != step * width) break;
      width *= shape[rank];
    }
    return width;
  }

  static unsigned offset(unsigned index, unsigned rank, const unsigned* shape, const unsigned* strides) {
    unsigned result = 0;
    while (index) {
      --rank;
      result += (index % shape[rank]) * strides[rank];
      index /= shape[rank];
    }
    return result;
  }

  template <class IO>
  static void load(IO& io, unsigned address, float* data, unsigned n, unsigned step) {
    if (step == 1) io.read(address, data, n * sizeof(float));
    else if (!step) {
      const float x = io.get(address);
      for (unsigned i = 0; i < n; ++i) data[i] = x;
    } else {
      for (unsigned i = 0; i < n; ++i) data[i] = io.get(address + i * step * sizeof(float));
    }
  }

  // All three tensors start on a grid boundary. Each round of the
  // stripe distribution adds one contiguous page per worker in L1.
  // Only the final round can deliver a partial page.
  template <class IO>
  void residual_local(IO& io, unsigned a, unsigned b, unsigned out, unsigned size, unsigned index, unsigned workers) {
    constexpr unsigned words = IO::sram_stripe / sizeof(float);
    static_assert(words == 1024);
    const unsigned full = io.page_group(size / words);
    const unsigned tail = size - full * workers * words;
    const unsigned extra = tail > index * words ? tail - index * words : 0;
    const unsigned count = full * words + (extra < words ? extra : words);
    auto local = [&](unsigned address) {
      return io.arena + io.page_group((address - IO::sram_base) / IO::sram_stripe) * words;
    };
    if (count) bh_residual_local(local(a), local(b), local(out), count);
#ifdef SONIC_BFP8_ACTIVATIONS
    // Residuals are local and start at a stripe boundary. Never write
    // into the following allocation when the last stripe is partial.
    if (count && count % 128 == 0) {
      bh_compress_bfp8(local(out), local(out), count / 128);
      bh_expand_bfp8(local(out), local(out), count / 128);
    }
#endif
  }

  // Address both operands in whole 64-float SFPU groups. For a
  // broadcast, keep the second operand resident across the team's rows.
  template <Op op, bool Relu = false, class IO>
  void vector(IO& io, unsigned a, unsigned b, unsigned out, unsigned size, unsigned width,
              unsigned tile, unsigned index, unsigned workers, unsigned first = 0) {
    static_assert(op == Op::add || op == Op::subtract || op == Op::multiply);
    static_assert(!Relu || op == Op::add);
    float* right = scratch + block;
    auto apply = [&](unsigned offset, unsigned count) {
      io.read(a + offset, scratch, count * 4);
      if (!tile && a != b) io.read(b + offset, right, count * 4);
      auto* rhs = !tile && a == b ? scratch : right;
      if constexpr (op == Op::add) (Relu ? bh_add_relu : bh_add)(scratch, rhs, count);
      if constexpr (op == Op::subtract) bh_sub(scratch, rhs, count);
      if constexpr (op == Op::multiply) bh_mul(scratch, rhs, count);
      io.write(out + offset, scratch, count * 4);
    };
    if (tile) {
      const unsigned columns = width / tile, col = index % columns * tile;
      auto [begin, end] = partition(size / width, index / columns, workers / columns, 1);
      io.read(b + col * 4, right, tile * 4);
      for (unsigned row = begin; row < end; ++row) apply(((first + row) * width + col) * 4, tile);
    } else {
      auto [begin, end] = partition(size, index, workers, 64);
      for (unsigned j = begin; j < end; j += block)
        apply((first * width + j) * 4, end - j < block ? end - j : block);
    }
  }

  // A team covers one row in contiguous column tiles. Keep each worker's
  // slice of the channel vector in private L1 for every row in its band.
  template <Op op, unsigned width, unsigned workers, unsigned bias_columns, class IO>
  void bias_tiles(IO& io, unsigned a, unsigned b, unsigned out, unsigned rows, unsigned index) {
    constexpr unsigned columns = width / bias_columns;
    static_assert(width % bias_columns == 0 && workers % columns == 0);
    static_assert(op == Op::add || op == Op::subtract || op == Op::multiply || op == Op::divide);
    const unsigned col = index % columns * bias_columns;
    const auto [begin, end] = partition(rows, index / columns, workers / columns, 1);
    float* left = scratch;
    float* right = scratch + block;
    io.read(b + col * 4, right, bias_columns * 4);
    for (unsigned row = begin; row < end; ++row) {
      const unsigned offset = (row * width + col) * 4;
      io.read(a + offset, left, bias_columns * 4);
      for (unsigned j = 0; j < bias_columns; ++j) {
        if constexpr (op == Op::add) left[j] += right[j];
        if constexpr (op == Op::subtract) left[j] -= right[j];
        if constexpr (op == Op::multiply) left[j] *= right[j];
        if constexpr (op == Op::divide) left[j] = divide(left[j], right[j]);
      }
      io.write(out + offset, left, bias_columns * 4);
    }
  }

  // Transpose batches of short, wide matrices. Keep the output contiguous
  // and read each plane once per tile, avoiding cache probes per element.
  template <unsigned Planes, unsigned Width, class IO>
  void interleave(IO& io, unsigned a, unsigned out, unsigned batches, unsigned index, unsigned workers) {
    constexpr unsigned tile = Planes <= 32 ? block / Planes / 16 * 16 : block / Planes;
    static_assert(tile && tile * Planes <= block);
    constexpr unsigned tiles = (Width + tile - 1) / tile;
    auto [begin, end] = partition(batches * tiles, index, workers, 1);
    for (unsigned i = begin; i < end; ++i) {
      const unsigned batch = i / tiles * Width * Planes;
      const unsigned first = i % tiles * tile;
      const unsigned size = Width - first < tile ? Width - first : tile;
      for (unsigned c = 0; c < Planes; ++c) {
        io.read(a + (batch + c * Width + first) * 4, scratch, size * 4);
        for (unsigned j = 0; j < size; ++j) scratch[block + j * Planes + c] = scratch[j];
      }
      io.write(out + (batch + first * Planes) * 4, scratch + block, size * Planes * 4);
    }
  }

  template <class IO>
  void pointwise(IO& io, Op op, unsigned a, unsigned b, unsigned out, unsigned size, unsigned rank,
                 const unsigned* shape, const unsigned* strides_a, const unsigned* strides_b,
                 unsigned index = 0, unsigned cores = 1, unsigned first = 0, unsigned rows = 0) {
    // Partition only this chip's rows but keep global indices for broadcasts.
    const unsigned pitch = rows ? shape[rank - 1] : 0;
    // For planar inputs with a short channel axis, give each worker
    // whole cache lines from every plane. Otherwise adjacent workers
    // reload the same line at each cut through the interleaved output.
    unsigned unit = 16;
    if (op == Op::transpose && rank && shape[rank - 1] <= 16 && strides_a[rank - 1] >= 16 &&
        strides_a[rank - 1] % 16 == 0 && size / 16 / shape[rank - 1] >= cores)
      unit *= shape[rank - 1];
    auto [begin, end] = partition(rows ? rows * pitch : size, index, cores, unit);
    begin += first * pitch;
    end += first * pitch;
    float* left = scratch;
    float* right = scratch + block;
    const bool binary = op == Op::add || op == Op::subtract || op == Op::multiply || op == Op::divide;
    unsigned da, db = 0;
    const unsigned wa = span(rank, shape, strides_a, da);
    const unsigned wb = binary ? span(rank, shape, strides_b, db) : size;
    const unsigned width = wa < wb ? wa : wb;
    // The first and last strips can be partial when a partition cuts
    // through a broadcast row. Preserve the row's original stride origin.
    unsigned cached = ~0u, available = 0;
    for (unsigned base = begin - begin % width; base < end; base += width) {
      const unsigned x = a + offset(base, rank, shape, strides_a) * sizeof(float);
      const unsigned y = binary ? b + offset(base, rank, shape, strides_b) * sizeof(float) : 0;
      const unsigned stop = end - base < width ? end - base : width;
      for (unsigned j = base < begin ? begin - base : 0; j < stop; j += block) {
        const unsigned n = stop - j < block ? stop - j : block;
        const unsigned lhs = x + j * da * sizeof(float), rhs = y + j * db * sizeof(float);
        load(io, lhs, left, n, da);
        // A square uses the same strip twice. A broadcast bias can stay
        // resident across consecutive rows while its address is unchanged.
        const bool same = lhs == rhs && da == db;
        if (binary && !same && (rhs != cached || n > available)) {
          load(io, rhs, right, n, db);
          cached = rhs;
          available = n;
        }
        const float* operand = same ? left : right;
        for (unsigned i = 0; i < n; ++i) {
          switch (op) {
            case Op::causal_mask: {
              const unsigned pos = base + j + i;
              const unsigned col = pos % shape[rank - 1];
              if (col > pos / shape[rank - 1] % shape[rank - 2]) left[i] = -__builtin_inff();
              break;
            }
            case Op::add: left[i] += operand[i]; break;
            case Op::subtract: left[i] -= operand[i]; break;
            case Op::multiply: left[i] *= operand[i]; break;
            case Op::divide: left[i] = divide(left[i], operand[i]); break;
            default: left[i] = unary(op, left[i]);
          }
        }
        io.write(out + (base + j) * sizeof(float), left, n * sizeof(float));
      }
    }
  }

  // Reduce a private NHWC -> NCHW transpose in place in the schedule.
  // Each worker reads contiguous channel strips and visits spatial
  // positions in the same order as the ordinary FP32 mean reduction.
  template <unsigned Channels, unsigned Area, unsigned Tile, class IO>
  void spatial_mean(IO& io, unsigned a, unsigned out, unsigned size, unsigned index, unsigned cores) {
    static_assert(Tile <= block && Channels % Tile == 0 && Tile % 16 == 0);
    const float factor = reciprocal(static_cast<float>(Area));
    // Reserve the last strip for sums. Accumulate several consecutive
    // positions in registers before writing each channel back to L1.
    constexpr unsigned group = 6;
    float* sums = scratch + 2 * block - Tile;
    for (unsigned pos = index * Tile; pos < size; pos += cores * Tile) {
      for (unsigned c = 0; c < Tile; ++c) sums[c] = 0;
      const unsigned begin = (pos / Channels) * Channels * Area + pos % Channels;
      unsigned j = 0;
      if constexpr ((group + 1) * Tile <= 2 * block) {
        for (; j + group <= Area; j += group) {
          for (unsigned r = 0; r < group; ++r)
            io.read(a + (begin + (j + r) * Channels) * 4, scratch + r * Tile, Tile * 4);
#pragma GCC unroll 4
          for (unsigned c = 0; c < Tile; ++c) {
            float sum = sums[c];
#pragma GCC unroll 8
            for (unsigned r = 0; r < group; ++r) sum += scratch[r * Tile + c];
            sums[c] = sum;
          }
        }
      }
      for (; j < Area; ++j) {
        io.read(a + (begin + j * Channels) * 4, scratch, Tile * 4);
#pragma GCC unroll 8
        for (unsigned c = 0; c < Tile; ++c) sums[c] += scratch[c];
      }
      for (unsigned c = 0; c < Tile; ++c) sums[c] *= factor;
#ifdef SONIC_BFP8_ACTIVATIONS
      if constexpr (Tile == 128) {
        bh_compress_bfp8(sums, sums, 1);
        bh_expand_bfp8(sums, sums, 1);
      }
#endif
      io.write(out + pos * 4, sums, Tile * 4);
    }
  }

  template <class IO>
  void reduce(IO& io, Op op, unsigned a, unsigned out, unsigned size, unsigned rank,
              const unsigned* shape, const unsigned* strides_a, unsigned reduced_size,
              unsigned reduced_rank, const unsigned* reduced_shape, const unsigned* reduced_strides,
              unsigned index = 0, unsigned cores = 1) {
    const auto [begin, end] = partition(size, index, cores);
    float* left = scratch;
    float* right = scratch + block;
    unsigned step;
    const unsigned width = span(reduced_rank, reduced_shape, reduced_strides, step);
    const float factor = op == Op::mean ? reciprocal(static_cast<float>(reduced_size)) : 1;
    for (unsigned base = begin; base < end; base += block) {
      const unsigned count = end - base < block ? end - base : block;
      for (unsigned i = 0; i < count; ++i) {
        const unsigned x = a + offset(base + i, rank, shape, strides_a) * sizeof(float);
        float value = op == Op::max ? -__builtin_inff() : 0;
        for (unsigned j = 0; j < reduced_size; j += width) {
          const unsigned start = x + offset(j, reduced_rank, reduced_shape, reduced_strides) * sizeof(float);
          for (unsigned k = 0; k < width; k += block) {
            const unsigned n = width - k < block ? width - k : block;
            load(io, start + k * step * sizeof(float), left, n, step);
            if (op == Op::max) {
              for (unsigned t = 0; t < n; ++t)
                if (left[t] > value || left[t] != left[t]) value = left[t];
            } else {
              for (unsigned t = 0; t < n; ++t) value += left[t];
            }
          }
        }
        right[i] = op == Op::mean ? value * factor : value;
      }
      io.write(out + base * sizeof(float), right, count * sizeof(float));
    }
  }

  template <class IO>
  void softmax(IO& io, unsigned a, unsigned out, unsigned rows, unsigned width,
               unsigned index = 0, unsigned cores = 1) {
    const auto [begin, end] = partition(rows, index, cores, 1);
    // Keep the final 4 KiB of weights in L1. For long rows only the
    // earlier, cache-line-aligned prefix has to be read a second time.
    constexpr unsigned capacity = 2 * block;
    const unsigned prefix = width > capacity ? (width - capacity + 15) & ~15u : 0;
    const unsigned tail = width - prefix;
    for (unsigned row = begin; row < end; ++row) {
      OnlineSoftmax state{-__builtin_inff(), 0};
      const unsigned start = row * width * sizeof(float);
      for (unsigned i = 0; i < prefix; i += capacity) {
        const unsigned n = prefix - i < capacity ? prefix - i : capacity;
        io.read(a + start + i * sizeof(float), scratch, n * sizeof(float));
        state.update(scratch, n);
      }
      io.read(a + start + prefix * sizeof(float), scratch, tail * sizeof(float));
      state.update(scratch, tail);
      // Composit's standalone softmax propagates invalid rows.
      const float scale =
          state.mass == 0 || positive_infinity(state.maximum) ? __builtin_nanf("") : state.inverse();
      for (unsigned t = 0; t < tail; ++t) scratch[t] *= scale;
      io.write(out + start + prefix * sizeof(float), scratch, tail * sizeof(float));
      for (unsigned i = 0; i < prefix; i += capacity) {
        const unsigned n = prefix - i < capacity ? prefix - i : capacity;
        io.read(a + start + i * sizeof(float), scratch, n * sizeof(float));
        for (unsigned t = 0; t < n; ++t) scratch[t] = exp(scratch[t] - state.maximum) * scale;
        io.write(out + start + i * sizeof(float), scratch, n * sizeof(float));
      }
    }
  }
};

}  // namespace sonic::blackhole
