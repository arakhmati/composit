#pragma once

#include "arena.hpp"

#include <array>
#include <cstdint>

namespace sonic::blackhole {

// One Tensix tile. The low 4 KiB contain the BRISC program and completion
// word. All data transfers are whole 64-byte cache lines, including edges.
constexpr std::size_t boot = 4096;
constexpr std::size_t l1_capacity = 1536 * 1024;
constexpr std::size_t a_bytes = 8 * 16 * sizeof(float);
constexpr std::size_t b_bytes = 16 * 16 * sizeof(float);
constexpr std::size_t c_bytes = a_bytes;
constexpr std::size_t dram_base = 0x10000;
constexpr std::size_t dram_capacity = 0xff000000 - dram_base;

struct symbol {
  const char* name;
  std::uint64_t value;
};

constexpr auto noc0(unsigned bank) {
  return (17 + bank / 4) | ((12 + 3 * (bank % 4)) << 6);
}

// A panel holds all K blocks of an A block-row or a B block-column.
// Keep the panel that saves the most DRAM reads among the schedules that
// fit. Ties prefer the smaller footprint. A single streaming tile per
// operand still suffices when neither panel fits.
template <std::size_t M, std::size_t K, std::size_t N, std::size_t Limit, bool Reuse>
struct gemm {
  static_assert(M && K && N);
  static constexpr auto rows = (M - 1) / 8 + 1;
  static constexpr auto depth = (K - 1) / 16 + 1;
  static constexpr auto cols = (N - 1) / 16 + 1;
  static constexpr auto budget = std::min(Limit, l1_capacity);
  static_assert(rows <= dram_capacity / a_bytes / depth &&
                cols <= dram_capacity / b_bytes / depth &&
                rows <= dram_capacity / c_bytes / cols, "Blackhole tensor exceeds one DRAM bank");

  // Once the last MVMUL has drained, the packer can overwrite a streamed
  // tile. A cached panel must remain intact until the next outer iteration.
  static consteval auto allocate(std::size_t tiles_a, std::size_t tiles_b) {
    return arena::detail::try_plan<budget>(
        std::array{arena::node{a_bytes * std::max(tiles_a, 1uz), tiles_a ? 2u : 1u},
                   arena::node{b_bytes * std::max(tiles_b, 1uz), tiles_b ? 2u : 1u},
                   arena::node{c_bytes, 2}},
        boot, Reuse);
  }

  struct schedule {
    bool b_outer;
    std::size_t panel_bytes, inner_bytes, read_bytes;
    arena::layout<3> storage;
  };

  static consteval auto select() {
    const auto streamed = rows * cols * depth * (a_bytes + b_bytes);
    schedule best{false, 0, 0, streamed, allocate(0, 0)};
    auto consider = [&](bool b_outer, std::size_t tiles_a, std::size_t tiles_b, std::size_t reads) {
      const auto storage = allocate(tiles_a, tiles_b);
      if (!storage.fits || reads > best.read_bytes ||
          (reads == best.read_bytes && storage.required_bytes >= best.storage.required_bytes))
        return;
      const auto a = tiles_a * a_bytes;
      const auto b = tiles_b * b_bytes;
      best = {b_outer, b_outer ? b : a, b_outer ? a : b, reads, storage};
    };
    consider(false, depth, 0, streamed - (cols - 1) * rows * depth * a_bytes);
    consider(true, 0, depth, streamed - (rows - 1) * cols * depth * b_bytes);
    // An entire inner operand plus one outer panel reaches the lower
    // bound of one DRAM read per input tile. Try both traversal orders.
    const auto once = depth * (rows * a_bytes + cols * b_bytes);
    consider(false, depth, depth * cols, once);
    consider(true, depth * rows, depth, once);
    return best;
  }

  static constexpr auto plan = select();
  static constexpr auto memory = plan.storage;
  static_assert(memory.fits, "SONIC_MEMORY_BUDGET_EXCEEDED");

  // K is the innermost tile dimension for both inputs. Each tensor gets
  // a separate bank. C follows the traversal order for sequential stores.
  static constexpr symbol symbols[] = {
      {"M_TILES", rows}, {"K_TILES", depth}, {"N_TILES", cols},
      {"L1_BYTES", memory.required_bytes}, {"DONE", boot - 4},
      {"A_L1", boot + memory.offsets[0]}, {"B_L1", boot + memory.offsets[1]},
      {"C_L1", boot + memory.offsets[2]}, {"PANEL_BYTES", plan.panel_bytes},
      {"INNER_BYTES", plan.inner_bytes}, {"DRAM_READ_BYTES", plan.read_bytes},
      {"DRAM_WRITE_BYTES", rows * cols * c_bytes},
      {"B_OUTER", plan.b_outer}, {"OUTER_TILES", plan.b_outer ? cols : rows},
      {"INNER_TILES", plan.b_outer ? rows : cols}, {"OUTER_STEP", plan.b_outer ? b_bytes : a_bytes},
      {"INNER_STEP", plan.b_outer ? a_bytes : b_bytes}, {"C_STEP", c_bytes},
      {"DRAM_BASE", dram_base}, {"A_BANK", 0}, {"B_BANK", 1}, {"C_BANK", 2},
      {"A_NOC", noc0(0)}, {"B_NOC", noc0(1)}, {"C_NOC", noc0(2)},
      {nullptr, 0}};
};

}  // namespace sonic::blackhole
