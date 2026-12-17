#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>
#include <utility>

namespace sonic::arena {

template <std::size_t N>
struct layout {
  std::array<std::size_t, N> offsets{};
  std::size_t bytes{};
  std::size_t scratch_offset{};
  std::size_t required_bytes{};
  std::size_t attempts{};
  bool fits{};
};

namespace detail {

// Calls to non-constexpr functions give compile-time diagnostics even with -fno-exceptions.
void SONIC_MEMORY_BUDGET_EXCEEDED();
void SONIC_ARENA_SIZE_OVERFLOW();
void SONIC_INVALID_ARENA_GRAPH();

constexpr std::size_t add(std::size_t a, std::size_t b) {
  if (b > (std::numeric_limits<std::size_t>::max)() - a) SONIC_ARENA_SIZE_OVERFLOW();
  return a + b;
}

constexpr std::size_t align(std::size_t bytes) {
  constexpr std::size_t mask = 63;
  return add(bytes, mask) & ~mask;
}

template <std::size_t Limit, std::size_t... Sizes, std::size_t N>
consteval bool select_capacity(layout<N>& result) {
  constexpr std::size_t cap = Limit & ~std::size_t{63};
  if constexpr (sizeof...(Sizes) != 0) {
    for (auto size : std::array<std::size_t, sizeof...(Sizes)>{Sizes...}) {
      ++result.attempts;
      if (size >= result.required_bytes && size <= cap) {
        result.bytes = align(size);
        return true;
      }
    }
    return false;
  } else {
    result.bytes = result.required_bytes;
    result.attempts = 1;
    return result.required_bytes <= cap;
  }
}

}  // namespace detail

struct node {
  std::size_t bytes{};
  std::size_t last_use{};
  int reuse_from = -1;
};

namespace detail {

// Place each live range in the first aligned gap large enough for it. Ranges
// that never coexist can overlap partially, including across old boundaries.
struct range {
  std::size_t start, finish, bytes;
  std::size_t offset{}, next{};
};

template <std::size_t N>
consteval auto pack(std::array<range, N>& storage, std::size_t count, bool largest_first) {
  auto* ranges = storage.data();
  std::sort(ranges, ranges + count, [=](const range& a, const range& b) {
    const auto left = largest_first ? a.bytes : a.finish;
    const auto right = largest_first ? b.bytes : b.finish;
    return left != right ? left > right : a.start < b.start;
  });

  layout<N> result;
  // The placed ranges form a list sorted by address. A range remains live
  // through its final read, including when that read produces a new tensor.
  std::size_t head = count, lower_bound = 0;
  for (std::size_t i = 0; i < count; ++i) {
    auto& r = ranges[i];
    r.offset = 0;
    // Remember the insertion point while scanning for a gap.
    auto* insertion = &head;
    auto live = r.bytes;
    for (auto* link = &head; *link != count;) {
      auto& other = ranges[*link];
      // In reverse order a range that starts after this one finishes
      // cannot overlap any future placement. Retire it permanently.
      if (!largest_first && r.finish < other.start) {
        *link = other.next;
        continue;
      }
      if (other.offset >= r.offset && other.offset - r.offset >= r.bytes) break;
      if (other.finish >= r.start && r.finish >= other.start) {
        // In reverse order every intersecting range is live at r.finish.
        // Counting just the ones we visit proves a lower bound on memory.
        if (!largest_first) live += other.bytes;
        r.offset = std::max(r.offset, other.offset + other.bytes);
      }
      link = &other.next;
      if (other.offset < r.offset) insertion = link;
    }
    r.next = *insertion;
    *insertion = i;
    lower_bound = std::max(lower_bound, live);
    result.offsets[r.start] = r.offset;
    result.scratch_offset = std::max(result.scratch_offset, add(r.offset, r.bytes));
  }
  return std::pair{result, lower_bound};
}

// A graph needs the computed size even on failure for its static_assert.
template <std::size_t MemoryLimitBytes, std::size_t... Sizes, std::size_t N>
consteval layout<N> try_plan(const std::array<node, N>& nodes, std::size_t extra_bytes, bool reuse) {
  std::array<detail::range, N> ranges{};
  std::size_t count = 0;
  layout<N> result;
  for (std::size_t i = 0; i < N; ++i) {
    if (!nodes[i].bytes || nodes[i].reuse_from >= 0) continue;
    const auto bytes = detail::align(nodes[i].bytes);
    if (!reuse) {
      // The no-reuse mode pins all intermediate buffers for the full forward.
      result.offsets[i] = result.scratch_offset;
      result.scratch_offset = detail::add(result.scratch_offset, bytes);
    } else {
      ranges[count++] = {i, nodes[i].last_use, bytes};
    }
  }
  if (count) {
    auto [reverse, lower_bound] = detail::pack(ranges, count, false);
    result = reverse;
    // Skip the quadratic search when the reverse placement is provably
    // optimal or the graph could exhaust the compiler's constexpr budget.
    if (count <= 256 && result.scratch_offset > lower_bound) {
      const auto largest = detail::pack(ranges, count, true).first;
      if (largest.scratch_offset < result.scratch_offset) result = largest;
    }
    for (std::size_t i = 0; i < N; ++i)
      if (nodes[i].reuse_from >= 0) result.offsets[i] = result.offsets[nodes[i].reuse_from];
  }
  result.required_bytes = detail::add(result.scratch_offset, detail::align(extra_bytes));
  result.fits = select_capacity<MemoryLimitBytes, Sizes...>(result);
  return result;
}

}  // namespace detail

template <std::size_t MemoryLimitBytes, std::size_t... Sizes, std::size_t N>
consteval layout<N> plan(const std::array<node, N>& nodes, std::size_t extra_bytes, bool reuse = true) {
  const auto result = detail::try_plan<MemoryLimitBytes, Sizes...>(nodes, extra_bytes, reuse);
  if (!result.fits) detail::SONIC_MEMORY_BUDGET_EXCEEDED();
  return result;
}

}  // namespace sonic::arena
