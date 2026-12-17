#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>

namespace sonic::arena {

template <std::size_t N>
struct layout {
  std::array<std::size_t, N> offsets{};
  std::size_t bytes{};
  std::size_t scratch_offset{};
  std::size_t required_bytes{};
  std::size_t attempts{};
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
consteval void select_capacity(layout<N>& result) {
  constexpr std::size_t cap = Limit & ~std::size_t{63};
  if constexpr (sizeof...(Sizes) != 0) {
    for (auto size : std::array<std::size_t, sizeof...(Sizes)>{Sizes...}) {
      ++result.attempts;
      if (size >= result.required_bytes && size <= cap) {
        result.bytes = align(size);
        return;
      }
    }
    SONIC_MEMORY_BUDGET_EXCEEDED();
  } else {
    if (result.required_bytes > cap) SONIC_MEMORY_BUDGET_EXCEEDED();
    result.bytes = result.required_bytes;
    result.attempts = 1;
  }
}

}  // namespace detail

struct node {
  std::size_t bytes{};
  std::size_t last_use{};
  int reuse_from = -1;
};

template <std::size_t MemoryLimitBytes, std::size_t... Sizes, std::size_t N>
consteval layout<N> plan(const std::array<node, N>& nodes, std::size_t extra_bytes) {
  // Slot zero denotes external storage. Each release list starts on the first
  // step after the inclusive last use, so an output never overwrites an input.
  std::size_t capacity[N + 1]{}, release_head[N + 1]{}, release_next[N + 1]{};
  std::size_t free_slots[N + 1]{}, slot_for[N + 1]{};
  std::size_t slot_count = 0, free_count = 0;
  for (std::size_t i = 0; i < N; ++i) {
    for (auto slot = release_head[i]; slot; slot = release_next[slot]) {
      free_slots[free_count++] = slot;
    }
    if (nodes[i].reuse_from >= 0) {
      slot_for[i] = slot_for[nodes[i].reuse_from];
      continue;
    }
    if (nodes[i].bytes == 0) continue;

    const auto needed = detail::align(nodes[i].bytes);
    std::size_t slot;
    if (free_count == 0) {
      slot = ++slot_count;
    } else {
      // Prefer the smallest fit. Otherwise grow the largest available slot.
      std::size_t best = 0;
      for (std::size_t j = 1; j < free_count; ++j) {
        const auto current = capacity[free_slots[best]];
        if (current == needed) break;
        const auto candidate = capacity[free_slots[j]];
        if (current < needed ? candidate > current : (candidate >= needed && candidate < current)) {
          best = j;
        }
      }
      slot = free_slots[best];
      free_slots[best] = free_slots[--free_count];
    }
    if (capacity[slot] < needed) capacity[slot] = needed;
    slot_for[i] = slot;
    if (nodes[i].last_use < N) {
      const auto release = nodes[i].last_use + 1;
      release_next[slot] = release_head[release];
      release_head[release] = slot;
    }
  }

  // Compute physical offsets only once all slot capacities are final.
  layout<N> result;
  std::size_t slot_offset[N + 1]{};
  for (std::size_t slot = 1; slot <= slot_count; ++slot) {
    slot_offset[slot] = result.scratch_offset;
    result.scratch_offset = detail::add(result.scratch_offset, capacity[slot]);
  }
  for (std::size_t i = 0; i < N; ++i) result.offsets[i] = slot_offset[slot_for[i]];
  result.required_bytes = detail::add(result.scratch_offset, detail::align(extra_bytes));
  detail::select_capacity<MemoryLimitBytes, Sizes...>(result);
  return result;
}

}  // namespace sonic::arena
