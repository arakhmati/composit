#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <limits>

namespace sonic::arena {

// All kernels use the same worker storage. Measure the specialized panel
// types so that the selected SIMD width and tile sizes determine the budget.
template <typename... Workspaces>
struct alignas(64) scratch {
  unsigned char data[std::max<std::size_t>({1, sizeof(Workspaces)...})];
};

struct edge {
  std::size_t source;
  std::size_t sink;
};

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
  constexpr auto maximum = (std::numeric_limits<std::size_t>::max)();
  constexpr std::size_t cap = (Limit ? Limit : maximum) & ~std::size_t{63};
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

// A zero element size marks external storage or a view. Compute byte counts
// from tensor dimensions in the same constant evaluation as the slot plan.
struct node {
  std::size_t bytes;
  bool retain;
  int alias;

  consteval node(std::size_t element_size, std::initializer_list<std::size_t> shape,
                 bool retain, int alias)
      : bytes(element_size), retain(retain), alias(alias) {
    for (auto dim : shape) {
      if (dim && bytes > (std::numeric_limits<std::size_t>::max)() / dim)
        detail::SONIC_ARENA_SIZE_OVERFLOW();
      bytes *= dim;
    }
  }
};

template <std::size_t MemoryLimitBytes, std::size_t... Sizes, std::size_t N, std::size_t E>
consteval layout<N> plan(const std::array<node, N>& nodes, const std::array<edge, E>& edges,
                         std::size_t extra_bytes) {
  std::size_t last_use[N + 1]{};
  for (std::size_t i = 0; i < N; ++i) {
    last_use[i] = nodes[i].retain ? N : i;
  }
  for (auto [source, sink] : edges) {
    if (source >= sink || sink >= N) detail::SONIC_INVALID_ARENA_GRAPH();
    if (last_use[source] < sink) last_use[source] = sink;
  }
  // Propagate lifetimes through entire chains of reshape views before reusing any slot.
  for (std::size_t i = N; i-- > 0;) {
    if (nodes[i].alias < 0) continue;
    const auto source = static_cast<std::size_t>(nodes[i].alias);
    if (source >= i) detail::SONIC_INVALID_ARENA_GRAPH();
    if (last_use[source] < last_use[i]) last_use[source] = last_use[i];
  }

  // Slot zero denotes external storage. Each release list starts on the first
  // step after the inclusive last use, so an output never overwrites an input.
  std::size_t capacity[N + 1]{}, release_head[N + 1]{}, release_next[N + 1]{};
  std::size_t free_slots[N + 1]{}, slot_for[N + 1]{};
  std::size_t slot_count = 0, free_count = 0;
  for (std::size_t i = 0; i < N; ++i) {
    for (auto slot = release_head[i]; slot; slot = release_next[slot]) {
      free_slots[free_count++] = slot;
    }
    if (nodes[i].alias >= 0) {
      slot_for[i] = slot_for[nodes[i].alias];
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
    if (last_use[i] < N) {
      const auto release = last_use[i] + 1;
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

// The compiler constructs the graph and fixes the complete storage layout.
// The generated forward references only constant offsets and external pointers.
template <std::size_t N, std::size_t E, std::size_t Limit, std::size_t... Sizes>
struct graph {
  layout<N> memory;
  consteval graph(const std::array<node, N>& nodes, const std::array<edge, E>& edges,
                  std::size_t scratch_bytes)
      : memory(plan<Limit, Sizes...>(nodes, edges, scratch_bytes)) {}
};

}  // namespace sonic::arena
