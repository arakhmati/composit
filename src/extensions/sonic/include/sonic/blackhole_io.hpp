#pragma once

#include "blackhole_grid.hpp"

namespace sonic::blackhole {

#ifdef SONIC_PROFILE
// bh_profile_header reserves and clears this record in L1 at each launch.
// The last 16 bytes of the SNC2 header precede the original counter
// block at 0x40. Kernels overriding the program fidelity record both
// logical products and actual matrix instructions in this subset.
struct ExplicitFidelity {
  unsigned long long mma, mvmul;
};
static_assert(0x30 + sizeof(ExplicitFidelity) == 0x40);

struct Profile {
  static constexpr unsigned banks = 8, max_links = 2;
  unsigned long long mma, dram_reads, dram_writes;
  unsigned long long dram_read_bytes_per_bank[banks], dram_write_bytes_per_bank[banks];
  struct Link {
    unsigned rx, tx, payload, bytes;
  } links[max_links];
};
static_assert(__builtin_offsetof(Profile, links) == 152 && sizeof(Profile) == 184 && 0x40 + sizeof(Profile) <= 0x100);
#endif

// The graph uses a linear byte address space. DRAM alternates 64 KiB
// stripes across eight banks. The high range distributes 4 KiB SRAM
// stripes across the active tiles at one common L1 arena offset.
struct alignas(64) DeviceIO {
  static constexpr unsigned stripe = 65536, staging_bytes = 4096, sets = 32;
  static constexpr unsigned sram_base = 0xf0000000u, sram_stripe = 4096;
  static_assert(staging_bytes >= sram_stripe);
  unsigned core_index, core_count;
  float* arena;
  alignas(64) float staging[staging_bytes / 4 + 16];
  alignas(64) float lines[2 * sets][16];
  unsigned tags[2 * sets], victim[sets];

  // Zero selects the program-wide phase count encoded in the header.
  template <unsigned Phases = 0>
  static void mma(unsigned count) {
    static_assert(Phases <= 4);
#ifdef SONIC_PROFILE
    auto& p = *reinterpret_cast<volatile Profile*>(0x40);
    p.mma = p.mma + count;
    if constexpr (Phases) {
      auto& subset = *reinterpret_cast<volatile ExplicitFidelity*>(0x30);
      subset.mma = subset.mma + count;
      subset.mvmul = subset.mvmul + 1ull * Phases * count;
    }
#endif
  }

  static void move(float* out, const float* data, unsigned bytes) {
#pragma GCC unroll 8
    for (unsigned i = 0; i < bytes / sizeof(float); ++i) out[i] = data[i];
  }

  // DRAM reads require matching low six bits. All writes and remote
  // L1 reads require matching low four bits. For mismatches stage only
  // the requested bytes, preserving adjacent workers' output ranges.
  template <bool Write, class T>
  void transfer(unsigned target, unsigned remote, T* data, unsigned bytes, unsigned mask) {
    const bool direct = ((reinterpret_cast<__UINTPTR_TYPE__>(data) ^ remote) & mask) == 0;
    float* buffer = staging + ((remote & mask) / sizeof(float));
    if constexpr (Write) {
      if (!direct) move(buffer, data, bytes);
    }
    noc::transfer<Write>(target, reinterpret_cast<__UINTPTR_TYPE__>(direct ? data : buffer), remote, bytes);
    if constexpr (!Write) {
      if (!direct) move(data, buffer, bytes);
    }
  }

  // A 16-bit page number makes the rounding error smaller than
  // 1/256, less than one step for any worker count up to 130.
  struct PageDivisors {
    unsigned values[grid::max_workers + 1]{};
    consteval PageDivisors() {
      for (unsigned n = 1; n <= grid::max_workers; ++n) values[n] = ((1u << 24) + n - 1) / n;
    }
  };

  unsigned page_group(unsigned page) const {
    static constexpr PageDivisors divisors;
    return (1ull * page * divisors.values[core_count]) >> 24;
  }

  template <bool Write, class T>
  void sram(unsigned address, T* data, unsigned bytes) {
    unsigned offset = address - sram_base;
    while (bytes) {
      const unsigned page = offset / sram_stripe, inside = offset % sram_stripe;
      const unsigned group = page_group(page);
      const unsigned owner = page - group * core_count;
      const unsigned remaining = sram_stripe - inside;
      const unsigned n = bytes < remaining ? bytes : remaining;
      float* local = arena + (group * sram_stripe + inside) / sizeof(float);
      if (owner == core_index) {
        if constexpr (Write) move(local, data, n);
        else move(data, local, n);
      } else {
        transfer<Write>(grid::tile(owner), reinterpret_cast<__UINTPTR_TYPE__>(local), data, n, 15);
      }
      data += n / sizeof(float);
      offset += n;
      bytes -= n;
    }
  }

  template <bool Write, class T>
  void copy(unsigned address, T* data, unsigned bytes, unsigned dram_port = 0) {
    if (address >= sram_base) return sram<Write>(address, data, bytes);
    constexpr unsigned mask = Write ? 15 : 63;
    const bool direct = ((reinterpret_cast<__UINTPTR_TYPE__>(data) ^ address) & mask) == 0;
    const unsigned limit = direct ? noc::max_transfer : staging_bytes;
    dram<Write>(address, data, bytes, dram_port, limit, [&](unsigned target, unsigned offset, T* dest, unsigned n) {
      transfer<Write>(target, offset, dest, n, mask);
    });
  }

  // Blocking copies and asynchronous preloads use the same logical
  // stripes, port selection and instrumentation at each bank boundary.
  template <bool Write, class T, class Issue>
  static void dram(unsigned address, T* data, unsigned bytes, unsigned dram_port, unsigned limit, const Issue& issue) {
    while (bytes) {
      const unsigned left = stripe - (address & (stripe - 1));
      unsigned n = bytes < limit ? bytes : limit;
      if (n > left) n = left;
      const unsigned bank = (address >> 16) & 7;
      // Each bank has three translated NoC0 coordinates sharing the
      // same backing memory. Keep the bank and the byte offset fixed.
      const unsigned target = (17 + bank / 4) | ((12 + 3 * (bank % 4) + dram_port) << 6);
      const unsigned offset = stripe + ((address >> 19) << 16) + (address & (stripe - 1));
      issue(target, offset, data, n);
#ifdef SONIC_PROFILE
      auto& p = *reinterpret_cast<volatile Profile*>(0x40);
      auto& requests = Write ? p.dram_writes : p.dram_reads;
      auto& count = Write ? p.dram_write_bytes_per_bank[bank] : p.dram_read_bytes_per_bank[bank];
      requests = requests + 1;
      count = count + n;
#endif
      data += n / sizeof(float);
      address += n;
      bytes -= n;
    }
  }

  void read(unsigned address, float* data, unsigned bytes) { copy<false>(address, data, bytes); }
  void write(unsigned address, const float* data, unsigned bytes) { copy<true>(address, data, bytes); }

  // Cache only read-only operands of this command. Invalidate before the
  // next command, which may read a reused intermediate storage location.
  void invalidate() {
#pragma GCC unroll 16
    for (auto& tag : tags) tag = ~0u;
#pragma GCC unroll 16
    for (auto& way : victim) way = 0;
  }

  float get(unsigned address) {
    const unsigned line = address & ~63u;
    // Mix in high bits so column walks with power-of-two strides spread out.
    const unsigned set = ((address >> 6) ^ (address >> 12) ^ (address >> 18)) & (sets - 1);
    unsigned index = set * 2;
    if (tags[index] != line) {
      if (tags[index + 1] == line) ++index;
      else {
        index += victim[set];
        read(line, lines[index], 64);
        tags[index] = line;
      }
    }
    victim[set] = 1 - (index & 1);
    return lines[index][(address >> 2) & 15];
  }
};
static_assert(sizeof(DeviceIO) < 16384);

}  // namespace sonic::blackhole
