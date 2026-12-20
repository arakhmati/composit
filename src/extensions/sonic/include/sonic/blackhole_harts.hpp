#pragma once

namespace sonic::blackhole::harts {

// One flat L1 image. Distinct reset PCs supply the role without relying on
// mhartid. Each TRISC has 4 KiB of private data RAM, NCRISC has 8 KiB.
// The generated program defines extern "C" [[noreturn]] void bh_worker(unsigned).
extern "C" void bh_trisc0();
extern "C" void bh_trisc1();
extern "C" void bh_trisc2();
extern "C" void bh_ncrisc();

asm(R"(
.pushsection .text,"ax"
.p2align 2
bh_trisc0:
    li a0, 0
    j 1f
bh_trisc1:
    li a0, 1
    j 1f
bh_trisc2:
    li a0, 2
1:  li sp, 0xffb01000
    tail bh_worker
bh_ncrisc:
    li a0, 3
    li sp, 0xffb02000
    tail bh_worker
.popsection
)");

inline void fence() { asm volatile("fence iorw, iorw" ::: "memory"); }
inline void pause() { asm volatile(".word 0x0100000f" ::: "memory"); }

inline volatile unsigned* debug() { return reinterpret_cast<volatile unsigned*>(0xffb12000); }

// BRISC initializes all shared state while the other four harts are in reset.
inline void start() {
  auto* regs = debug();
  regs[0x228 / 4] = reinterpret_cast<__UINTPTR_TYPE__>(bh_trisc0);
  regs[0x22c / 4] = reinterpret_cast<__UINTPTR_TYPE__>(bh_trisc1);
  regs[0x230 / 4] = reinterpret_cast<__UINTPTR_TYPE__>(bh_trisc2);
  regs[0x234 / 4] = 7;  // Override all three TRISC reset PCs.
  regs[0x238 / 4] = reinterpret_cast<__UINTPTR_TYPE__>(bh_ncrisc);
  regs[0x23c / 4] = 1;
  fence();
  regs[0x1b0 / 4] = 0;  // SOFT_RESET_0
}

// Call only after all four harts have drained their work and acknowledged it.
inline void stop() {
  auto* regs = debug();
  fence();
  regs[0x1b0 / 4] = 0x47000;  // Keep BRISC running.
  fence();
  regs[0x234 / 4] = 0;
  regs[0x23c / 4] = 0;
}

}  // namespace sonic::blackhole::harts
