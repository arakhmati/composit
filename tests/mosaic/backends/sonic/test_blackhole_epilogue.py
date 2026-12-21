"""Verify Blackhole's width-sensitive panel counts and normalized FP32 stores."""

import os
import shutil
import subprocess

import numpy as np
import pytest

from extensions.sonic import INCLUDE_DIR


def test_panel_counts_follow_device_traversal(tmp_path):
    source = """
#include <sonic/blackhole_blocking.hpp>
#include <sonic/blackhole_product.hpp>
#include <cassert>
using namespace sonic::blackhole;

int main() {
  for (unsigned b = 0; b < blocking::count; ++b)
    for (unsigned m : {1u, 31u, 64u, 73u, 392u, 784u})
      for (unsigned n = 16; n <= 512; n += 16)
        for (unsigned workers : {1u, 3u, 15u, 120u, 130u}) {
          const auto plan = blocking::reads(m, 160, n, workers, true, b);
          const auto block = blocking::block(b, true);
          unsigned wide = 0, strips = 0, tiles = 0;
          for (unsigned i = 0; i < workers; ++i)
            BlockedProduct<8, 128, 128, true, true>::visit_blocks(
                m, n, block.rows, block.columns, i, workers, [&](auto, auto, unsigned rows, unsigned cols) {
                  const unsigned height = (rows + 7) / 8;
                  if (cols > 64) {
                    ++wide;
                    strips += height;
                  }
                  if (cols == 32 || cols == 64 || cols == 128) tiles += cols / 16 * height;
                });
          assert(plan.panels.wide_blocks == wide);
          assert(plan.panels.wide_strips == strips);
          assert(plan.panels.register_tiles == tiles);
        }
}
"""
    binary = tmp_path / ("panels.exe" if os.name == "nt" else "panels")
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-", "-o", binary],
        input=source,
        text=True,
        check=True,
    )
    subprocess.run([binary], check=True)


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_normalization_changes_panel_width_in_place(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim

    rng = np.random.default_rng(563)
    data = rng.standard_normal(16384, dtype=np.float32)
    params = rng.standard_normal((4, 160), dtype=np.float32)
    params[:, 0] = [0.0, 1.0, 1.0, -0.0]
    expected = data.copy()
    calls = []
    first = 0
    # Short final groups, a full stem row and a switch back to the
    # generic broadcast path. Leave the final part of the buffer untouched.
    for width, strips, relu in ((32, 5, True), (64, 14, True), (128, 1, False), (80, 7, False)):
        end = first + width * strips * 8
        data[first] = -0.0
        mean, inverse, gain, bias = params[:, :width]
        result = (data[first:end].reshape(-1, width) - mean) * inverse * gain + bias
        if relu:
            result = np.where(result < 0, np.float32(0), result)
        expected[first:end] = result.ravel()
        calls.append(f"  bh_conv_epilogue(sums + {first}, params, {width}, {int(relu)}, {strips}, 160);")
        first = end

    source = tmp_path / "epilogue.cpp"
    source.write_text("""
#include "blackhole_epilogue.hpp"
#include "blackhole_noc.hpp"
asm(".equ SONIC_VECTOR, 1");
asm(".equ SONIC_EPILOGUE, 1");
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  constexpr unsigned dram = 17 | (12 << 6);
  auto* sums = reinterpret_cast<float*>(0x20000);
  auto* params = reinterpret_cast<float*>(0x10000);
  noc::transfer<false>(dram, 0x10000, 0x10000, 4 * 160 * sizeof(float));
  for (unsigned i = 0x20000; i < 0x30000; i += 8192) noc::transfer<false>(dram, i, i, 8192);
  CALLS
  for (unsigned i = 0x20000; i < 0x30000; i += 8192) noc::transfer<true>(dram, i, i, 8192);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""".replace("  CALLS", "\n".join(calls)))
    firmware, plan = blackhole_compiler.build(tmp_path / "epilogue.S", source, kernels=("blackhole_vector.inc",))
    raw = ttsim.run(
        firmware,
        {0x10000: params.tobytes(), 0x20000: data.tobytes()},
        output_address=0x20000,
        output_size=data.nbytes,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    np.testing.assert_array_equal(np.frombuffer(raw, dtype="<u4"), expected.view(np.uint32))
