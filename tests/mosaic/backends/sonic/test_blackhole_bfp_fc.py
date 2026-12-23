"""Check HiFi2 classifier phase order, BF16 L1 accumulation and final bias."""

import os
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_bfp_classifier_rounding(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_bf16, pack_bfp8_b

    rng = np.random.default_rng(321)
    lhs = rng.integers(-1, 2, (8, 128)).astype(np.float32)
    rhs = rng.integers(-1, 2, (128, 16)).astype(np.float32)
    lhs[:3] = 0
    lhs[:, [0, 16, 32]] = 0
    # K=64 partials of 256 and 3 produce 260 after BF16 L1 addition.
    # Accumulating each 0.75 separately in Dst would give 256.
    lhs[0, 1], lhs[0, 64::16] = 256, 0.75
    rhs[1], rhs[64::16] = 1, 1
    # Both K faces issue phase zero before phase one. The lower bits
    # then survive cancellation, giving 254 instead of 256.
    lhs[1, 0], lhs[1, 16] = 3, 1
    rhs[0], rhs[16] = 258, -520
    bias = -4 * (1 + np.arange(16, dtype=np.float32))
    # A lane at 256 sets a shared step of 4. PACR rounds 129 to
    # 130 at six mantissa bits, then rounds it again to 132.
    lhs[2, 32] = 1
    rhs[32] = 129 - bias
    rhs[32, 0] = 256 - bias[0]
    expected = lhs @ rhs
    expected[0] = 260
    assert np.all(expected[1] == 254)
    expected += bias
    expected[2, 1:] = 132
    chunks = pack_bfp8_b(lhs).reshape(-1, 272)[:, :144]

    source = tmp_path / "classifier.cpp"
    source.write_text("""
#include "blackhole_bfp_fc.hpp"
#include "blackhole_noc.hpp"
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  constexpr unsigned dram = 17 | (12 << 6);
  noc::transfer<false>(dram, 0x10000, 0x10000, 8 * 144);
  noc::transfer<false>(dram, 0x20000, 0x20000, 128 * 16 * 2);
  noc::transfer<false>(dram, 0x30000, 0x30000, 16 * 2);
  for (unsigned block = 0; block < 2; ++block)
    bh_bfp_fc(reinterpret_cast<float*>(0x10000), reinterpret_cast<float*>(0x20000),
              reinterpret_cast<float*>(0x30000), reinterpret_cast<float*>(0x40000 + block * 144), 8);
  noc::transfer<true>(dram, 0x40000, 0x40000, 2 * 144);
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "classifier.S", source, kernels=("blackhole_bfp_fc.inc",), fidelity_phases=2
    )
    result = ttsim.run(
        firmware,
        {0x10000: chunks.tobytes(), 0x20000: pack_bf16(rhs).tobytes(), 0x30000: pack_bf16(bias).tobytes()},
        output_address=0x40000,
        output_size=2 * 144,
        done_address=plan["done"],
        max_cycles=100_000,
    )
    assert result == pack_bfp8_b(expected)[:144].tobytes() * 2
