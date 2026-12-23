"""Check the quantization boundary for each BFP8_B convolution epilogue."""

import os
import shutil

import numpy as np
import pytest


def _pack_rows(rows):
    # A compact bias has one row per panel. An activation chunk has
    # eight rows. Both use a 16-byte exponent header and ties away from zero.
    rows = rows.reshape(-1, 16)
    peak = np.abs(rows).max(axis=1)
    exponent = np.frexp(peak)[1]
    header = np.zeros((len(rows) + 15) // 16 * 16, dtype=np.uint8)
    header[: len(rows)] = np.where(peak == 0, 0, exponent + 126)
    step = np.exp2(exponent - 7)[:, None]
    codes = np.minimum(np.floor(np.abs(rows) / step + 0.5), 127).astype(np.uint8)
    codes[(rows < 0) & (codes != 0)] |= 128
    return header.tobytes() + codes.tobytes()


def _panels(x):
    return b"".join(_pack_rows(chunk) for chunk in x.reshape(len(x), -1, 16).transpose(1, 0, 2).reshape(-1, 8, 16))


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
@pytest.mark.parametrize(
    "columns,strips,relu,partial",
    [
        (columns, strips, relu, partial)
        for columns, strips, relu in [(48, 3, False), (64, 1, True), (80, 5, True), (128, 8, True)]
        for partial in ("dst", "bfp8", "bf16")
    ]
    + [(256, 5, True, "bfp8"), (256, 8, False, "bfp8")]
    + [(64, 1, True, "split"), (128, 7, False, "split"), (256, 8, True, "split")]
    + [(64, 1, True, "bf16_stream"), (80, 5, True, "bfp8_stream"), (128, 7, False, "bf16_stream")]
    + [(128, 7, True, "split_stream"), (256, 8, False, "split_stream")]
    + [(64, 1, True, "bfp8_halo"), (128, 7, True, "split_halo"), (128, 8, True, "bf16_halo")],
)
def test_bfp_bias_and_pack(tmp_path, columns, strips, relu, partial):
    from mosaic.backends.sonic import blackhole_compiler, ttsim
    from mosaic.backends.sonic.blackhole_bfp import pack_stream_filter

    # The widest projection pairs two packed blocks and their bias
    # headers in a single K slice. All other cases use two K slices.
    stream = partial.endswith("_stream")
    partial = partial.removesuffix("_stream")
    handoff = partial.endswith("_halo")
    partial = partial.removesuffix("_halo")
    width = min(columns, 128)
    tiles = 2 if columns == 256 else 1
    rng = np.random.default_rng(635)
    x = rng.integers(-1, 2, (8 * strips, 32)).astype(np.float32)
    weights = rng.integers(-1, 2, (columns, 1, 1, 32)).astype(np.float32)
    bias = rng.integers(-8, 9, columns).astype(np.float32)
    bias *= np.exp2(np.arange(columns) // 16 % 4 - 1).astype(np.float32)
    bias[0] = -32
    # In panel one, ELWADD rounds 1 + 6/1024 into BF16 before PACK.
    # This produces code 65 where an FP32 intermediate would give 64.
    x[:, 0] = 1
    weights[16:32] = 0
    weights[16:32, 0, 0, 0] = 1
    bias[16:32] = 6 / 1024
    # Panel two checks the two-stage BFP8_B pack. At a row peak
    # of 2, 129/128 rounds to 130/128 and then 132/128.
    weights[32:48] = 0
    weights[32:48, 0, 0, 0] = 1
    weights[32, 0, 0, 0] = 130 / 128
    bias[32], bias[33:48] = 126 / 128, 1 / 128
    if partial != "dst":
        # A negative outlier sets the shared exponent before its bias
        # cancels it. Only the signed BFP8_B intermediate rounds 1.25
        # to 1.5. Early ReLU or moving the bias inside the pack fails.
        x[:, 1] = 1
        weights[:16] = 0
        weights[0, 0, 0, 0] = -32
        weights[1:16, 0, 0, 1] = 1.25
        bias[:16] = 0
        bias[0] = 32
    sums = x @ weights[:, 0, 0].T
    y = sums + bias
    if partial in ("bfp8", "split"):
        y[:, 1:16] = 1.5
    y[:, 33:48] = 132 / 128
    y[:, 16:32] = 1 + 1 / 128
    if relu:
        y = np.maximum(y, 0)
    guard = bytes([0xA5]) * 64
    packed = _panels(y)
    if handoff:
        # The shared panel header omits the eight padding bytes that
        # otherwise occur every eight pixels. Keep a guard in that space.
        panels = y.reshape(len(y), -1, 16).transpose(1, 0, 2)
        grouped = b"".join(_pack_rows(panel) for panel in panels)
        packed = grouped.ljust(len(packed), bytes([0xA5]))
    expected = guard + packed + guard
    if partial in ("bfp8", "split"):
        # A single exponent prefix spans both halves of Dst. The signed
        # temporary ends on a 16-byte boundary even for odd chunk counts.
        panels = sums.reshape(len(sums), -1, 16).transpose(1, 0, 2)
        expected += _pack_rows(panels) + guard
    elif partial == "bf16":
        panels = sums.reshape(len(sums), -1, 16).transpose(1, 0, 2)
        expected += (panels.view("<u4") >> 16).astype("<u2").tobytes() + guard

    if handoff:
        rows = y.reshape(len(y), -1, 16).transpose(1, 0, 2).reshape(-1, 16)
        step = np.exp2(np.frexp(rows.max(axis=1))[1] - 7)[:, None]
        rounded = (np.minimum(np.floor(rows / step + 0.5), 127) * step).astype("<f4")
        expected += (rounded.view("<u4") >> 16).astype("<u2").tobytes() + guard

    packed_bias = b"".join(_pack_rows(block) for block in bias.reshape(-1, width))
    source = tmp_path / "bias.cpp"
    source.write_text("""
#include "blackhole_bfp_bias.hpp"
#include "blackhole_bfp_dot.hpp"
#include "blackhole_bfp_reduce.hpp"
#include "blackhole_bfp_partial.hpp"
#include "blackhole_bfp_staged.hpp"
#include "blackhole_harts.hpp"
#include "blackhole_noc.hpp"
#if COLUMNS == 256 || STREAM_BIAS
asm(".equ SONIC_BFP8_FOLDED, 1");
#endif
asm(".equ SONIC_SPLIT, 1");
asm(".equ SONIC_BFP8_WEIGHTS, 1");
asm(".equ SONIC_BFP8_ACTIVATIONS, 1");
using namespace sonic::blackhole;
auto* const finished = reinterpret_cast<volatile unsigned*>(0xf000);

constexpr unsigned output_bytes = STRIPS * (COLUMNS / 16) * 144;
extern "C" [[noreturn]] void bh_worker(unsigned role) {
  auto* partial = reinterpret_cast<float*>(0x40080 + output_bytes);
  if constexpr (STREAM_BIAS) {
    // The checked result is the second block. A separate first output
    // prevents stale data from hiding a missed or short final pack.
    for (unsigned b = 0; b < 2; ++b) {
      if (role == 0) {
        bh_bfp_dot_stream(reinterpret_cast<void*>(0x10000), reinterpret_cast<void*>(0x20000),
                          2, COLUMNS, STRIPS, TILES, b);
        bh_bias_math(partial, reinterpret_cast<float*>(0x30000), COLUMNS, STRIPS,
                     BF16_PARTIAL, finished + 4, b + 1, !b);
      } else if (role == 1) {
        if constexpr (BF16_PARTIAL) bh_partial_stream_k16(2, COLUMNS, STRIPS, 1, 1, partial, b);
        else bh_bfp_reduce_stream(2, COLUMNS, STRIPS, TILES, b);
        if constexpr (SPLIT_BIAS) {
          while (finished[4] <= b) harts::pause();
          harts::fence();
        } else {
          if constexpr (BFP8_PARTIAL) bh_staged_capture(partial, COLUMNS, STRIPS);
          harts::fence();
          finished[4] = b + 1;
        }
        bh_bias_pack(reinterpret_cast<float*>(b ? 0x40040 : 0x60000), COLUMNS, STRIPS, RELU, !b);
        harts::fence();
        finished[5] = b + 1;
      } else if (role == 2 && SPLIT_BIAS) {
        while (finished[5] < b) harts::pause();
        harts::fence();
        bh_staged_capture(partial, COLUMNS, STRIPS);
        harts::fence();
        finished[4] = b + 1;
      }
    }
  } else if (role == 0) {
    auto* lhs = reinterpret_cast<const void*>(0x10000);
    auto* rhs = reinterpret_cast<const void*>(0x20000);
    auto* bias = reinterpret_cast<const float*>(0x30000);
    auto* output = reinterpret_cast<float*>(0x40040);
    bh_bfp_dot_unpack(lhs, rhs, 2, COLUMNS, STRIPS, TILES);
    while (!finished[1]) harts::pause();
    harts::fence();
    if constexpr (SPLIT_BIAS) {
      while (!finished[2]) harts::pause();
      harts::fence();
      bh_staged_finish(output, bias, COLUMNS, RELU, STRIPS, partial);
    } else if constexpr (BFP8_PARTIAL) bh_staged_bias(output, bias, COLUMNS, RELU, STRIPS, partial);
    else if constexpr (BF16_PARTIAL) bh_partial_bias(output, bias, COLUMNS, RELU, STRIPS, partial);
    else bh_bias_bfp8(output, bias, COLUMNS, RELU, STRIPS);
    if constexpr (HANDOFF) {
      auto* expanded = reinterpret_cast<float*>(0x40000 + RESULT_BYTES - 64 - STRIPS * COLUMNS * 8 * 2);
      bh_stage_expand(output, expanded, COLUMNS / 16, STRIPS);
    }
  } else if (role == 1) {
    if constexpr (BF16_PARTIAL) bh_partial_math(2, COLUMNS, STRIPS, 1, 1, partial);
    else if constexpr (COLUMNS == 256) bh_bfp_reduce_math_k16(2, COLUMNS, STRIPS, TILES);
    else bh_bfp_reduce_math(2, COLUMNS, STRIPS, TILES);
  } else if (role == 2 && SPLIT_BIAS) {
    bh_staged_capture(partial, COLUMNS, STRIPS);
  }
  harts::fence();
  finished[role] = 1;
  for (;;) harts::pause();
}

struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
constexpr unsigned dram = 17 | (12 << 6);
template<bool Write> void transfer_results() {
  for (unsigned offset = 0; offset < RESULT_BYTES; offset += noc::max_transfer) {
    unsigned n = RESULT_BYTES - offset;
    noc::transfer<Write>(dram, 0x40000 + offset, 0x40000 + offset, n < noc::max_transfer ? n : noc::max_transfer);
  }
}
extern "C" void block() {
  noc::transfer<false>(dram, 0x10000, 0x10000, 2 * STRIPS * 144);
  noc::transfer<false>(dram, 0x20000, 0x20000, (COLUMNS / 16) * 32 * 17);
  noc::transfer<false>(dram, 0x30000, 0x30000, BIAS_BYTES);
  transfer_results<false>();
  for (unsigned i = 0; i < 6; ++i) finished[i] = 0;
  bh_split_init();
  harts::start();
  for (unsigned i = 0; i < 4; ++i)
    while (!finished[i]) harts::pause();
  harts::stop();
  transfer_results<true>();
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(
        tmp_path / "bias.S",
        source,
        kernels=(
            "blackhole_split.inc",
            "blackhole_bfp_dot.inc",
            "blackhole_bfp_reduce.inc",
            "blackhole_bfp_bias.inc",
            "blackhole_bfp_partial.inc",
            "blackhole_bfp_staged.inc",
        ),
        defines=(
            f"COLUMNS={columns}",
            f"TILES={tiles}",
            f"BIAS_BYTES={len(packed_bias)}",
            f"STRIPS={strips}",
            f"RELU={3 if handoff else int(relu)}",
            f"HANDOFF={int(handoff)}",
            f"STREAM_BIAS={int(stream)}",
            f"SPLIT_BIAS={int(partial == 'split')}",
            f"BFP8_PARTIAL={int(partial == 'bfp8')}",
            f"BF16_PARTIAL={int(partial == 'bf16')}",
            f"RESULT_BYTES={len(expected)}",
        ),
        fidelity_phases=2,
    )
    result = ttsim.run(
        firmware,
        {
            0x10000: _panels(x),
            0x20000: pack_stream_filter(weights, width, tiles * 16).tobytes(),
            0x30000: packed_bias,
            0x40000: bytes([0xA5]) * len(expected),
        },
        output_address=0x40000,
        output_size=len(expected),
        done_address=plan["done"],
        max_cycles=100_000,
    )
    assert result == expected
