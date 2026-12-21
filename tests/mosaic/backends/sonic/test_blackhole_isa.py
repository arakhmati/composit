"""Check Tensix words before the RISC-V two-bit instruction rotation."""

import os
import re
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic.blackhole_compiler import instructions


@pytest.mark.parametrize("phases", [1, 2, 3, 4])
def test_blackhole_generated_tile_instructions(phases):
    assembly = instructions(phases)
    assert f".equ SONIC_FIDELITY_PHASES, {phases}\n" in assembly

    def words(name):
        body = assembly.split(f".macro {name}\n", 1)[1].split(".endm", 1)[0]
        return [int(word, 16) for word in re.findall(r"\.ttinsn (0x[0-9a-f]+)", body)]

    # Tile and panel kernels use different unpack address modes. The
    # matrix unit releases both source banks only on the last phase.
    assert words("bh_unpack_tile") == [0x420000C1, 0x428000C1]
    assert words("bh_unpack_panel") == [0x420080C1, 0x428200C1]
    assert words("bh_unpack_rows") == [0x420080C1] + [0x42888081] * 7 + [0x428200C1, 0x54400005]
    # Each REPLAY captures its own unpack/address sequence and all MVMUL phases.
    row_step = 10 + phases
    broadcast_step = 2 + phases
    assert words("bh_record_rows") == [0x04000003 | (row_step << 4)]
    assert words("bh_replay_rows") == [0x04000000 | (row_step << 4)]
    assert words("bh_record_row") == [0x04000003 | (broadcast_step << 4)]
    assert words("bh_replay_row") == [0x04000000 | (broadcast_step << 4)]
    assert words("bh_mma8") == [0x26004000] * (phases - 1) + [0x26C08000]
    assert words("bh_mma1") == [0x26084000] * (phases - 1) + [0x26C88000]
    assert words("bh_pack8") == [0xA2020010, 0x41008000, 0x41010001]
    assert words("bh_pack1") == [0xA2020010, 0x41010101]
    assert words("bh_pack_rows") == [0xA2020010] + [0x41000101] * 7 + [0x41018101]
    # The nine pack commands start after the K loop, preserving it.
    # Each new column waits for pack and reuses the same eight LHS rows.
    pack = 0x04000090 | (row_step << 14)
    assert words("bh_record_pack") == [pack | 3]
    assert words("bh_replay_pack") == [pack]
    assert words("bh_panel_stride") == [0xB2284820]
    assert words("bh_panel_next") == [0xA2200008, 0x50440000]
    assert words("bh_panel_end") == [0x50980000, 0xB2280820]
    # A split kernel records the unpack and matrix instructions separately
    # at slot zero in each TRISC's own REPLAY buffer.
    assert words("bh_record_unpack") == [0x040000A1] + [0x42888081] * 8 + [0x428080C1, 0x54400004]
    assert words("bh_unpack_filter") == [0x420080C1]
    assert words("bh_replay_unpack") == [0x04000080]
    assert words("bh_replay_unpack_last") == [0x04004090]
    assert words("bh_unpack_next_k") == [0x54400001, 0x52400200]
    # Phase-major REPLAY selects a suffix of each eight-entry sequence.
    # Mode 0 steps SrcB and Dst. The last phase releases both banks.
    step = [0x26000000] * 7
    assert words("bh_record_mma") == [0x04000101] + step + [0x26004000] + step + [0x26C08000]
    assert words("bh_math_setup") == [
        0xB2050004,
        0xB20C0800,
        0xB21C0008,
        0xB20D8000,
        0xB21D2800,
        0xB20E8000,
        0xB21E8800,
        0x3700000F,
    ]
    assert words("bh_record_pack_strip") == [0x04000081] + [0x41000101] * 8 + [pack | 1]
    assert words("bh_replay_pack_strip") == [0x04000080]


device = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and RISC-V C++26",
)


@device
@pytest.mark.parametrize("tuned", [False, True])
def test_row_unpack_restores_contiguous_configuration(tmp_path, tuned):
    # The first projection spans three K slices and the last strip has
    # only five rows. The second projection is bandwidth bound at
    # these rates with firmware costs disabled, so a tie retains the
    # original contiguous unpack. This exercises the transition itself.
    rng = np.random.default_rng(91)
    x, w, v = (rng.integers(-1, 2, size=shape).astype(np.float32) / 4 for shape in [(21, 528), (528, 32), (672, 512)])
    run = mosaic.compile(
        cnp.reshape(cnp.asarray(x) @ cnp.asarray(w), (1, 672)) @ cnp.asarray(v),
        backend="sonic",
        target="blackhole",
        output_path=tmp_path,
        autotune=tuned,
        performance_model={"scalar_cycles": 8, "dram_bytes_per_cycle": 4, "firmware_percent": 0},
    )
    assert [op["row_input"] for op in run.plan["performance"]["operations"]] == [tuned, False]
    assert (".equ SONIC_ROW_INPUT, 1" in run.assembly_path.read_text()) == tuned
    np.testing.assert_array_equal(run(), (x @ w).reshape(1, 672) @ v)


@device
@pytest.mark.parametrize("columns", [31, 32])
def test_row_scatter_and_partial_depth(tmp_path, columns):
    # The two output tiles share a padded pitch of 32 words. The
    # second K slice contains just three words per input row. Both
    # plain and packed RHS layouts must preserve FP32 accumulation.
    rng = np.random.default_rng(92)
    x = cnp.asarray(rng.standard_normal((8, 259), dtype=np.float32))
    w = cnp.asarray(rng.standard_normal((259, columns), dtype=np.float32))
    result = cnp.nn.relu(x @ w)
    tuned = mosaic.compile(result, backend="sonic", target="blackhole", output_path=tmp_path / "tuned", autotune=True)
    original = mosaic.compile(result, backend="sonic", target="blackhole", output_path=tmp_path / "original")
    op = tuned.plan["performance"]["operations"][0]
    assert op["row_input"] and op["packed_rhs"] == (columns == 32)
    assert op["workers"] == 1 and op["block"][1] >= 32
    # The contiguous traversal packs 17 depth tiles, including the
    # padded last column, and accumulates both full tiles twice.
    base = original.plan["performance"]["operations"][0]
    assert base["workers"] == 1 and not base["packed_rhs"]
    assert base["scalar_ops"] == (8 + 32) * 17 * 16 + 2 * 8 * 32
    np.testing.assert_array_equal(tuned(), original())
