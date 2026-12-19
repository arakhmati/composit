"""Check Tensix words before BRISC's two-bit instruction rotation."""

import os
import re
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic


def test_blackhole_generated_tile_instructions(tmp_path):
    a = cnp.asarray(np.zeros((8, 16), dtype=np.float32))
    b = cnp.asarray(np.eye(16, dtype=np.float32))
    program = mosaic.compile(a @ b, backend="sonic", target="blackhole", output_path=tmp_path)
    assembly = program.assembly_path.read_text()

    def words(name):
        body = assembly.split(f".macro {name}\n", 1)[1].split(".endm", 1)[0]
        return [int(word, 16) for word in re.findall(r"\.ttinsn (0x[0-9a-f]+)", body)]

    # Tile and panel kernels use different unpack address modes. The
    # matrix unit releases both source banks only on the fourth phase.
    assert words("bh_unpack_tile") == [0x420000C1, 0x428000C1]
    assert words("bh_unpack_panel") == [0x420080C1, 0x428200C1]
    assert words("bh_unpack_rows") == [0x420000C1] + [0x42888081] * 7 + [0x428000C1, 0x54400005]
    assert words("bh_mma8") == [0x26004000] * 3 + [0x26C08000]
    assert words("bh_mma1") == [0x26084000] * 3 + [0x26C88000]
    assert words("bh_pack8") == [0xA2020010, 0x41008000, 0x41010001]
    assert words("bh_pack1") == [0xA2020010, 0x41010101]


@pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and RISC-V C++26",
)
@pytest.mark.parametrize("tuned", [False, True])
def test_row_unpack_restores_contiguous_configuration(tmp_path, tuned):
    # The first projection spans three K slices and the last strip has
    # only five rows. The odd output width forces a regular unpack next.
    rng = np.random.default_rng(91)
    x, w, v = (rng.integers(-1, 2, size=shape).astype(np.float32) / 4 for shape in [(21, 528), (528, 32), (32, 19)])
    run = mosaic.compile(
        cnp.asarray(x) @ cnp.asarray(w) @ cnp.asarray(v),
        backend="sonic",
        target="blackhole",
        output_path=tmp_path,
        autotune=tuned,
        performance_model={"scalar_cycles": 8},
    )
    assert [op["row_input"] for op in run.plan["performance"]["operations"]] == [tuned, False]
    assert (".equ SONIC_ROW_INPUT, 1" in run.assembly_path.read_text()) == tuned
    np.testing.assert_array_equal(run(), x @ w @ v)
