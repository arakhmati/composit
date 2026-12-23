"""Independent images can share one firmware launch and one tile arena."""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import composit as cnp
from composit.numpy.core import create_input
from extensions.sonic import INCLUDE_DIR
import mosaic


def test_image_tile_independence():
    # Every shape has N rows, even the illegal cases. A mask of frozen
    # per-image constants is not interchangeable with a shared bias.
    source = """
#include <sonic/blackhole_batch_cost.hpp>
using namespace sonic::graph;
template <int N, bool swap = false, bool reduce = false, bool per_image = false, bool visible = false>
struct Classifier {
    static constexpr Node nodes[] = {
        {Op::Input, {}, {N, N, N, 4}, {}, -1, false, false, 0},
        {Op::Input, {}, {N, 1, 1, N}, {}, -1, false, false, -1, 0},
        {Op::Input, {}, {per_image ? N : 1, N}, {}, -1, false, false, -1, 1},
        {Op::transpose, {0}, {N, N, 4, N}, {swap ? 1 : 0, 2, 3, swap ? 0 : 1}, -1},
        {Op::convolution, {3, 1}, {N, N, 4, N}, {}, visible ? 1 : -1, true},
        {Op::mean, {4}, {N, N}, {reduce ? 0 : 1, 2}, -1},
        {Op::add, {5, 2}, {N, N}, {}, 0}
    };
    static constexpr model graph{nodes, 1, true, true};
    static constexpr auto tiles = sonic::blackhole::ImageBatch<graph>::layout.count;
};
static_assert(Classifier<16>::tiles == 2);
static_assert(Classifier<8>::tiles == 1 && Classifier<17>::tiles == 1);
static_assert(Classifier<16, true>::tiles == 1);
static_assert(Classifier<16, false, true>::tiles == 1);
static_assert(Classifier<16, false, false, true>::tiles == 1);
static_assert(Classifier<16, false, false, false, true>::tiles == 1);

using namespace sonic::blackhole;
// Pair only complete groups. A 24-image graph still walks three tiles,
// while a 32-image graph processes two pairs in the same arena.
static_assert(folded_tiles_per_pass(Classifier<16>::tiles) == 2);
static_assert(folded_tiles_per_pass(Classifier<24>::tiles) == 1);
static_assert(folded_tiles_per_pass(Classifier<32>::tiles) == 2);
static_assert(folded_waves(8, 3, 1, 512, 32, 16) == 1);
static_assert(folded_waves(16, 3, 1, 512, 32, 16) == 2);

// The alternating RGB port restarts at zero for every tile. Advance
// through the complete eight-bank period and a partial final period.
static_assert([] consteval {
    constexpr unsigned stripe = 65536, tiles = 10;
    Estimate op;
    op.dram(false, 0, 3 * stripe, 3 * stripe * tiles);
    op.port1[1] = stripe * tiles;
    batch_range(op, 0, 3 * stripe, tiles, false, stripe);
    for (int b = 0; b < 8; ++b) {
        if (op.reads[b] != stripe * (3 + (b < 6))) return false;
        if (op.port1[b] != stripe * (1 + (b == 1 || b == 4))) return false;
    }
    return true;
}());
"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
@pytest.mark.parametrize(
    "target, simulator, channels",
    [("blackhole", "TT_METAL_SIMULATOR", 32), ("galaxy", "COMPOSIT_BLACKHOLE_X32_SIMULATOR", 16)],
)
def test_image_tiles_single_launch(tmp_path, target, simulator, channels):
    rng = np.random.default_rng(4482)

    def data(*shape):
        return rng.integers(-1, 2, shape).astype(np.float32)

    x = data(16, channels, 8, 8)
    filters, projection = data(256, 1, 1, channels), data(256, 50)
    weights, dense = cnp.asarray(filters), cnp.asarray(projection)

    def compile_images(images, name):
        src = create_input("x", lambda: images, images.shape, images.dtype)
        features = cnp.nn.convolution(cnp.transpose(src, (0, 2, 3, 1)), weights, channels_last=True)
        pooled = cnp.mean(cnp.transpose(features, (0, 3, 1, 2)), axis=(2, 3))
        return mosaic.compile(
            pooled @ dense,
            backend="sonic",
            target=target,
            constants=[weights, dense],
            output_path=tmp_path / name,
            autotune=True,
        )

    run = compile_images(x, "tiled")
    p = run.plan["performance"]
    assert p["selected"] == "image_tiles"
    # The two libraries have equal node counts but different shapes.
    # The second must emit its own tiled transpose in the same process.
    source = run.assembly_path.with_suffix(".cpp").read_text()
    assert f"work.element.interleave<{channels},64>" in source
    assert p["batch_tiles"] == 2 and p["batch_tile_size"] == 8
    assert p["estimated_cycles"] < next(c["estimated_cycles"] for c in p["candidates"] if c["name"] == "fused_stage")
    assert run.plan["stages"] == 1 and p["wire_bytes"] == 0
    # The 50-column projection is padded to four panels. Its SRAM pages
    # and the 1x1 weights are filled once before starting the tile loop.
    shared = filters.nbytes + 256 * 64 * 4
    assert p["batch_shared_input_bytes"] == shared
    assert p["dram_read_bytes"] == x.nbytes + shared
    assert p["dram_write_bytes"] == 16 * 50 * 4
    assert p["mma"] == 16 * 8 * 8 // 8 * 16 * (channels // 16) + 2 * 4 * 16
    assert sum(p["dram_read_bytes_per_bank"]) == p["dram_read_bytes"]
    assert sum(p["dram_write_bytes_per_bank"]) == p["dram_write_bytes"]
    if os.getenv(simulator):
        profile = tmp_path / "tiled.json"
        actual = run(profile_path=profile)
        totals = json.loads(profile.read_text())["totals"]
        for key in ("mma", "dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == p[key]
        tile = x[:8].copy()
        reference = compile_images(tile, "tile")
        first = reference()
        tile[:] = x[8:]
        expected = np.concatenate((first, reference()))
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

        profile = tmp_path / "resident.json"
        with run.session(profile_path=profile) as forward:
            perf = forward.plan["performance"]
            assert perf["persistent_input_bytes"] == shared
            assert perf["forward_dram_read_bytes"] == x.nbytes
            np.testing.assert_array_equal(forward(), expected)
            x[:] = x[::-1]
            np.testing.assert_array_equal(forward(), expected[::-1])
        init, *passes = json.loads(profile.read_text())["phases"]
        assert init["totals"]["dram_read_bytes"] == shared
        for phase in passes:
            assert phase["totals"]["dram_read_bytes"] == x.nbytes
            assert phase["totals"]["mma"] == p["mma"]
