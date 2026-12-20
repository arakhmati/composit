"""A late projection can reuse the SRAM of an expired activation."""

import os
import shutil
import subprocess

import numpy as np
import pytest

import composit as cnp
from extensions.sonic import INCLUDE_DIR
import mosaic


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_preloads_share_expired_activation_storage(tmp_path):
    rng = np.random.default_rng(361)
    x, a, b, c = (
        rng.integers(-1, 2, shape).astype(np.float32) for shape in ((16, 16), (16, 960), (960, 64), (64, 1792))
    )
    result = cnp.asarray(x) @ cnp.asarray(a) @ cnp.asarray(b) @ cnp.asarray(c)
    # Isolate the allocation decision. At a low DRAM rate the planner
    # prefers to preload every reusable weight even after dispatch costs.
    run = mosaic.compile(
        result,
        output_path=tmp_path,
        backend="sonic",
        target="blackhole",
        autotune=True,
        performance_model={"dram_bytes_per_cycle": 1},
    )
    plan = run.plan
    perf = plan["performance"]
    assert perf["selected"] == "blocked"
    assert plan["cached_input_bytes"] == x.nbytes + a.nbytes + b.nbytes + c.nbytes
    # Both intermediates must coexist during the second product. The
    # first dies before the third product loads its much larger weight.
    early, late = 16 * 960 * 4, 16 * 64 * 4
    page = 4096
    assert plan["cores_per_stage"] == (120,)
    assert late + c.nbytes <= 120 * page < early + late + c.nbytes
    baseline = next(candidate for candidate in perf["candidates"] if candidate["name"] == "baseline")
    assert baseline["sram_bytes_per_core"] == 2 * page
    assert plan["sram_bytes_per_core"] == page
    if os.getenv("TT_METAL_SIMULATOR"):
        np.testing.assert_array_equal(run(), x @ a @ b @ c)


def test_preloads_survive_repeated_consteval_placement():
    # GCC 14 can zero an implicit reuse_from sentinel on the second
    # evaluation. A preload must never alias the output of its own step.
    source = """
#include <sonic/blackhole_graph.hpp>
using namespace sonic::blackhole;
constexpr Node nodes[] = {
    {Op::Input, {}, {16, 16}, {}, -1},
    {Op::Input, {}, {16, 960}, {}, -1},
    {Op::Input, {}, {960, 64}, {}, -1},
    {Op::Input, {}, {64, 1792}, {}, -1},
    {Op::matmul, {0, 1}, {16, 960}, {}, -1},
    {Op::matmul, {4, 2}, {16, 64}, {}, -1},
    {Op::matmul, {5, 3}, {16, 1792}, {}, 0}
};
constexpr sonic::graph::model model(nodes, 1, true, true);
using Plan = Graph<model, 1, true, 1536 * 1024>;
constexpr Plan first{Policy::single_stage};
constexpr Plan second{Policy::fused_stage};
constexpr bool separate(const Plan& p) {
    for (int i = 0; i < 4; ++i) {
        const int use = p.actions[i].load_before;
        if (use < 0) return false;
        const auto input = p.actions[i].address, result = p.actions[use].address;
        if (input + p.volumes[i] * 4 > result && result + p.volumes[use] * 4 > input) return false;
    }
    return true;
}
static_assert(separate(first));
static_assert(separate(second));
"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )
