"""A late projection can reuse the SRAM of an expired activation."""

import json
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
    # B is already in flight. Its stripe owners drain before publishing
    # the first product. C occupies the first product's storage, so its
    # upload must stay between the second and third products' barriers.
    (prefetch,) = perf["prefetches"]
    source = run.assembly_path.with_suffix(".cpp").read_text()
    _, first, second, _ = source.split(".run(io,")
    wait = f"io.wait_preload({prefetch['transaction_id']});"
    barrier = "state.grid.barrier();"
    assert source.count(wait) == first.count(barrier) == 1
    assert first.index(wait) < first.index(barrier)
    assert second.count(barrier) == 2
    assert second.index(barrier) < second.index("io.preload(") < second.rindex(barrier)
    if os.getenv("TT_METAL_SIMULATOR"):
        np.testing.assert_array_equal(run(), x @ a @ b @ c)


def test_preloads_survive_repeated_consteval_placement():
    # GCC 14 can zero an implicit reuse_from sentinel on the second
    # evaluation. A preload must never alias the output of its own step.
    source = """
#include <sonic/blackhole_prefetch.hpp>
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
constexpr auto early = prefetch_plan(second);
static_assert(early.sram_bytes == second.sram_bytes);
static_assert(early.actions[2].prefetch_at == 4);
static_assert(early.actions[2].load_before == 5 && early.actions[2].prefetch_id >= 8);
// The last weight cannot coexist with the second operation's input.
static_assert(!early.actions[3].prefetch_id);
static_assert(separate(early));
"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++26", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and the RISC-V C++26 cross-compiler",
)
def test_batched_preload_and_grid_release(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, blackhole_worker

    # Exercise consecutive barriers on either side of the 12-child tree
    # cutoff, the two reversed columns and complete multicast rectangles.
    # A single worker must drain the 128-request preload window.
    source = tmp_path / "preload.cpp"
    source.write_text("""
#include "blackhole_device.hpp"
using namespace sonic::blackhole;
extern "C" [[gnu::section(".layout"), gnu::used]] const Entry layout[] = {{"done", 0xfffc}};
extern "C" void block() {
  auto& grid = *reinterpret_cast<grid::Grid*>(0x10000);
  auto& io = *reinterpret_cast<GraphIO*>(0x11000);
  io.core_index = grid.index;
  io.core_count = grid.count;
  io.arena = reinterpret_cast<float*>(0x20000);
  constexpr unsigned page = DeviceIO::sram_stripe, bytes = 129 * page + 64;
  for (unsigned pass = 0; pass < 2; ++pass) {
    constexpr unsigned input = DeviceIO::sram_base + 64;
    const unsigned tag = !pass && grid.count > 1 ? 8 : 0;
    io.preload(input, 128 + pass * 4, bytes, true, tag);
    if (tag) {
      // A release may overlap an unrelated asynchronous read. Its
      // write acknowledgments must be independent of the preload ID.
      grid.barrier();
      io.wait_preload(tag);
    }
    grid.barrier();
    // Read the shared stripes from a different worker on each pass.
    if (grid.index == (pass ? grid.count - 1 : 0)) {
      alignas(64) float row[page / 4];
      for (unsigned offset = 0; offset < bytes; offset += page) {
        const unsigned n = bytes - offset < page ? bytes - offset : page;
        io.read(input + offset, row, n);
        io.write((pass + 1) * 1048576 + offset, row, n);
      }
    }
    grid.barrier();
  }
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, layout = blackhole_compiler.build(tmp_path / "preload.S", source, profile=True, optimize="-Os")
    data = np.arange(129 * 1024 + 17, dtype=np.float32)
    outputs = [(i << 20, 0, data.nbytes - 4) for i in (1, 2)]
    # Alternate aligned reads with the four-byte-shifted staging fallback.
    for cores in (1, 13, 14, 20, 30, 119, 120):
        plan = dict(
            layout,
            chips=1,
            stages=1,
            stage_address=0x10040,
            grid_address=0x10000,
            cores_per_stage=[cores],
            max_cycles=5_000_000,
        )
        profile = tmp_path / f"profile-{cores}.json"
        direct, staged = blackhole_worker.run(firmware, plan, [(128, 1, data)], outputs, profile_path=profile)
        assert direct == data[:-1].tobytes()
        assert staged == data[1:].tobytes()
        totals = json.loads(profile.read_text())["totals"]
        assert totals["dram_read_bytes"] == totals["dram_write_bytes"] == 2 * (data.nbytes - 4)
        # A full pass over eight banks, then a partial stripe in bank zero.
        assert totals["dram_read_bytes_per_bank"] == [2 * (65536 + 4096 + 64)] + [2 * 65536] * 7
