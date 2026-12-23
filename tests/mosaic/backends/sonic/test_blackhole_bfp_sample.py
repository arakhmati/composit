"""Packed 1×1 projection inputs across all 120 Blackhole workers."""

import os
import shutil

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)


@pytest.mark.parametrize("batch", [8, 16])
def test_compact_shortcuts(tmp_path, batch):
    from mosaic.backends.sonic import blackhole_compiler
    from mosaic.backends.sonic.blackhole_profile import SonicDevice

    source = tmp_path / "sample.cpp"
    source.write_text("""
#include "blackhole_bfp_halo.hpp"
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"),gnu::used]] const Entry layout[] = {
  {"done", 0xfffc}, {"grid", 0x14000}
};
struct Shape {
  unsigned w, channels;
  unsigned h = w, sh = 2, kh = 1, oh = h / 2, batch = BATCH;
  constexpr unsigned rows() const { return batch * oh * oh; }
};
extern "C" void block() {
  auto& io = *reinterpret_cast<DeviceIO*>(0x10000);
  auto& grid = *reinterpret_cast<grid::Grid*>(0x14000);
  io.core_index = grid.index;
  io.core_count = grid.count;
  auto* bank = reinterpret_cast<float*>(0x80000);
  auto* local = reinterpret_cast<float*>(0xa0000);
  static constexpr BfpHalo jobs[] = {{Shape{56,256},120},{Shape{28,512},120},{Shape{14,1024},120}};
  static_assert(jobs[0].sample_fits(36 * 1024) && !jobs[0].sample_fits(128));
  for (unsigned i = 0; i < 3; ++i) {
    const auto& halo = jobs[i];
    io.arena = reinterpret_cast<float*>(0x20000 + i * 0x20000);
    SramSpace space(io);
    BfpPort port(space, 0);
    port.select(0);
    const ResidualLayout layout(BATCH * halo.w * halo.w, halo.panels * 16);
    const BfpShard input(space, DeviceIO::sram_base);
    if (layout.teams) {
      for (unsigned lane = 0; lane < 4; ++lane)
        halo.local_samples(port, input, bank, local, grid.index, layout, lane);
    } else {
      for (unsigned lane = 0; lane < 4; ++lane) halo.read_samples(port, input, bank, grid.index, lane);
      for (unsigned lane = 0; lane < 5; ++lane) halo.compact(bank, local, grid.index, lane);
    }
    grid.barrier();
    const unsigned span = (halo.panel + grid.count - 1) / grid.count;
    const unsigned start = span * grid.index;
    if (start < halo.panel) {
      auto* out = reinterpret_cast<float*>(0xb0000 + i * 0x10000);
      for (unsigned lane = 0; lane < 2; ++lane)
        halo.fetch<BfpHalo::chunk_words>(port, local, out, start,
            halo.panel - start < span ? halo.panel - start : span, grid.index, lane, 2);
      port.drain();
    }
    grid.barrier();
  }
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(tmp_path / "sample.S", source, defines=(f"BATCH={batch}",))
    rng = np.random.default_rng(137)
    inputs = []
    with SonicDevice(os.environ["TT_METAL_SIMULATOR"], 1) as device:
        for i, (side, panels) in enumerate([(56, 16), (28, 32), (14, 64)]):
            chunks = rng.integers(0, 256, (panels * side**2 * batch // 8, 144), dtype=np.uint8)
            inputs.append((side, panels, chunks))
            stripes = chunks.reshape(-1, 8, 144)
            for core in range(120):
                if batch == 16 and side in (56, 28):
                    teams = 1 if side == 56 else 4
                    group, worker = divmod(core, 120 // teams)
                    packed = stripes.reshape(teams, panels // teams, -1, 8, 144)[group].swapaxes(0, 1)
                    shard = np.array_split(packed, 120 // teams)[worker]
                else:
                    shard = stripes[core::120]
                device.write_l1(0, 0x20000 + i * 0x20000, shard.tobytes(), core)
        device.start_cores(0, firmware, plan["done"], plan["grid"], 120)
        device.wait([0], 200_000, drain=120)
        for i, (side, panels, chunks) in enumerate(inputs):
            samples = []
            per_panel = (side // 2) ** 2 * batch // 8
            span = (per_panel + 119) // 120
            for core in range(120):
                count = min(span, per_panel - core * span)
                if count > 0:
                    data = device.read_l1(0, 0xB0000 + i * 0x10000, panels * count * 144, core)
                    samples.append(np.frombuffer(data, np.uint8).reshape(panels, count, 144))
            actual = np.concatenate(samples, axis=1).reshape(-1, 144)
            for part in (slice(0, 8), slice(16, None)):
                expected = chunks[:, part].reshape(panels, batch, side, side, -1)[:, :, ::2, ::2]
                np.testing.assert_array_equal(actual[:, part], expected.reshape(actual[:, part].shape))


def test_pointwise_panel_reads(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler
    from mosaic.backends.sonic.blackhole_profile import SonicDevice

    # A nonzero first owner makes the local stripe wrap and the
    # physical page wrap happen at different positions. The 7x7 grid
    # shifts every new panel one chunk further into a stripe.
    source = tmp_path / "panels.cpp"
    source.write_text("""
#include "blackhole_bfp_space.hpp"
using namespace sonic::blackhole;
struct Entry { char name[24]; unsigned value; };
extern "C" [[gnu::section(".layout"),gnu::used]] const Entry layout[] = {
  {"done", 0xfffc}, {"grid", 0x14000}
};
extern "C" void block() {
  auto& io = *reinterpret_cast<DeviceIO*>(0x10000);
  auto& grid = *reinterpret_cast<grid::Grid*>(0x14000);
  io.core_index = grid.index;
  io.core_count = grid.count;
  io.arena = reinterpret_cast<float*>(0x20000);
  SramSpace space(io);
  BfpShard input(space, DeviceIO::sram_base + 117 * 4096);
  for (unsigned readers = 1; readers <= 2; ++readers) {
    const unsigned panels = readers == 1 ? 8 : 128;
    auto* out = reinterpret_cast<float*>(0x40000 + readers * 0x30000);
    for (unsigned lane = 0; lane < readers; ++lane) {
      BfpPort port(space, 1 + lane);
      port.select(1 + lane * 6);
      port.pointwise(input, out, 49, panels, grid.index, lane, readers, grid.index % 42, grid.index % 8 + 1);
    }
    for (unsigned lane = 0; lane < readers; ++lane) BfpPort::wait(1 + lane * 6);
  }
  *reinterpret_cast<volatile unsigned*>(0xfffc) = 1;
}
""")
    firmware, plan = blackhole_compiler.build(tmp_path / "panels.S", source)
    rng = np.random.default_rng(530)
    chunks = rng.integers(0, 256, (128, 49, 144), dtype=np.uint8)
    stripes = chunks.reshape(-1, 8, 144)
    with SonicDevice(os.environ["TT_METAL_SIMULATOR"], 1) as device:
        for core in range(120):
            address = 0x20000 + (4096 if core < 117 else 0)
            device.write_l1(0, address, stripes[(core - 117) % 120 :: 120].tobytes(), core)
        device.start_cores(0, firmware, plan["done"], plan["grid"], 120)
        device.wait([0], 200_000, drain=120)
        for core in range(120):
            start, n = core % 42, core % 8 + 1
            for readers, panels in ((1, 8), (2, 128)):
                address = 0x40000 + readers * 0x30000
                data = device.read_l1(0, address, panels * n * 144, core)
                assert data == chunks[:panels, start : start + n].tobytes()
