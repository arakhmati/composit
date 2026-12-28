"""Exercise the three TRISC queues and NCRISC input transfers on one simulated core."""

import os
from pathlib import Path
import shutil

import numpy as np
import pytest


@pytest.mark.skipif(
    not os.environ.get("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_split_panels_with_changing_strides(tmp_path):
    from mosaic.backends.sonic import blackhole_compiler, ttsim

    rng = np.random.default_rng(765)
    lhs = rng.integers(-8, 9, (64, 96)).astype(np.float32)
    rhs = rng.integers(-8, 9, (8, 80, 16)).astype(np.float32)
    source = Path(__file__).with_name("blackhole_split_device.cpp")
    firmware, plan = blackhole_compiler.build(tmp_path / "split.S", source, kernels=("blackhole_split.inc",))
    output = ttsim.run(
        firmware,
        {0x10000: lhs.tobytes(), 0x20000: rhs.tobytes()},
        output_address=0x30000,
        output_size=(64 * 112 + 32 * 128 + 8 * 32) * 4,
        done_address=plan["done"],
        max_cycles=100_000,
    )

    # All eight strips share a dispatch for each K slice (48 + 16), then
    # two full groups on four strips and a single strip at a new pitch.
    wide = lhs[:, :64] @ np.concatenate(rhs[:7, :64], axis=1)
    full = lhs[:32, :32] @ np.concatenate(rhs[:, :32], axis=1)
    packed = rhs.ravel()[: 32 * 32].reshape(2, 32, 16)
    narrow = lhs.ravel()[: 8 * 32].reshape(8, 32) @ np.concatenate(packed, axis=1)
    expected = np.concatenate((wide.ravel(), full.ravel(), narrow.ravel()))
    np.testing.assert_array_equal(np.frombuffer(output, dtype="<f4"), expected)
