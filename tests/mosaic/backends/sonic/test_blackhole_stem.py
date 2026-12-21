"""The RGB stem retains seven full image rows and two padded filter slices."""

import json
import os
import shutil

import numpy as np
import pytest

import composit as cnp
import mosaic
from composit.nn.layers import batch_norm


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_rgb_stem_ring(tmp_path):
    rng = np.random.default_rng(1203)

    def tensor(*shape):
        return cnp.asarray(rng.standard_normal(shape, dtype=np.float32))

    image = tensor(3, 73, 63, 3)
    x = cnp.nn.convolution(image, tensor(64, 7, 7, 3), strides=(2, 2), padding=(3, 3), channels_last=True)
    variance = cnp.asarray(rng.random(64, dtype=np.float32))
    y = cnp.nn.relu(batch_norm(x, tensor(64), variance, tensor(64), tensor(64)))
    z = cnp.nn.convolution(y, tensor(16, 1, 1, 64), channels_last=True)

    def compile_graph(name, tune):
        return mosaic.compile(z, backend="sonic", target="blackhole", output_path=tmp_path / name, autotune=tune)

    run = compile_graph("ring", True)
    p = run.plan["performance"]
    (op,) = (o for o in p["operations"] if o.get("rgb_stem"))
    assert op["patch_cache_bytes"] == 7 * (224 * 3 + 32) * 4
    assert op["resident_filter_bytes"] == 64 * 160 * 4
    assert op["resident_norm_bytes"] == 4 * 64 * 4
    assert op["mma"] == 3 * 37 * 4 * 40
    assert op["max_mma_per_core"] == 4 * 40
    if os.getenv("TT_METAL_SIMULATOR"):
        profile = tmp_path / "profile.json"
        actual = run(profile_path=profile)
        expected = compile_graph("reference", False)()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
        totals = json.loads(profile.read_text())["totals"]
        assert totals["mma"] == p["mma"]
        for key in ("dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
            assert totals[key] == list(p[key])
