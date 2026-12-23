"""Check the policy score after adjacent streams have selected their SRAM layout."""

from math import ceil
import shutil

import numpy as np
import pytest

import composit as cnp
from composit.nn.layers import batch_norm
import mosaic


@pytest.mark.skipif(
    not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the RISC-V C++26 cross-compiler",
)
def test_stream_controller_overlap(tmp_path):
    def tensor(*shape):
        return cnp.asarray(np.ones(shape, dtype=np.float32))

    def project(x, channels):
        weight = tensor(channels, 1, 1, x.shape[-1])
        y = cnp.nn.convolution(x, weight, channels_last=True)
        return cnp.nn.relu(batch_norm(y, *(tensor(channels) for _ in range(4))))

    # The expansion hands depth panels to the contraction. The producer
    # defers every store, while the consumer overlaps all but its last block.
    first = project(tensor(8, 28, 28, 128), 512)
    last = project(first, 128) + tensor(128)
    run = mosaic.compile(
        last,
        output_path=tmp_path,
        backend="sonic",
        target="galaxy",
        autotune=True,
        performance_model={"firmware_percent": 200},
    )
    p = run.plan["performance"]
    producer, consumer = (op for op in p["operations"] if op.get("conv_norm"))
    assert tuple(producer["output_tile"]) == tuple(consumer["input_tile"]) == (8, 128)
    assert producer["defer_stores"] and not consumer.get("defer_stores")
    assert consumer["whole_strips"]
    for op, width in ((producer, 512), (consumer, 128)):
        workers = op["workers"]
        pixels = 8 * 28 * 28
        pages = ceil(pixels * width * 4 / (4096 * workers))
        # One SRAM command per 8×128 page. Input commands are shorter
        # than the matrix pipeline and execute on the other port.
        blocks = ceil(pixels / (workers * op["block"][0]))
        drain = pages if op.get("defer_stores") else ceil(pages / blocks)
        assert op["firmware_cycles"] == 2 * (960 + 216 * op["sync_events"] + 64 * drain)
        local = max(op["compute_cycles"], op["dram_cycles"], op["noc_cycles"])
        assert op["estimated_cycles"] == local + op["sync_cycles"] + op["firmware_cycles"]
    assert p["estimated_cycles"] == sum(op["estimated_cycles"] for op in p["operations"])
    assert p["estimated_cycles"] == min(c["estimated_cycles"] for c in p["candidates"] if c["feasible"])
