import os
from struct import pack

import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic import ttsim

simulator = pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires Blackhole ttsim and binutils")


def compile_product(path, left, right, **kwargs):
    return mosaic.compile(left @ right, output_path=path, backend="sonic", target="blackhole", **kwargs)


def test_layout_and_assembly(tmp_path):
    a = cnp.asarray(np.zeros((16, 32), dtype=np.float32))
    b = cnp.asarray(np.zeros((32, 32), dtype=np.float32))
    run = compile_product(tmp_path, a, b)
    text = run.assembly_path.read_text()
    assert ".ttinsn" in text and "UNPACR" in text and "MVMUL" in text and "PACR" in text
    with pytest.raises(NotImplementedError, match="8x16"):
        run.link_firmware(send=2)
    with pytest.raises(ValueError, match="contiguous"):
        run(out=np.empty((32, 16), dtype=np.float32).T)
    p = run.plan
    assert {p["A_BANK"], p["B_BANK"], p["C_BANK"]} == {0, 1, 2}
    # All A tiles plus one B column panel allow a single read of each input.
    assert p["B_OUTER"] and p["PANEL_BYTES"] == p["INNER_BYTES"] == 2048
    assert p["DRAM_READ_BYTES"] == 6144 and p["DRAM_WRITE_BYTES"] == 2048
    assert run.arena_bytes == 4096 + 2048 + 2048 + 512
    assert all(p[key] % 64 == 0 for key in ("A_L1", "B_L1", "C_L1", "DRAM_BASE"))

    medium = compile_product(tmp_path, a, b, memory_limit_bytes=6656)
    assert medium.plan["B_OUTER"] and medium.plan["PANEL_BYTES"] == 2048
    assert medium.plan["C_L1"] == medium.plan["A_L1"]
    assert medium.plan["DRAM_READ_BYTES"] == 8192

    # The smaller panel fits below the threshold for caching B.
    small = compile_product(tmp_path, a, b, memory_limit_bytes=6144)
    assert not small.plan["B_OUTER"] and small.plan["PANEL_BYTES"] == 1024
    assert small.plan["C_L1"] == small.plan["B_L1"]
    assert small.arena_bytes == 6144 and small.plan["DRAM_READ_BYTES"] == 10240

    streamed = compile_product(tmp_path, a, b, memory_limit_bytes=5632)
    assert streamed.plan["PANEL_BYTES"] == 0 and streamed.arena_bytes == 5632
    assert streamed.plan["DRAM_READ_BYTES"] == 12288
    with pytest.raises(MemoryError):
        compile_product(tmp_path, a, b, memory_limit_bytes=5631)
    separate = compile_product(tmp_path, a, b, reuse_buffers=False, memory_limit_bytes=6144)
    assert len({separate.plan[key] for key in ("A_L1", "B_L1", "C_L1")}) == 3


def test_ethernet_ports(tmp_path):
    a = cnp.asarray(np.zeros((8, 16), dtype=np.float32))
    b = cnp.asarray(np.eye(16, dtype=np.float32))
    run = compile_product(tmp_path, a, b)
    for receive, send in [(None, None), (4, 4), (-1, None), (0, 12)]:
        with pytest.raises(ValueError, match="port"):
            run.link_firmware(receive=receive, send=send)


def test_unsupported_graph_and_options(tmp_path):
    x = cnp.asarray(np.eye(3, dtype=np.float32))
    labels = cnp.asarray(np.ones((1, 3), dtype=np.int64))
    with pytest.raises(NotImplementedError, match="outputs must be float32"):
        mosaic.compile_graph(labels, output_path=tmp_path, target="blackhole")
    with pytest.raises(ValueError, match="Only Sonic"):
        mosaic.evaluate(x @ x, output_path=tmp_path, target="blackhole")
    with pytest.raises(ValueError, match="Unknown Sonic target"):
        mosaic.compile_graph(x @ x, output_path=tmp_path, target="other")
    for options in ({"num_threads": 2}, {"arena_sizes": (4096,)}):
        with pytest.raises(ValueError, match="selects cores automatically"):
            compile_product(tmp_path, x, x, **options)
    assert not list(tmp_path.iterdir())


@simulator
@pytest.mark.parametrize(
    "m,k,n,limit",
    [
        (8, 16, 16, None),  # native MVMUL extent
        (5, 31, 35, None),  # A panel and three partial edges
        (23, 59, 31, None),  # keep all of B resident
        (16, 32, 32, 6656),  # B panel, output in column-block order
        (11, 48, 72, 5632),  # streaming
        (19, 529, 34, None),  # multiple 16 KiB NoC bursts and a tail
    ],
)
def test_tensix_gemm(tmp_path, m, k, n, limit):
    rng = np.random.default_rng(11)
    left = rng.integers(-4, 5, (m, k)).astype(np.float32)
    right = rng.integers(-4, 5, (k, n)).astype(np.float32)
    run = compile_product(tmp_path, cnp.asarray(left), cnp.asarray(right), memory_limit_bytes=limit)
    exact = left @ right
    first = run()
    np.testing.assert_array_equal(first, exact, strict=True)
    # The data path converts FP32 operands to TF32 in the unpackers.
    left[:] = rng.standard_normal(left.shape)
    right[:] = rng.standard_normal(right.shape)
    expected = left @ right
    out = np.empty_like(expected)
    assert run(out=(out,)) is out
    assert np.linalg.norm(out - expected) / np.linalg.norm(expected) < 0.003
    np.testing.assert_array_equal(first, exact, strict=True)


@simulator
def test_frozen_and_shared_operands(tmp_path):
    values = np.full((16, 16), 1.0078125, dtype=np.float32)
    weight = cnp.asarray(values)
    # The low mantissa bit exercises all four matrix fidelity phases.
    expected = values @ values
    run = compile_product(tmp_path, weight, weight, constants=[weight])
    values.fill(0)
    np.testing.assert_array_equal(run(), expected, strict=True)


@simulator
def test_simulator_failure_isolation():
    options = dict(output_address=65536, output_size=4, done_address=4092, max_cycles=256)
    with pytest.raises(TimeoutError):
        ttsim.run(pack("<I", 0x6F), {}, **options)  # jal x0, 0
    with pytest.raises(RuntimeError, match="Blackhole simulation failed"):
        ttsim.run(pack("<I", 0xFFFFFFFF), {}, **options)
