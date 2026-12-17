from functools import cache
import os
import subprocess

import numpy as np
import pytest

import composit as cnp
from extensions.sonic import INCLUDE_DIR
import mosaic
from mosaic.aligned_array import create_aligned_array
from mosaic.backends.sonic import runtime


def test_arena_limit_and_first_fit(tmp_path):
    # Even a single unfused intermediate exceeds the first candidate.
    values = np.arange(16_385, dtype=np.float32)
    x = cnp.asarray(values)
    output = (x + x) + x
    options = dict(backend="sonic", output_path=tmp_path, fuse_kernels=False)
    sizes = (64 * 1024, 1024 * 1024, 2 * 1024 * 1024)
    with pytest.raises(MemoryError) as small:
        mosaic.compile(output, memory_limit_bytes=sizes[0], **options)
    with pytest.raises(MemoryError) as zero:
        mosaic.compile(output, memory_limit_bytes=0, **options)
    with pytest.raises(MemoryError) as candidates:
        mosaic.compile(output, arena_sizes=(0, sizes[0]), **options)
    if runtime._standard(os.environ.get("CXX", "g++")) == "c++26":
        # 16,385 floats occupy 65,600 bytes after cache line alignment.
        assert "65600 bytes, but the limit is 65536 bytes" in str(small.value)
        assert "65600 bytes, but the limit is 0 bytes" in str(zero.value)
        assert "65600 bytes, but no candidate fits" in str(candidates.value)

    run = mosaic.compile(output, arena_sizes=sizes, **options)
    assert sizes[0] < run.required_bytes <= sizes[1]
    assert run.arena_attempts == 2
    assert run.arena_bytes == sizes[1]
    out = np.empty_like(values)
    assert run(out=out) is out
    np.testing.assert_array_equal(out, 3 * values, strict=True)


def test_cpp20_fallback(tmp_path, monkeypatch):
    # Simulate an older toolchain for the feature probe, then build real
    # models with the selected language mode. Keep the test cache private.
    compiler = subprocess.run
    probes, compilations = [], []

    def run(command, **kwargs):
        if "-E" in command and "-std=c++26" in command:
            probes.append(command)
            return subprocess.CompletedProcess(command, 1)
        if "-c" in command:
            compilations.append([arg for arg in command if str(arg).startswith("-std=")])
        return compiler(command, **kwargs)

    monkeypatch.setattr(runtime, "_standard", cache(runtime._standard.__wrapped__))
    monkeypatch.setattr(subprocess, "run", run)
    data = np.arange(17, dtype=np.float32)
    x = cnp.asarray(data)
    result = (x + x) - x
    with pytest.raises(MemoryError, match="does not fit"):
        mosaic.compile_graph(result, output_path=tmp_path, fuse_kernels=False, memory_limit_bytes=0)
    graph = mosaic.compile_graph(result, output_path=tmp_path, fuse_kernels=False)
    np.testing.assert_array_equal(graph.bind()(), data)
    assert len(probes) == 1
    assert compilations == [["-std=c++20"], ["-std=c++20"]]


def test_compile_graph_bind_exact_storage(tmp_path):
    values = np.arange(1025, dtype=np.float32)
    x = cnp.asarray(values)
    graph = mosaic.compile_graph((x + x) - x, backend="sonic", output_path=tmp_path, fuse_kernels=False)
    # Only x + x needs internal storage. Round its byte count up to a cache line.
    assert graph.arena_bytes == graph.required_bytes == (values.nbytes + 63) // 64 * 64

    # Leave a guard after the exact allocation to detect writes past the end.
    storage = create_aligned_array((graph.required_bytes + 64,), dtype=np.uint8, alignment=64)
    storage.fill(0xA5)
    arena = storage[:-64]
    with pytest.raises(MemoryError):
        graph.bind(arena=arena[:-1])
    with pytest.raises(TypeError):
        graph.bind(arena=arena.view(np.float32))
    with pytest.raises(ValueError):
        graph.bind(arena=storage[1:])
    readonly = arena.view()
    readonly.flags.writeable = False
    with pytest.raises(ValueError):
        graph.bind(arena=readonly)
    manual = graph.bind(arena=arena)
    with pytest.raises(ValueError, match="overlap"):
        manual(out=arena.view(np.float32)[: values.size])
    automatic = graph.bind()
    for run in (manual, automatic):
        assert run.arena_bytes == run.required_bytes == graph.required_bytes
        np.testing.assert_array_equal(run(), values, strict=True)
        values *= -1
        np.testing.assert_array_equal(run(), values, strict=True)
    assert np.any(arena != 0xA5)
    assert np.all(storage[-64:] == 0xA5)
    (source,) = tmp_path.glob("*.cpp")
    assert "constexpr sonic::graph::model" in source.read_text()


@pytest.mark.parametrize("manual", [False, True])
def test_reuse_with_reshape_alias_and_multiple_outputs(tmp_path, manual):
    values = np.arange(192 * 96, dtype=np.float32).reshape(192, 96)
    bias = np.arange(96, dtype=np.float32)
    weight = cnp.asarray(bias)
    shifted = cnp.asarray(values) + weight
    alias = cnp.reshape(shifted, (96, 192))
    first = alias + alias
    last = first
    for _ in range(8):
        last = last + alias

    # The alias stays live until the final addition, and the first requested
    # result must survive reuse of the later intermediate buffers.
    options = dict(backend="sonic", output_path=tmp_path, constants=[weight], fuse_kernels=False, reuse_buffers=True)
    if manual:
        graph = mosaic.compile_graph(first, last, **options)
        arena = create_aligned_array((graph.required_bytes,), dtype=np.uint8, alignment=64)
        run = graph.bind(arena=arena)
    else:
        run = mosaic.compile(first, last, **options)
        assert run.arena_attempts == 1
    # The first slot holds shifted. The remaining two alternate between adds.
    # Both requested outputs are external.
    assert run.plan[alias.node] == "view"
    assert run.arena_bytes == run.required_bytes == 3 * values.nbytes

    frozen = bias.copy()
    bias.fill(100)
    expected = (values + frozen).reshape(alias.shape)
    previous = run()
    values *= -1
    updated = (values + frozen).reshape(alias.shape)
    out = (np.empty_like(updated), np.empty_like(updated))
    with pytest.raises(ValueError, match="overlap"):
        run(out=(out[0], out[0]))
    returned = run(out=out)
    for index, factor in enumerate((2, 10)):
        assert returned[index] is out[index]
        np.testing.assert_array_equal(previous[index], factor * expected, strict=True)
        np.testing.assert_array_equal(out[index], factor * updated, strict=True)
    assert len(list(tmp_path.glob("*.cpp"))) == 1


def test_zero_arena_for_external_views(tmp_path):
    values = np.arange(12, dtype=np.int64)
    ids = cnp.asarray(values)
    graph = mosaic.compile_graph(
        ids, cnp.reshape(ids, (3, 4)), output_path=tmp_path, memory_limit_bytes=0, arena_sizes=(0,)
    )
    assert graph.arena_bytes == graph.required_bytes == 0
    for run in (graph.bind(), graph.bind(arena=np.empty(0, dtype=np.uint8))):
        original, view = run()
        np.testing.assert_array_equal(original, values, strict=True)
        np.testing.assert_array_equal(view, values.reshape(3, 4), strict=True)


def test_compile_time_range_placement():
    # The two graphs favor different placement orders. Check the budget and
    # prove that every pair of overlapping lifetimes has disjoint addresses.
    source = """
#include <sonic/arena.hpp>

template<std::size_t Lines>
consteval bool fits(std::array<sonic::arena::node, 7> nodes) {
    for (auto& n : nodes) n.bytes *= 64;
    auto plan = sonic::arena::plan<Lines * 64>(nodes, 0);
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (nodes[i].last_use >= j &&
                plan.offsets[i] + nodes[i].bytes > plan.offsets[j] &&
                plan.offsets[j] + nodes[j].bytes > plan.offsets[i]) return false;
    return plan.required_bytes == Lines * 64;
}

static_assert(fits<11>({{{1,4}, {4,5}, {4,3}, {2,5}, {3,5}}}));
static_assert(fits<6>({{{3,1}, {2,2}, {2,4}, {3,4}, {1,6}}}));

constexpr auto chain = [] {
    std::array<sonic::arena::node, 1000> nodes{};
    for (int i = 0; i < 999; ++i) nodes[i] = {64, std::size_t(i + 1)};
    return nodes;
}();
static_assert(sonic::arena::plan<128>(chain, 0).required_bytes == 128);
"""
    subprocess.run(
        [os.environ.get("CXX", "g++"), "-std=c++20", "-I", INCLUDE_DIR, "-x", "c++", "-fsyntax-only", "-"],
        input=source,
        text=True,
        check=True,
    )
