import ctypes
import os
from pathlib import Path
import subprocess

import pytest

from mosaic.backends import x86
from mosaic.backends.x86.compile import compile_shared_library


def test_compile_and_load_shared_library(tmp_path):
    output = tmp_path / "directory with spaces"
    output.mkdir()
    source = output / "kernel.cpp"
    source.write_text("""
static_assert(__cplusplus > 202302L);
extern "C" int add(int a, int b) { return a + b; }
""")
    flags = ["-DTEST_BUILD"]
    library_path = compile_shared_library(source, flags=flags, compile_assembly=True)
    assert flags == ["-DTEST_BUILD"]
    assert library_path.endswith(".dll" if os.name == "nt" else ".so")
    assert source.with_suffix(".s").exists()
    library = ctypes.CDLL(library_path)
    library.add.argtypes = [ctypes.c_int, ctypes.c_int]
    library.add.restype = ctypes.c_int
    assert library.add(19, 23) == 42


def test_compiler_failure_is_reported(tmp_path):
    source = tmp_path / "broken.cpp"
    # The assertion itself cannot be evaluated. Its message appears in
    # GCC's source excerpt even though the compiler found no overflow.
    source.write_text('int size; static_assert(size > 0, "SONIC_ARENA_SIZE_OVERFLOW");\n')
    with pytest.raises(subprocess.CalledProcessError):
        compile_shared_library(source)


def test_persistent_worker_partitions(tmp_path):
    source = tmp_path / "workers.cpp"
    source.write_text("""
struct alignas(64) MosaicScratch { unsigned char data[64]; };
#include "thread_pool.hpp"

extern "C" bool check_workers() {
    MosaicPool pool;
    pool.start(4);
    std::thread::id ids[4];
    mosaic_parallel_for(&pool, 4, [&](int64_t begin, int64_t end, MosaicScratch&) {
        for (int64_t i = begin; i < end; ++i) ids[i] = std::this_thread::get_id();
    });
    if (ids[0] != std::this_thread::get_id()) return false;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < i; ++j)
            if (ids[i] == ids[j]) return false;

    // Alternate uneven and underfilled jobs on the same workers.
    for (int count : {9, 2, 1, 7, 3, 9}) {
        std::thread::id owners[9];
        mosaic_parallel_for(&pool, count, [&](int64_t begin, int64_t end, MosaicScratch&) {
            for (int64_t i = begin; i < end; ++i) owners[i] = std::this_thread::get_id();
        });
        int index = 0;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < count / 4 + (i < count % 4); ++j)
                if (owners[index++] != ids[i]) return false;
    }
    return true;
}
""")
    library = ctypes.CDLL(compile_shared_library(source, include_paths=[Path(x86.__file__).parent], threaded=True))
    library.check_workers.restype = ctypes.c_bool
    assert library.check_workers()
