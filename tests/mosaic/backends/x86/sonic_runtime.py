"""Prepare a single-output Sonic model for the native runtime benchmark."""

import ctypes as ct

import numpy as np

import mosaic
from mosaic.aligned_array import create_aligned_array


def measure(benchmark_library, graph, parameters, directory, num_threads, warmups, repeats):
    run = mosaic.compile(
        graph, constants=parameters.values(), backend="sonic", num_threads=num_threads, output_path=directory
    )
    output = create_aligned_array(graph.shape, graph.dtype, alignment=64)
    run(out=output)
    # Retain the pointer tables and their owners for the entire native loop.
    arguments = run._arguments([output])
    entry = ct.cast(run.library.run_model, ct.c_void_p)
    snapshots = np.empty((repeats, *output.shape), dtype=output.dtype)
    times = (ct.c_double * repeats)()
    benchmark = benchmark_library.measure_sonic
    benchmark.argtypes = [ct.c_void_p] * 6 + [ct.c_size_t, ct.c_void_p, ct.c_int64, ct.c_int64, ct.POINTER(ct.c_double)]
    benchmark.restype = None
    benchmark(entry, *arguments, output.nbytes, snapshots.ctypes.data, warmups, repeats, times)
    return list(snapshots), list(times), run.arena_bytes
