# Checking the Blackhole performance model

A compiler score ranks schedules. To check whether a faster score reflects
less work, compare the emitted program, its functional counters and its
outputs first. [Stock TTSim][sim] explicitly disclaims timing accuracy.
The hardware sources below narrow down which assumptions can be checked
without running on a board.

## How firm is the roofline?

| Quantity | Evidence | Use in a comparison |
| --- | --- | --- |
| Matrix issue | [MVMUL][shape] computes an 8 × 16 output with reduction depth 16. The [matrix pipeline][matrix] accepts one independent instruction per cycle with five cycles of latency. Each fidelity phase costs an instruction. | Divide 4,096 useful FLOPs by the number of phases. Dst dependencies, padding, dispatch and operand service can lower throughput. |
| Local compute | TT-Metal publishes [measured Blackhole L1 parameters][matmul] and [the recurrence that uses them][recurrence]. | For each HiFi4 row, divide the fourth field by the product of the first two. The marginal compute term is 65.70–66.98 cycles per 32 × 32 × 32 tile product across 15 shapes. The independent issue limit is 16 products of 8 × 16 × 16 times four phases, or 64 cycles. The pack and subblock terms are separate. |
| SRAM | [Blackhole L1][l1] has 1,536 KiB per worker. The [UMD constants][clock] agree. | Check the busiest worker, including firmware, scratch, resident weights, transient buffers and alignment. Summed free space cannot resolve a spill on a single worker. |
| DRAM and clock | [UMD][dram] lists eight banks with three NoC ports each. The [TT-Metal parameter set][clockmodel] uses 512 GB/s, 1.35 GHz and 64 NoC bytes per cycle, then applies efficiency factors. | Ports on one bank share bandwidth. For example, 48 bytes per bank per cycle across eight banks means 384 GB/s at an illustrative 1 GHz. Changing only the clock also changes the implied DRAM bandwidth. |
| Active workers | [TT-Metal's Galaxy matmul model][grid] assumes 120 workers. The raw Galaxy simulation can expose 130 for a single stage. | Use the actual launch grid and number of active chips. Machine size alone does not determine either. |

For a forward with 8.178368512 GFLOP of useful convolution and linear work
per image, a 130-worker stage at four phases and an illustrative 1 GHz
has a compute ceiling of 133.12 TFLOP/s, or 16,277 images/s. For eight
images the compute floor is 491.49 µs. This ignores the other operators.
Bound the *scheduled* program separately using emitted instructions,
traffic and per-operation worker counts. Compare cold forwards with cold
scores. For a resident session report initialization separately, check a
changed image order and count the remaining weight reads on every forward.

## What can move the bottleneck?

* **Transfer size and route.** TT-Metal's [empirical NoC table][table]
  separates transfer size, burst length and route. With the [unicast
  read test][reader] on Blackhole NoC1, 256 same-axis L1 reads of 512
  bytes take 9,136 cycles (14.35 bytes/cycle). At 4,096 bytes the same
  burst count takes 17,489 cycles (59.96 bytes/cycle). Derive the rate as
  total payload divided by the entire timed burst. Include issuance and
  the final barrier exactly once. A single endpoint rate cannot reproduce
  both regimes. Compare the same controller, API and timing window before
  assigning a discrepancy to a link.
* **Source and destination readiness.** [UNPACR][unpack] spends two
  cycles computing an uncompressed address. Active unpackers can compete
  for L1 ports. The [wait gate][gate] checks source ownership and
  instruction masks, and unpack may start before its target is available.
  A stalled matrix instruction can have several blockers. The order used
  to attribute a gap changes the reported shares.
* **Dispatch.** A Blackhole [TRISC][trisc] can fuse up to four adjacent
  pushes. The [first FIFO][fifo] accepts a group with at most 28 entries
  pending. The maximum dequeue rate is one instruction per cycle.
  Functional retries and polling iterations cannot directly predict the
  time spent waiting for issue.
* **Synchronization.** A [source readback][order] orders an L1 store
  before sending the value via NoC. The [broadcast erratum][broadcast]
  makes overlapping path reservations unsafe. Avoiding reservation
  requires a deadlock-free routing pattern. Confirm these conditions
  before timing a faster barrier.

## Independent checks on hardware

Time a warmed launch from the first controller entry through the last
worker completion. Record clock, precision, grid, input shape and bytes
moved. Measure one change at a time, including a control that preserves
the same firmware. Combine [controller cycle and instruction counters][pmc]
and scoped read, write and barrier waits with matrix busy, source valid,
unpack, pack and Dst counters. TT documents a [Blackhole example][waits]
where a thread spent 38% of its window waiting for data while both source
valid wait counters read zero. Capture a distribution across launches and
reserve other shapes for validating any fitted schedule costs.

TT-Metal's [ResNet-50 device targets][resnet] use BFLOAT8_B and LoFi.
Its [device metric][metric] sums kernel durations, and its [preprocessing][bn]
folds frozen normalization into convolutions. The [Blackhole mapping][shards]
also changes shard grids between stages. Match those choices and the
measurement window before comparing images per second.

[sim]: https://github.com/tenstorrent/ttsim/blob/v1.19.0/README.md#numerical-accuracy-timing-and-ordering
[shape]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/TensixCoprocessor/MVMUL.md#L3
[matrix]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/TensixCoprocessor/MatrixUnit.md#L29-L41
[l1]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/L1.md#L3-L5
[unpack]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/TensixCoprocessor/UNPACR_Regular.md#L1039-L1065
[gate]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/TensixCoprocessor/WaitGate.md#L3-L11
[trisc]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/BabyRISCV/README.md#L161-L211
[fifo]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/BabyRISCV/PushTensixInstruction.md#L15-L23
[order]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/TensixTile/BabyRISCV/MemoryOrdering.md#L164-L168
[broadcast]: https://github.com/tenstorrent/tt-isa-documentation/blob/e5cbe8a44f118238f23b9733ebe8aeaf9a9614ae/BlackholeA0/NoC/MemoryMap.md#L81
[dram]: https://github.com/tenstorrent/tt-umd/blob/9c451291c9808d1e1f77994649775faaee58f934/tt-umd/api/tt-umd/arch/blackhole_implementation.hpp#L96-L108
[clock]: https://github.com/tenstorrent/tt-umd/blob/9c451291c9808d1e1f77994649775faaee58f934/tt-umd/api/tt-umd/arch/blackhole_implementation.hpp#L273-L277
[matmul]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/ttnn/cpp/ttnn/operations/matmul/device/config/model/matmul_model_device_params.cpp#L12-L64
[recurrence]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/ttnn/cpp/ttnn/operations/matmul/device/config/model/matmul_model_features.cpp#L678-L699
[clockmodel]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/ttnn/cpp/ttnn/operations/matmul/device/config/model/matmul_model_device_params.cpp#L88-L96
[grid]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/ttnn/cpp/ttnn/operations/matmul/device/config/model/matmul_model_device_params.cpp#L136-L145
[table]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/tt_metal/impl/experimental/noc_estimator/latencies/noc_latencies.yaml#L139-L295
[reader]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/tests/tt_metal/tt_metal/data_movement/noc_estimator_tests/kernels/reader.cpp#L39-L79
[pmc]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/tt_metal/tt-llk/docs/performance_counters/riscv_pmc.md#L143-L159
[waits]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/tt_metal/tt-llk/docs/performance_counters/hardware_reference.md#L182-L188
[resnet]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/models/demos/vision/classification/resnet50/blackhole/tests/test_perf_device_resnet50.py#L14-L25
[metric]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/tools/tracy/process_model_log.py#L27-L48
[bn]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/models/demos/vision/classification/resnet50/ttnn_resnet/tt/custom_preprocessing.py#L22-L47
[shards]: https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resnet50.py#L829-L860
