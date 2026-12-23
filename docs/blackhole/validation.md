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

## Checking the simulator against Tenstorrent data

Tenstorrent [distinguishes four environments][umd-sim]. TTSim is the
public functional reference. Tenstorrent also describes craq-sim, VCS
RTL simulation and ZeBu emulation. [TT-NPE][npe] estimates on-chip
network performance. It does not time a complete Tensix program.

The original v4 observer is the reference for the [warm compiler
calibration](calibration.md). We also replayed benchmarks using a second
profile with [Blackhole network parameters][npe-bh], separate endpoint
service on each NoC, and format-dependent pack and unpack times. Nominal
data times for a 32×32 tile are 16 cycles for BF16 unpack, 8 for BFP8_B
unpack and 16 for 16-bit Dst reads during pack. [TT's isolated unpack
measurements][unpack-perf] give 16 and 8.9 cycles without BFP8_B address
updates. Including address updates brought BFP8_B to 15.4 cycles. The
observer charges executed setup instructions separately. It still
approximates contention, transfer dependencies and controller polling.

### One GEMM shape on P300

[TT's hardware sweep B][p300] reports the mean firmware span across
eight iterations at 1.35 GHz. The simulated TTNN v0.84.0 operation used
2048×2048 inputs, an 8×8 multicast grid, 8×8 output tiles per worker,
four K tiles per block and 2×2 output subblocks. Both inputs and the
output use the indicated dtype. We assumed DRAM placement, non-transposed
multicast, 16-bit Dst, no packer L1 accumulation and approximation off.
TT did not publish every kernel option. We observed one synchronized
warm operation with slow dispatch, excluding uploads and output readback.

| HiFi2 matmul | Hardware cycles | Original v4 | Error | Revised profile | Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 268,028 | 411,787 | +53.6% | 365,541 | +36.4% |
| BFP8_B | 217,953 | 342,144 | +57.0% | 322,382 | +47.9% |

Each warm execution issued 8,388,608 MVMULs, exactly 131,072 on each
of 64 workers. Both profiles agreed on the input and output DRAM
volumes and exceeded 0.998 correlation with PyTorch. The revised profile
reduced mean absolute percentage error from 55.3% to 42.1%. Counting
only the last matrix operation would miss the final transfers and
controller waits.

A one-point correction illustrates the risk of extrapolating. Multiplying
the BFP8_B estimate by the measured-to-simulated ratio for BF16 leaves
+2.2% error on v4 and +8.5% on the revised profile. The correction
depends on both shape and format. All ResNet timings use raw estimates.

### LoFi ResNet-50 on one Blackhole

The [TT-Metal v0.84.0 device targets][resnet-ci] use BFP8_B with LoFi
and report device kernel samples per second. We replayed the pretrained
TTNN graph with the same precision at two batch sizes. We used the same
1.35 GHz assumption for both profiles and kept the forward boundary
fixed, from the first device operation to synchronization after the last.
Neither profile includes compilation, input upload or output download.

| Batch | Target images/s | Original v4 images/s | Time error | Revised images/s | Time error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 11,864 | 9,625 | +23.3% | 12,329 | -3.8% |
| 32 | 14,958 | 10,422 | +43.5% | 14,080 | +6.2% |

Time error compares predicted batch time to batch size divided by target
throughput. If we scaled the revised estimate to match batch 16 exactly,
the batch-32 time error would be +10.4%. The targets cover device kernel
time while the simulator includes controller activity across the whole
forward. These checks cannot establish hardware accuracy for a different
fidelity or for Sonic firmware.

### Sensitivity of the HiFi2 comparison

On the same batch of 16, changing the observer to the revised profile gave
1,859,123 warm cycles for Sonic and 2,281,678 for TTNN v0.84.0. At the
1 GHz conversion used for the [original comparison](README.md#comparing-accuracy)
these correspond to 8,606 and 7,012 images/s.

To isolate the effect of the scheduler, we replayed the previous Sonic
firmware (`1d74a4e`) with the revised observer. It took 2,004,710 cycles.
Sonic throughput rose 7.8% under the revised profile and 6.6% under v4.
Changing profiles preserved each implementation's logits, MVMUL counts
and DRAM and NoC traffic. Neither timing profile has been verified on
a board running the compiled Sonic program.

### Pipeline timing

We tested a third observer profile with three changes.

* Producer and consumer counters track when circular buffer data becomes
  available. Repeating a polling loop in the functional simulator does
  not establish how many cycles the loop would take on a board.
* When a tracked producer advances, the model charges its actual modeled
  availability time. It removes duplicate issue cycles for repeated
  polling iterations with unchanged register state and no side effects.
* An independent DRAM request can use an idle interval before a later
  reservation. Conflicting accesses remain ordered. [P300 endpoint
  measurements][dram-probe] inform the per-port read admission interval
  of 17 cycles. The model retains TT-NPE’s sustained 40 bytes per cycle
  per channel.

For the same two warm P300 cases the interval after the simulated matrix
unit finishes gets much shorter. The last matrix instruction itself moves
later because it now depends on buffer availability. The hardware reference
gives the full firmware span only. We cannot validate its internal split.

| HiFi2 matmul | Hardware cycles | Previous profile | Pipeline | Pipeline error | Pipeline cycles after matrix |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 268,028 | 365,541 | 236,960 | −11.59% | 2,578 |
| BFP8_B | 217,953 | 322,382 | 220,295 | +1.07% | 1,571 |

We then checked 14 additional P300 cases. The first eight are 2048³
GEMMs from [sweeps A, B and C][p300]. They vary subblock shape, precision
or fidelity. The other six use 32 rows and K×N of 4096×4096, 4096×14336
and 8192×8192 with BF16 or BFP8_B weights. Their [reference][dram-probe]
uses the median of seven host timings, each covering 50 calls. The
simulator measures one synchronized warm device operation. This difference
can matter for small workloads. All errors below are absolute percentages
of reference time. Each case has equal weight.

| Cases | Previous mean error | Pipeline mean error | Pipeline within 10% |
| --- | ---: | ---: | ---: |
| Eight square GEMMs | 46.52% | 9.58% | 6/8 |
| Six memory-heavy GEMMs | 5.67% | 9.30% | 5/6 |
| All 14 | 29.01% | 9.46% | 11/14 |

The largest misses were underestimates of 33.88% for LoFi 2048³ and
33.02% for 32×4096 by 4096×4096 with BFP8_B weights. A 1×1 subblock
underestimated time by 18.06%. Three separate BFP4_B memory tests
underestimated time by 20–32%. We kept the profile optional. It can
underestimate contention and does not reproduce dispatch overhead.

For the [same HiFi2 ResNet-50 comparison](README.md#comparing-accuracy),
Sonic took 1,859,096 and TTNN took 2,035,383 simulated cycles. At 1 GHz,
that is 8,606 and 7,861 images/s, a 9.5% throughput advantage for Sonic.
Sonic keeps the weights in SRAM and moves the images and logits through
DRAM. TTNN keeps the input and output in SRAM and loads the weights.
The separate TTNN LoFi batch-16 check took 1,594,281 cycles, 12.4% below
the CI target time at an assumed 1.35 GHz. These numbers are estimates.
No physical board ran the generated Sonic firmware.

[dram-probe]: https://github.com/tenstorrent/tt-metal/issues/55898

[resnet-ci]: https://github.com/tenstorrent/tt-metal/blob/c40b7c5b1500895aee617f38621179d2c3d513e4/models/demos/vision/classification/resnet50/blackhole/tests/test_perf_device_resnet50.py#L17-L22

[umd-sim]: https://github.com/tenstorrent/tt-umd/issues/3643
[npe]: https://github.com/tenstorrent/tt-npe
[npe-bh]: https://github.com/tenstorrent/tt-npe/blob/df6b7e744f9bced39d713d6c758c051f11c09a65/tt_npe/cpp/include/device_models/blackhole.hpp#L408-L490
[unpack-perf]: https://github.com/tenstorrent/tt-metal/issues/58712
[p300]: https://github.com/tenstorrent/tt-metal/issues/57806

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
