# Estimating a warm ResNet-50 forward

Sonic estimates one 16-image forward on a single Blackhole with 120 workers.
It assumes the frozen weights already occupy SRAM. The timed interval includes
the BF16 image read, filtering, communication, pooling, residuals and final
BF16 output write. It excludes host work and the one-time weight upload.

The [C++ estimator](../../src/extensions/sonic/include/sonic/blackhole_folded_cost.hpp)
runs at compile time on the chosen schedule. It needs no simulator, trace or
Python model at inference. The existing `estimated_cycles` field describes a
full launch including initialization and remains the search score. The
selected schedule has a separate accounting of NoC deliveries below.

## Reading a plan

The following example uses `run` returned by `mosaic.compile`. The warm fields
appear only on a validated `bfp8_b_folded` ResNet-50 graph with two eight-image
tiles, HiFi2 convolutions and the calibrated compute, memory and firmware rates.
If the fields are absent, no warm prediction is available.

```python
p = run.plan["performance"]
assert p["warm_calibration"] == "folded_b16_sim_v4"
cycles = p["warm_pipeline_estimated_cycles"]
ops = p["operations"]
assert sum(op["warm_pipeline_estimated_cycles"] for op in ops) == cycles
print("ms at 1 GHz", cycles / 1e6)
print("images/s at 1 GHz", 16e9 / cycles)
for op in sorted(ops, key=lambda op: -op["warm_pipeline_estimated_cycles"])[:5]:
    print(op["index"], op["warm_pipeline_estimated_cycles"])
```

These are estimates against a private cycle-approximate simulator, version 4.
A 1 GHz conversion is illustrative. Neither the calibration nor a stock TTSim
run establishes throughput on a physical Blackhole. See the
[hardware cross-checks](validation.md) for assumptions that affect timing.

## Counting NoC deliveries

For the selected folded schedule, a NoC byte is one byte of payload
delivered to one destination. This includes local endpoint copies, DRAM
traffic, barrier messages and each recipient of a multicast. Headers,
acknowledgments and route hops are excluded. Payload volume alone does
not establish the busiest physical link or its utilization.

The compiler counts the transfers after selecting the worker teams and
activation layout. A packed 8×16 chunk occupies 144 bytes. A 3×3 reader
expands it locally to BF16, assembles the padded rows and fetches the
actual window spans. An ordinary 1×1 projection reads the packed chunk
once per team, even when two output blocks share it. A local residual
add has no operand traffic. It can still fetch the next filter and send
barrier messages.

| Field | Interval |
| --- | --- |
| `prepare_noc_bytes` | One persistent input upload and its grid barrier |
| `warm_noc_bytes` | One forward with the persistent inputs in SRAM |
| `warm_noc0_bytes`, `warm_noc1_bytes` | Warm payload by NoC, including local endpoint reads |
| `warm_noc1_injected_bytes` | NoC1 payload before multicast fanout |
| `warm_noc1_multicast_bytes` | NoC1 payload delivered to multicast receivers |
| `noc_bytes` | One cold launch, including both intervals |
| `forward_noc_bytes` | Warm for a resident session, cold for a standalone launch |

Each field is available on the graph and each operation. Preload bytes
are assigned to each tensor's consumer, with the initial barrier assigned
to the stem. A prefetch counts against the operation issuing it.
A grouped filter splits the seed and peer reads across the producer and
consumer. For a column multicast, the producer issues the original
filter read and all multicast packets. Each sender first reads one copy,
then injects one copy for all its receiving peers. Only delivered bytes
contribute to the endpoint bounds. The fused classifier row includes
the final bias and logits.
The `warm_noc` breakdown separates DRAM, filter and bias reads, activation
reads, halo assembly and sampling, spatial gathers, SRAM output writes
and grid synchronization. Sample a complete barrier, including its
release multicast, when comparing a trace to these values.

```python
p = run.plan["performance"]
ops = p["operations"]
assert p["noc_bytes"] == p["prepare_noc_bytes"] + p["warm_noc_bytes"]
assert p["warm_noc_bytes"] == sum(op["warm_noc_bytes"] for op in ops)
assert p["warm_noc_bytes"] == sum(p["warm_noc"].values())
peak = p["forward_issue_roofline"]
rate = peak["cores"] * p["rates"]["noc_bytes_per_cycle"]
assert peak["noc_cycles"] == (p["forward_noc_bytes"] + rate - 1) // rate
assert p["warm_noc_bytes"] == p["warm_noc0_bytes"] + p["warm_noc1_bytes"]
assert peak["independent_noc_cycles"] == max(peak["noc0_cycles"], peak["noc1_cycles"])
```

The original `search_noc_bytes`, `busiest_noc_bytes` and top-level
`noc_cycles` belong to the generic score used before the final folded
schedule is known. The `issue_roofline` and `forward_issue_roofline`
use the final deliveries. Both are optimistic bounds at the configured
endpoint bandwidth. The shared bound `noc_cycles` budgets 32 bytes per
worker per cycle by default across both networks. The independent bound
gives each NoC its own endpoint budget and takes the slower one. All
preparation bytes use NoC0. Both bounds ignore individual route
congestion and synchronization.

### Reproducing the reconciliation

At `16044f6`, the generic search counted 3,952,417,820 bytes for a
cold launch. Subtracting the 29,089,856 persistent input bytes left
3,923,327,964 bytes. That quantity priced the generic work before folded
packing, private replicas, halo reuse and local residuals. The emitted
program actually delivered 1,445,302,184 warm bytes. Applying the new
transfer accounting to that same schedule yielded exactly the latter
number. At 32 bytes per cycle on each of 120 workers, the corresponding
endpoint floor falls from 1,021.7 to 376.4 µs at 1 GHz. Changing the
accounting saves no execution time.

For the paired schedule with direct residual storage, validation sampled
the simulator's per-worker counters at every grid release. A snapshot
taken before the root's four-byte multicast excludes 476 bytes. Include
that final release once at the interval boundary. The following byte
counts matched on every one of 72 timed operation intervals. The
controller exit has no further transfers.

| Phase | NoC0 | NoC1 | Total payload |
| --- | ---: | ---: | ---: |
| Prepare | 29,090,424 | 0 | 29,090,424 |
| Warm forward | 650,400,088 | 538,951,680 | 1,189,351,768 |
| Cold launch | 679,490,512 | 538,951,680 | 1,218,442,192 |

Column multicast changed where filter copies are made. NoC1 injected
260,702,208 bytes instead of 538,951,680. Of the new total, 42,614,784
multicast bytes reached 320,864,256 bytes of receiver storage. Including
the 218,087,424 other bytes, delivery remained 538,951,680 bytes.
These counters describe payload. They do not measure bytes per hop.

The direct halo writes removed 34,335,616 bytes including 16 barriers.
Local shortcut sampling saved another 5,942,272 bytes. The two local
stages send 3,608,576 and 1,803,264 bytes. Complete chunks occupy 144
bytes. Fragments send 17 bytes per pixel per 16-channel panel. The
compiler charges the halo bytes to the producing 1×1 convolution.
Direct row placement saves another 35,402,880 bytes by removing
six spatial gathers and duplicating the shared rows at their owners.
Each of four 156,672-byte filters moves 16,920,576 NoC1 bytes from
the consumer to the producer interval. Its delivery total is unchanged.
The shared and independent warm NoC floors are 309.728 and 169.376 µs.
The matrix issue floor is 543.896 µs from 65,267,456 MVMUL instructions
across 120 workers. Summing the busiest worker's matrix instructions in
each operation raises the lower bound to 597.067 µs. A throughput of
20,000 images/s would require 800 µs per batch of 16, leaving only
202.933 µs beyond that bound for all other exposed work. Traffic
concentrated on a particular route can still delay a kernel.

## Held-out schedule

The grouped prefetch, revised reductions, one-wave stem and shared classifier
were outside the original fit. For this schedule the compiler predicted
2,299,153 warm cycles. The reference v4 observer estimated 2,280,767 cycles,
a signed error of +0.81%. Operation WAPE was 4.86%. The total includes
the final controller exit. The per-operation comparison excludes this tail.
These results test transfer to a new schedule on the same model and grid.

## Calibration data

Both training runs used the same batch, checkpoint and simulator build. We
timed each forward after preparation and assigned successive barrier intervals
to the operations in that build's compiled plan. We summed all phases of an
operation, including exposed filter preparation. The input to the estimator
is the schedule itself. Operation indices only join a trace to its own plan.

| Training schedule | Simulator cycles | Estimated cycles | Total error | Operation WAPE |
| --- | ---: | ---: | ---: | ---: |
| Paired tiles, `b8b7657` | 2,522,797 | 2,498,570 | −0.96% | 5.14% |
| Revised channel teams, `1d74a4e` | 2,430,428 | 2,448,766 | +0.75% | 4.21% |

Total error is the signed difference divided by simulator cycles. Operation
WAPE is the sum of absolute operation errors divided by the sum of simulated
operation cycles. This metric shows the errors that cancel out in the total.
Each simulator total includes a 92-cycle controller tail outside the operation
intervals. Both schedules contributed to the fit and share many tensor shapes.
The table measures fit quality. It cannot establish accuracy on other schedules.

## Computing the estimate

The 52 post-stem convolutions per training run give 104 samples, including
repeated shapes. Let `M` be the busiest worker's tile MMA count and `D` the
number of 16-channel reductions including all taps. We subtracted the HiFi2
issue floor `2 M` from each sample and fit the remaining cycles by nonnegative
least squares, with one row per sample and no intercept. The following table
gives the rounded terms added to that floor. A chunk is eight pixels by sixteen
channels. The coefficients include overlap with computation and transfers.

| Applicable work | Term in cycles |
| --- | ---: |
| Output chunks `O = M / D` | 18.5 O |
| BF16 partials per output `U`, zero for a single packed reduction | 3.5 O U |
| Planar BF16 source after pooling | 19 O |
| Shared pointwise input chunks `I` when multiple teams read them | 26 I |
| Stride-two pointwise source chunks per worker `A` | 9,900 + 10 A |
| Spatial input expansion | 31 A |
| Spatial gather at stride `s` | (89 + 21 s²) I |
| Spatial panels on the busiest worker `P` | 512 P |
| Grouped filter replica of `R` bytes | 14,200 + 1.5 R / 32 |

For a team of width `w`, the number of strips is `O / (w / 16)`.
Multiplying strips by input channels divided by sixteen gives `I`.
`A` counts the whole source tensor divided by 128 elements and 120 workers,
rounded down. Each wave partitions its strips into panels of at most eight
strips and visits each output block. The fit also included a term for the
number of waves alone, whose fitted coefficient was zero.

Two convolution schedule changes have separate adjustments.

* A grouped filter can fetch disjoint ranges while the previous kernel runs.
  We remove the exposed seed interval only when the alternating SRAM bank
  accepts the prefetch. Training traces show 2,037–2,431 cycles per such
  interval. The estimate charges 1,910 setup cycles plus 128 per 4 KiB stripe
  on the busiest reader. The exchange with peers remains in the estimate.
* A paired experiment on the first training schedule changed only the
  reduction loop for 3×3 convolutions with up to 256 input channels. Switching
  from a 32-channel to a 16-channel step saved 83,164 cycles over 103,536
  critical-path MMAs. We subtract 0.8 cycles per MMA when that step is selected
  and retain the HiFi2 issue floor.

The stem uses its scheduled wave count and maximum rows per worker. It
charges the BF16 input at 48 bytes per bank per cycle across eight banks,
10,240 cycles per wave and eight cycles per peak tile MMA. Pooling adds
1,000 cycles per wave and 4,800 per row pair. For each residual, we charge
the longer of the local add and the concurrent filter transfer. The add costs
680 cycles plus 13 per local chunk, rounded to eight-chunk SRAM stripes.
The transfer costs 500 cycles plus the replica size divided by 17 bytes per
cycle for up to four teams or 22 for more teams. Spatial mean costs 44 cycles
per peak tile MMA reported by the planner.

The training schedules loaded a separate classifier panel per image group
at an effective cost of 100 cycles per peak tile MMA. Of 25,577 cycles on
the critical worker, the simulator attributed 13,605 to NoC waits. We use
47 cycles per peak tile MMA for the remaining work. To estimate the wait,
take the larger of the busiest reader and mean owner's byte counts, divide
by 32 bytes per cycle, then add 340 cycles per serialized output completion.
That last term comes from the training wait after 63 readers took a 4 KiB
page from one endpoint, leaving 16 serial row writes. With the shared
classifier, the busiest reader takes one BF16 weight panel, one bias vector
and both groups of BFP8_B means. Each owner serves eight 144-byte tiles per
reader, and only two write completions remain.

The estimates use rounded effective rates from this workload. They cannot
resolve changes to individual instruction sequences, contention patterns,
or synchronization that leave the modeled features unchanged. Compare new
schedules with a fresh trace before treating a predicted gain as observed.

## Pipeline timing estimate

The same calibrated graph also exposes `warm_pipeline_estimated_cycles` on
the whole plan and each operation. This estimate follows an optional v4
observer profile called `tt-npe-pipeline`. It tracks circular buffer handoffs,
repeated polling and DRAM requests that arrive out of order. See
[the hardware checks](validation.md#pipeline-timing) for its limitations.
The original `warm_estimated_cycles` and the launch score are unchanged.

```python
p = run.plan["performance"]
cycles = p["warm_pipeline_estimated_cycles"]
assert sum(op["warm_pipeline_estimated_cycles"] for op in p["operations"]) == cycles
print("ms at 1 GHz", cycles / 1e6)
```

For the original pipeline fit we reran two training binaries and a
third schedule with the same observer. We verified the same logits, instruction counts and byte totals.
We matched operations by execution order and shape, since equivalent builds
can assign different graph indices. Each forward covers 16 images, with
the weights already resident on one Blackhole. The last column excludes
the final 395 cycles after the classifier, as in the original model.

| Schedule | Simulator cycles | Compiler cycles | Total error | Operation WAPE |
| --- | ---: | ---: | ---: | ---: |
| Training, `b8b7657` | 2,062,903 | 2,045,058 | −0.87% | 3.77% |
| Training, `1d74a4e` | 2,004,308 | 2,010,304 | +0.30% | 3.48% |
| Check, `ebc731b` | 1,859,096 | 1,856,157 | −0.16% | 4.94% |

The original pipeline convolution fit used the same 104 training samples and nonnegative
least squares as above. The HiFi2 floor and the single-face reduction
adjustment stay fixed. The following rounded terms replace the original
terms. The fitted panel coefficient was zero.

| Applicable work | Term in cycles |
| --- | ---: |
| Each wave | 1,825 |
| Output chunks and partials | (13.5 + 0.075 U) O |
| Planar BF16 source | 11 O |
| Shared pointwise input | 14 I |
| Stride-two pointwise source | 7,050 + 14 A |
| Spatial expansion and gather | 22 A + (83 + 12 s²) I |
| Grouped replica | 8,700 + R / 32 |
| Overlapped grouped seed | Subtract 2,070 plus 68 per 4 KiB stripe |

The seed term follows the observed 2,133–2,363 cycle preload intervals.
The stem charges the input at 40 bytes per bank per cycle, 11,700 cycles
per wave and six per peak tile MMA. Pooling adds 2,700 per wave and 4,300
per row pair. Residuals use the larger of 1,000 plus 11 per chunk and
the concurrent transfer time, estimated at 3,000 plus bytes divided by
48 for up to four teams or 80 for more. These are effective rates that
include overlap. The spatial mean costs 68 cycles per peak tile MMA.
The old classifier cost 79 per peak tile MMA in the training traces.
For that shared classifier, the model keeps the local work and
completion terms above and rounds the network rate to 61 bytes per cycle.

The small forward error includes cancellation across layers. The model
does not establish accuracy for other batch sizes, models, grids or clocks.


### Refit for the paired schedule

The original fit overestimated the updated firmware by 16.75%. In
particular it charged for 3×3 gathers and residual packing that now
overlap. We refit only the pipeline estimate. This changes the reported
prediction without changing the scheduler, observer, clock or firmware.

Training used 52 convolution intervals from a warm batch of 16 with
paired output blocks, four shortcut readers and both NoCs. We fixed
the coefficient of the busiest worker's HiFi2 tile products at two
cycles per product, then fit the remaining terms with nonnegative least
squares. The implementation rounds the rates. With the notation from the
earlier calibration, the new terms above the issue cost are as follows.

| Work | Additional cycles |
| --- | ---: |
| Launch and output | 3,700 per wave plus (11 + 5 U) O |
| Planar BF16 input | 3 O |
| Grouped replica | 4,000 plus 68 per 4 KiB seed stripe |
| Prefetched grouped seed | Subtract 2,070 plus 68 per seed stripe |
| Shared 1×1 input | 8 I |
| Stride-two 1×1 | 24 A |
| Spatial expansion and gather | 16 A + (19 + 15 s²) I |
| Two-face 3×3 dispatch | 0.4 per peak tile product |

Residuals use the physical peak chunk count, including the uneven
six- and seven-block partitions. The estimate takes the larger of
1,000 plus seven cycles per chunk and the next replica's 2,500 cycles
plus one cycle per 80 bytes when a direct prefetch is present. The stem
charges 10,500 setup cycles, five per peak tile product and the same
image read as before. Pooling charges 2,500 plus 2,800 per row pair.
The classifier charges 33 cycles per peak tile product with the same
transfer and completion terms as before.

The resulting estimate is 1,529,345 cycles. The calibration run took
1,525,939 cycles. The signed total error was +0.22% and operation WAPE
was 5.78%. These are in-sample errors on a single model and grid.
Adding the [Blackhole scalar-to-configuration wait](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/ScalarUnit.md)
to the residual loop left the compiler estimate unchanged. Both batches
of the revised firmware took 1,529,024 cycles. Total error was +0.02%
and operation WAPE was 5.92%. This checks a small instruction change
on the same graph. A different model, grid or clock needs separate
validation.

### Follow-up on the paired schedule

The update overlaps signed packing with the second half of the
reduction, changes the stride-one 512-channel spatial order and
reduces dispatch during halo preparation and pointwise projections.
Before changing dispatch or enabling column multicast, we timed this
intermediate schedule at 1,477,814 cycles. It supplied the 52 stream
intervals for the updated nonnegative fit. The matrix issue rate,
classifier, stem, pool and residual terms stayed fixed. The current
rounded costs replace the corresponding rows of the earlier fit.

| Work | Additional cycles |
| --- | ---: |
| Launch and output | 4,500 per wave plus (8 + 13 U / 3) O |
| Grouped replica | 2,070 + 68 per seed stripe + 920 + replica bytes / 64 |
| Stride-two 1×1 | 19 A |
| Spatial expansion and gather | 10 A + (3 + 18 s²) I |
| Two-face 3×3 dispatch | 0.56 per peak tile product |

The fit retains the grouped-replica term as a proxy for the exposed
peer cost. It cannot predict how much column multicast saves. The
compiler reports multicast injection and delivery independently.
For the subsequent schedule with inlined block dispatch and column
multicast, the compiler estimated 1,473,389 cycles. Both batches took
1,437,865 cycles. The signed error was
+2.47% and the operation WAPE was 6.70%. Replaying the same binary
with a second pair of NoC counters matched the original run across
all 96 snapshots, including every worker's timing counters.

Enabling column multicast on selected filters saved 17.578 µs over
the same dispatch loop with individual and grouped reads. Source injection fell by 51.6% on NoC1. The
throughput gain was only 1.2%, since many reads already overlapped
with computation.

### Padded spatial inputs and local sampling

An isolated run of the direct halo schedule measured the change in
exposed time at 16 producer and consumer pairs. The rounded linear
fit adds 1,050 + 10 A cycles to the producer and removes 3,080 + 11 A
cycles from the consumer, bounded by its matrix issue floor. Here A
counts the intermediate 8×16 chunks per worker. The local shortcut
uses 1,700 + 9 A cycles in place of 19 A, with A counting the original
input chunks per worker. The two isolated sampling intervals took
9.237 and 5.533 µs. Other layouts retain the gather term.

A separate run split bias addition and final packing on the earlier
schedule. Across the 36 kernels that keep this path, it saved 20,853
cycles for 9,564 peak output chunks. The pipeline model subtracts two
cycles per output chunk for this path. Halo producers retain the
original pack cost.

The fit did not use the combined firmware’s timings. It predicted 1,410,659 cycles
versus 1,365,437 in both simulated batches, a signed error of
+3.31% and operation WAPE of 7.21%. The independent NoC replay
matched all 80 snapshots on all 120 workers. The 79 barrier intervals
cover 72 operations. The final snapshot covers the controller exit.

### Direct rows and earlier filter transfers

The compiler retained the previous timing coefficients. It still
charges for gathering stripes locally and does not predict the extra
overlap from sending the filter slices early. Delivery counts use the
actual schedule. The compiler estimated 1,410,659 cycles. Both simulated
batches took 1,354,698 cycles, a signed prediction error of +4.13% with
operation WAPE of 8.58%. The separate NoC replay again agreed on all
80 snapshots.

| Intervals with no MVMUL | Time at 1 GHz (µs) |
| --- | ---: |
| Stem setup | 17.916 |
| Max pooling | 24.927 |
| Initial replica | 2.126 |
| Sampling shortcut inputs | 22.212 |
| Residual additions and prefetch | 77.489 |
| Controller exit | 0.393 |
| Total | 145.063 |

The old schedule exposed 78.240 µs in separate window preparation
intervals. Some of this work now overlaps the producer. The remainder
falls inside its matrix interval. Holding the intervals without MVMUL
fixed, the sum of their time and the busiest workers’ matrix floors is
597.067 + 145.063 = 742.130 µs. This leaves 57.870 µs of
the 800 µs budget for the remaining work in matrix intervals.
That work currently takes 612.568 µs. The calculation assumes
the same partition and barriers. It does not show that the issue
floor is attainable.

The timing profile may undercount some waits. It checks both operand
ready times on MVMUL, while [ELWADD](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/ELWADD.md)
also needs both source banks. It also approximates some
[scalar unit](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/ScalarUnit.md)
latencies as a single cycle. Neither limitation was adjusted for
these comparisons. The result is a simulation at the assumed clock.
