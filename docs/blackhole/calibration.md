# Estimating a warm ResNet-50 forward

Sonic estimates one 16-image forward on a single Blackhole with 120 workers.
It assumes the frozen weights already occupy SRAM. The timed interval includes
the BF16 image read, filtering, communication, pooling, residuals and final
BF16 output write. It excludes host work and the one-time weight upload.

The [C++ estimator](../../src/extensions/sonic/include/sonic/blackhole_folded_cost.hpp)
runs at compile time on the chosen schedule. It needs no simulator, trace or
Python model at inference. The existing `estimated_cycles` field describes a
full launch including initialization and remains the search score. Roofline
bounds and traffic counters keep their original meanings.

## Reading a plan

The following example uses `run` returned by `mosaic.compile`. The warm fields
appear only on a validated `bfp8_b_folded` ResNet-50 graph with two eight-image
tiles, HiFi2 convolutions and the calibrated compute, memory and firmware rates.
If the fields are absent, no warm prediction is available.

```python
p = run.plan["performance"]
assert p["warm_calibration"] == "folded_b16_sim_v4"
cycles = p["warm_estimated_cycles"]
ops = p["operations"]
assert sum(op["warm_estimated_cycles"] for op in ops) == cycles
print("ms at 1 GHz", cycles / 1e6)
print("images/s at 1 GHz", 16e9 / cycles)
for op in sorted(ops, key=lambda op: -op["warm_estimated_cycles"])[:5]:
    print(op["index"], op["warm_estimated_cycles"])
```

These are estimates against a private cycle-approximate simulator, version 4.
A 1 GHz conversion is illustrative. Neither the calibration nor a stock TTSim
run establishes throughput on a physical Blackhole. See the
[hardware cross-checks](validation.md) for assumptions that affect timing.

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

We reran the two training binaries and the current binary with the new
observer. We verified the same logits, instruction counts and byte totals.
We matched operations by execution order and shape, since equivalent builds
can assign different graph indices. Each forward covers 16 images, with
the weights already resident on one Blackhole. The last column excludes
the final 395 cycles after the classifier, as in the original model.

| Schedule | Simulator cycles | Compiler cycles | Total error | Operation WAPE |
| --- | ---: | ---: | ---: | ---: |
| Training, `b8b7657` | 2,062,903 | 2,045,058 | −0.87% | 3.77% |
| Training, `1d74a4e` | 2,004,308 | 2,010,304 | +0.30% | 3.48% |
| Check, `ebc731b` | 1,859,096 | 1,856,157 | −0.16% | 4.94% |

The convolution fit uses the same 104 training samples and nonnegative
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
For the current shared classifier, the model keeps the local work and
completion terms above and rounds the network rate to 61 bytes per cycle.

The small forward error includes cancellation across layers. The model
does not establish accuracy for other batch sizes, models, grids or clocks.
