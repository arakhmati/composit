# Blackhole simulation

Run these examples from the repository root on Linux x86-64. Start with the
[Sonic GEMM setup](../../README.md#run-a-gemm-on-simulated-blackhole).
For graphs and the V4 decoder, install a RISC-V GNU C++26 cross-compiler
such as `g++-14-riscv64-linux-gnu` alongside the host compiler and RISC-V
binutils. PyTorch supplies the numerical references for the tests.

Sonic runs on stock [TTSim v1.19.0](https://github.com/tenstorrent/ttsim/releases/tag/v1.19.0).
Its [timing contract](https://github.com/tenstorrent/ttsim/blob/v1.19.0/README.md#numerical-accuracy-timing-and-ordering)
rules out hardware throughput and latency estimates. The counters below
measure work and data movement.

* [Follow a Composit graph to Tensix assembly](composit-to-tt.html). Download and open the HTML locally to explore the core heatmap and the Galaxy route.
* [Run FlashAttention](#compile-and-run-flashattention) and [inspect the compiled plan](#work-distribution-and-memory).
* [Read core and link counters](#profile-sonic-on-stock-ttsim).
* [Check the performance model against Tenstorrent hardware documentation and measurements](validation.md).
* [Run DeepSeek-V4-Pro layer zero](#deepseek-v4-pro-layer-zero-on-four-chips) with [mixed prefill and decode](#prefill-and-decode).
* [Connect two simulated Galaxies](#two-blackhole-galaxies-with-simulated-ethernet).

## Stock simulators

| Sonic target | Chips | Tensix cores per chip | Simulator library variable |
| --- | ---: | ---: | --- |
| `blackhole` | 1 | 120 | `TT_METAL_SIMULATOR` |
| `quietbox` | 4 | 120 | `COMPOSIT_BLACKHOLE_X4_SIMULATOR` |
| `galaxy` | 32 | 130 | `COMPOSIT_BLACKHOLE_X32_SIMULATOR` |

The [V4 decoder](#deepseek-v4-pro-layer-zero-on-four-chips) needs four chips
even with `target="blackhole"`. To add either multi-chip library, run its
group of commands in the same shell.

```bash
mkdir -p build/ttsim
export COMPOSIT_BLACKHOLE_X4_SIMULATOR="$PWD/build/ttsim/libttsim_bh_x4.so"
curl -fL https://github.com/tenstorrent/ttsim/releases/download/v1.19.0/libttsim_bh_x4.so -o "$COMPOSIT_BLACKHOLE_X4_SIMULATOR"
echo "59d022949422205f8aeb4d8cb68904c8f27ac3f0fd4502d58065fc70c9347b0d  $COMPOSIT_BLACKHOLE_X4_SIMULATOR" | sha256sum -c -

export COMPOSIT_BLACKHOLE_X32_SIMULATOR="$PWD/build/ttsim/libttsim_bh_x32.so"
curl -fL https://github.com/tenstorrent/ttsim/releases/download/v1.19.0/libttsim_bh_x32.so -o "$COMPOSIT_BLACKHOLE_X32_SIMULATOR"
echo "1ae37d3d93eaf2ce1cbb1c52eb656f75568384891737ca30e763a3f014972893  $COMPOSIT_BLACKHOLE_X32_SIMULATOR" | sha256sum -c -
```

## Compile and run FlashAttention

```python
import json
from pathlib import Path

import numpy as np
import composit as cnp
import mosaic

rng = np.random.default_rng(34)
q, k, v, bias = [
    cnp.asarray(rng.standard_normal(shape, dtype=np.float32))
    for shape in [(2, 3, 19, 21), (2, 1, 37, 21), (2, 1, 37, 29), (2, 1, 1, 37)]
]
attention = cnp.nn.scaled_dot_product_attention(
    q, k, v, attn_mask=bias, is_causal=True, scale=0.25
)
run = mosaic.compile(
    attention, backend="sonic", target="blackhole", output_path="build/blackhole"
)
print(run.assembly_path, run.plan["cores_per_stage"])
assert "flash_attention" in run.plan["methods"]

path = Path("flash.json")
output = run(profile_path=path)
(phase,) = json.loads(path.read_text())["phases"]
print(output.shape, phase["scheduled_cores"], phase["totals"]["mma"])
```

This example broadcasts one key/value head over three query heads in
each of two batches. Each worker owns a strip of up to eight queries.
The output shape is `(2, 3, 19, 29)`. Stock TTSim reports 18 scheduled
cores, 24,676 bytes read from DRAM and 13,224 bytes written, exactly the
size of the result. Both head widths and both sequence lengths have tails.

The [FlashAttention kernel](../../src/extensions/sonic/include/sonic/blackhole_flash.hpp)
streams 16 keys at a time. Tensix computes both `Q @ K.T` and the product
of the unnormalized weights with `V`. The BRISC control processor applies
the scale, broadcastable additive mask and optional causal mask.
With upper-left causal alignment, query row `i` sees keys `0` through `i`
up to the key length. The three query strips visit 1, 1 and 2 key blocks
respectively. Each pair of strips needs two tile MMAs for 21 query channels
and two for 29 value channels. Across six heads this gives **96 tile MMAs**.
Disabling causality visits all nine pairs per head, for **216 tile MMAs**.

For each query, [online softmax](../../src/extensions/sonic/include/sonic/blackhole_online.hpp)
keeps a running maximum, sum of exponentials and weighted value sum. When
the maximum increases, it rescales both sums by `exp(old_max - new_max)`
before adding the new block. Masked entries with score `-inf` add zero
mass. The kernel divides the weighted sum by the mass once, at the end.
Only one 8×16 score tile lives in L1 per worker. The attention scratch
size depends on the head widths and stays constant as sequences grow.

Sonic also recognizes the equivalent chain of matrix products, optional
scale and masks, and last-axis softmax. Requesting scores or probabilities
as extra outputs, or reusing them in another expression, keeps them visible
and prevents Flash fusion. Use `fuse_kernels=False` to inspect the separate
operations.

A standalone `cnp.nn.softmax(x, axis=-1)` uses the same online statistics.
It keeps up to 4 KiB of the row in L1 and rereads only the earlier prefix
to produce normalized probabilities. Softmax over other axes uses general
reductions.

**Fully masked rows behave differently.** Fused FlashAttention returns
zeros when every visible score is `-inf`. Standalone softmax returns NaN
probabilities for that row. The unfused product with `V` can therefore
produce nonfinite outputs. To compare both paths, keep at least one finite
score per row.

## How Sonic compiles a graph

1. `mosaic.compile(*outputs, backend="sonic", target=..., output_path=...)`
   validates the whole fixed-shape graph and constructs the same expression
   table as the CPU backend. The supported operations include batched matrix
   products, embeddings, broadcasts, activations, sum, mean, max, reshape,
   transpose, convolution, pooling and interpolation. Floating-point
   tensors use FP32. TTSim truncates matrix inputs to TF32 and accumulates
   into FP32. Sonic bounds-checks int64 embedding IDs and uploads them
   as 32-bit words.
   Unsupported graphs fail compilation without a CPU fallback.
2. The [C++26 planner](../../src/extensions/sonic/include/sonic/blackhole_graph.hpp)
   evaluates fusion, tensor lifetimes, buffer reuse and work assignment at
   compile time. The [emitter](../../src/extensions/sonic/include/sonic/blackhole_emit.hpp)
   writes a freestanding program with direct calls for each stage.
3. The [compiler](../../src/mosaic/backends/sonic/blackhole_compiler.py)
   combines RV32IMF assembly with [Tensix instruction encodings](../../src/extensions/sonic/include/sonic/blackhole_isa.hpp)
   for unpack, matrix multiplication and pack. `run.assembly_path` names
   the resulting `.S` file. The linker produces a single firmware image.
   Sonic extracts memory offsets and Ethernet routes from the ELF sections.
4. An [isolated worker](../../src/mosaic/backends/sonic/blackhole_worker.py)
   checks the compiled links, uploads each input to its consuming stages,
   launches the same image with a stage ID on each active chip, and reads
   the requested outputs. All intermediates stay on device.

Pass input tensors in `constants=[...]` to take a snapshot at compile time.
Each graph call uploads those snapshots and the current values of the other
inputs. Use `run(out=buffer)` to supply a writable, contiguous FP32 output,
or pass a separate buffer per output. `mosaic.compile_graph(...).bind()`
also works. The device owns its arena and chooses its worker count. Leave
`num_threads` and `arena_sizes` at their defaults.

A single rank-two GEMM with two direct inputs on `blackhole` uses the
[one-core panel scheduler](../../src/extensions/sonic/include/sonic/blackhole.hpp)
when it has fewer than 120 output tiles or a memory budget below 128 KiB.
This path shares the instruction generator and assembler and needs only
RISC-V binutils on the cross-compilation side.

### Repeated forwards on one device

For a single-stage graph, open a session to upload the frozen snapshots
once. The C++26 compiler assigns immutable operands to disjoint L1 pages
that survive the entire session. Other constants stay in device DRAM.
Only mutable inputs cross from the host on each forward. For example,
this runs two different batches through the same weight matrix.

```python
import numpy as np
import composit as cnp
import mosaic
from composit.numpy.core import create_input

batch = np.ones((129, 64), dtype=np.float32)
x = create_input("x", lambda: batch, batch.shape, batch.dtype)
w = cnp.asarray(np.ones((64, 128), dtype=np.float32))
run = mosaic.compile(cnp.nn.relu(x @ w), backend="sonic", target="blackhole",
                     constants=[w], output_path="build/projection", autotune=True)
with run.session(profile_path="passes.json") as forward:
    perf = forward.plan["performance"]
    print(perf["persistent_input_bytes"], perf["forward_dram_read_bytes"])
    first = forward()
    batch *= 2
    second = forward()
np.testing.assert_array_equal(second, 2 * first)
```

Entering the session builds the resident firmware on first use, uploads
the code and constants and runs an initialization entry point to fill the selected
L1 pages. Each forward launches all workers and waits for each to signal
completion. The stock simulator profile separates `initialize` from every
`forward` in `phases`. The profile separates input uploads (`totals.host_upload_bytes`), firmware
installation (`totals.firmware_upload_bytes`) and device reads
(`totals.dram_read_bytes`). For steady-state timing, exclude
initialization and include any remaining per-forward weight loads.
The plan lists each retained range under `persistent_inputs` and estimates
cold traffic under `dram_read_bytes`. Reopening reuses the compilation
and initializes a new device. One-shot calls, multi-stage programs and
the one-core GEMM scheduler keep their existing execution paths.

For resident graphs with five-controller convolution streams, Sonic tries
RISC-V `-O3` first. If the linked program or its aligned reservation would
exceed the L1 budget, it tries `-Os` on the same schedule before rejecting
the schedule. The graph plan records the selected `firmware_optimization`.
The profile build uses the same flag.

### Matrix fidelity

Pass `fidelity_phases=1`, `2`, `3` or `4` to `mosaic.compile` or
`mosaic.evaluate` for Sonic on Blackhole, QuietBox or Galaxy. Four is the
default. The setting applies to every matrix instruction in the program,
including convolutions and decoder projections.

```python
run = mosaic.compile(
    x @ w, backend="sonic", target="blackhole",
    output_path="build/three-phase", fidelity_phases=3,
)
print(run.plan["performance"]["fidelity_phases"])
```

One Tensix matrix unit accumulates an 8×16 by 16×16 tile into 128 FP32
values. Each `MVMUL` contributes one part of all 2,048 products.
The [matrix unit](https://github.com/tenstorrent/tt-isa-documentation/blob/83f27dc43260e51753bfe8e69b7e61997218fe3c/TensixTile/TensixCoprocessor/MatrixUnit.md)
splits each significand into high and low parts. Sonic puts the left
operand in SrcB and the right operand in SrcA. For normalized inputs,
the [source registers](https://github.com/tenstorrent/tt-isa-documentation/blob/83f27dc43260e51753bfe8e69b7e61997218fe3c/TensixTile/TensixCoprocessor/SrcASrcB.md)
supply seven high bits and four low bits on the left, five high bits and
five low bits on the right. Each high part includes the leading one.
The last TF32 fraction bit on the right never enters the multiplier.
Selecting a row below includes every row above it.

| Phases | Additional product | Sum for 64 identical terms |
| ---: | --- | ---: |
| 1 | left high × right high | 64 |
| 2 | left high × right low | 66 |
| 3 | left low × right high | 66.5 |
| 4 | left low × right low | 66.515625 |

The example uses `left = 1 + 1/128` and `right = 1 + 1/32`. Three phases
drop only the low × low term. Check model outputs on representative inputs
before reducing fidelity. Errors can accumulate across layers.

The C++26 instruction generator specializes the REPLAY lengths and
releases both operand banks on the last requested phase. Tensor storage,
TF32 unpacking, FP32 accumulation and the vector path stay unchanged.
Fewer phases can save time when matrix issue or destination dependencies
limit throughput. Unpacking or data movement can still dominate.
The autotuner respects the requested fidelity at every candidate. An
explicit `performance_model={"mma_cycles": ...}` overrides the assumed
cycles for the entire tile without changing its arithmetic.

### ResNet inference precision

On a single Blackhole, the fused autotuner can select native BFP8_B
convolution filters. All policies accept FP32 arrays and return FP32 arrays.
The folded policy also specifies how intermediate results are rounded.

| `precision` | Direct RGB input | Streamed filters and pooled RGB filter | Activation boundaries | Packed row classifier |
| --- | --- | --- | --- | --- |
| `"fp32"` (default) | FP32 | FP32 | FP32 | FP32 |
| `"bfp8_b_weights"` | BF16 | BFP8_B | FP32 | FP32 |
| `"bfp8_b"` | BF16 | BFP8_B | BFP8_B | BF16 weights and bias, BFP8_B logits |
| `"bfp8_b_folded"` | BF16 | BFP8_B, including folded bias | BFP8_B, BF16 max-pool result | BF16 weights and bias, BFP8_B logits widened to BF16 |

For the folded policy, compile the channels-last model zoo ResNet-50
graph with one planar NCHW input of shape `(16, 3, 224, 224)`, a final
linear classifier with 1,000 classes and frozen parameters.

```python
run = mosaic.compile(
    logits, constants=parameters.values(), backend="sonic",
    target="blackhole", autotune=True, fidelity_phases=2,
    precision="bfp8_b_folded", output_path="build/resnet50-folded",
)
print(run.plan["precision_inputs"])
print(run.plan["performance"]["forward_dram_read_bytes"])
for op in run.plan["performance"]["operations"]:
    if op.get("conv_norm"):
        print(op["index"], op["input_format"], op["partial_format"], op["output_format"])
```

The C++ planner selects the layout after it knows the consumer's block
width and reduction depth. Each group of 16 filter values shares one
exponent. An aligned 16×16 face therefore takes 272 bytes. Frozen filters
are packed once. Mutable uploads are packed again on each call. SRAM
replication, persistent inputs and the per-bank DRAM counts use physical
sizes. The initial placement still reserves conservative FP32 slots.
`precision_inputs` lists every reduced input with its expression index,
format, byte count and grouping. Other inputs keep their original encoding.
A graph with no eligible convolution raises an error.

For ResNet-50 at batch 16, `bfp8_b` rounds each streamed convolution
after normalization and optional ReLU, including the RGB stem before max
pooling. It rounds local residuals, the global mean and the classifier
output in groups of 16 channels. The hardware packer writes BFP8_B in
worker scratch. Consumers that use FP32 rows expand the rounded values
before transfer. This preserves the numerical boundary while still
incurring wide SRAM traffic. Accumulation and normalization stay FP32.
The compile-time cost estimate accounts for smaller preloads and replicas.
It does not separately price every activation conversion. These arithmetic
and layout choices can give different logits from TTNN.

#### Folded ResNet-50 on Blackhole

`bfp8_b_folded` targets the [TTNN ResNet-50 demo at v0.84.0](https://github.com/tenstorrent/tt-metal/tree/c40b7c5b1500895aee617f38621179d2c3d513e4/models/demos/vision/classification/resnet50/ttnn_resnet).
It requires HiFi2 (`fidelity_phases=2`). The compiler checks the graph,
worker count, buffer lifetimes and shard bounds before emitting firmware.
Unsupported graphs fail compilation. The other precision policies keep
their existing schedules.

* The host folds each frozen batch normalization into its filter and bias
  in FP32 before quantization. Each 2×2 RGB patch becomes 16 channels
  with a zero in the fourth lane of each pixel. The equivalent 4×4 filter
  covers the padded 7×7 stem. The packer rounds patches and convolution
  results to BFP8_B. At batch 16 the stem uses a single wave, with
  at most 15 complete rows per worker. Its scratch fits inside the space
  reserved for subsequent convolutions. BRISC, NCRISC and TRISC2 fold
  new rows while TRISC0 and TRISC1 start the first four-row window.
  Each biased 56×16 panel shares a padded BFP8_B exponent header, so
  one unpack supplies all 56 pixels. Stride-two max pooling loads
  15 pixels per input row and emits seven BF16 pixels per strip.
* The matrix unit accumulates into BF16 Dst. The 1×1 kernels run both
  HiFi2 phases on each 16-channel face before advancing. The 3×3 kernels at
  128 and 256 input channels and the stride-one 512-channel filters
  use the same order. Other 3×3 kernels visit two faces per phase.
  Of the 53 convolutions, 30 pack the signed result as BFP8_B before bias
  and 23 accumulate BF16 partials in L1.
  The first 56×56 spatial convolution and the later ones at that same
  resolution differ here. The deepest spatial filters consume all nine
  taps for each 64-channel group.
* The compiler sizes each packed activation from the busiest worker's
  physical allocation. It reserves whole rounds of 4 KiB pages and
  checks the last addressed byte on every worker. A local add may reuse
  its operand's storage after that operand's final read. With two tiles
  per pass, this frees enough SRAM to widen the 512-channel 3×3
  convolutions from 32 to 64 output columns per team. Eight teams share
  the input, and each team uses one wave.
* At 56×56 and 28×28 the expansion and shortcut pack directly into the
  same spatial partition as the residual add. Each worker keeps six or
  seven blocks of 64 pixels. For 56×56, one team owns all 256 channels
  and the next dense projection reads the local result directly. At
  28×28, four teams split the 512 channels. An aligned reader collects
  one 9,216-byte block per team. Only partial blocks need panel reads.
* For other 1×1 inputs of at least 256 channels, NCRISC and TRISC2
  read alternating channel panels concurrently. Each reader tags
  its two input banks separately. Unpack waits for both readers before
  consuming a bank. Bias transfer overlaps the first reduction. Deep
  projections use whole 64-pixel stripes when every worker can take at
  least one and doing so preserves the peak load. In the 28×28 projection
  from 512 to 256 channels, half stripes reduce the busiest worker's
  share from 32 to 28 eight-pixel strips.
* For a signed BFP8_B result, TRISC2 can capture the low half of Dst
  while TRISC1 computes the high half if it has finished submitting the
  input. Otherwise the math hart handles the signed capture. For
  ordinary output blocks TRISC0 prepares the bias and waits for the
  signed capture or BF16 partials before adding it. TRISC1 packs the
  result while TRISC0 can start the next input. Each hart retains its
  REPLAY instructions between compatible blocks. A direct halo write
  uses a separate sequence on TRISC0 and reloads the unpack instructions
  before the next block.
* Residuals use local BFP8_B shards. On paired batches the preceding
  rectified 1×1 convolution packs each panel with a common header,
  preserving one exponent per 16 values. TRISC0 expands those rounded
  values to BF16 in two scratch slots at the top of the second input
  bank. BRISC sends them directly to the padded 3×3 halo while the
  next block runs. Three other harts help send the final block. The
  compiler checks that live inputs, both scratch slots and the halo are
  disjoint. The producer barrier covers the halo and its padding, saving
  one packed exchange and one grid barrier per block.
  At 56×56 and 28×28, each stride-one spatial convolution uses a
  single channel team. The producer writes the rows directly into
  the consumer's first SRAM bank. Only the rows shared with the next
  stripe need a second copy. The consumer issues no activation reads
  over the network. The plan marks these kernels with `direct_rows`.
* For single eight-image tiles the 3×3 kernels use REPLAY to expand
  one half of a BF16 input bank at a time. Neighboring workers start at
  opposite ends. Each pair of chunks shares a pack barrier. The loop
  reuses Dst rows after at most 32 chunks, with a separate first chunk
  for an odd count. As soon as TRISC0 finishes expanding a half, NCRISC,
  TRISC2 and TRISC1 send disjoint stripes to their padded row owners.
  BRISC fills the padding while these writes are in flight. A single
  grid barrier protects both the halo reads and input-bank reuse.
* Stride-one kernels take seven 8-pixel strips at a time. The resulting
  56 pixels span complete rows at all four resolutions. The unpacker
  uses single-pixel reads until a four-row SrcB burst is aligned, then
  reads the rest of that row in one instruction. In an eight-image
  pass at 56×56 each worker keeps overlapping rows and appends only
  the new part of each window.
  One replay per tap supplies all four channel panels. At 14×14 the
  row burst also handles blocks starting 28 pixels into the image.
  The largest halo borrows 24 KiB from each 144 KiB input bank.
* Four harts prepare stride-two shortcuts using NoC0 IDs 11–14.
  On paired passes at 56×56 and 28×28 each owner selects even rows and
  columns from its own 64-pixel blocks. Seven blocks cover a whole
  number of row pairs, so C++ can specialize the copies for the seven
  possible starting positions. Each hart coalesces whole chunks into
  bursts and sends just the required exponents and mantissas for
  shared chunks. It reads back a final SRAM store before triggering
  the NoC. All readers wait for the grid barrier before reprogramming
  those ports. The other layouts gather the source first and then use
  five harts for compaction. Both paths leave the main branch intact.
* Filter prefetches use a second bank with a separate completion
  counter. For grouped reads, each worker fetches a disjoint piece of
  the next filter and waits on ID 6. For the 3×3×128×128 filters the
  producer has enough work left to overlap peer writes. Each worker
  sends its piece to nine peers over NoC1 and drains ID 6 before the
  grid barrier. The plan marks those four consumers with `filter_push`.
  For short residuals the workers read their peers’ pieces on ID 12
  after the barrier and wait before unpack. The plan records the
  consumer in `prefetch_filter_for`. Streamed convolutions read filters
  over NoC1 while activation reads and output writes use NoC0. During
  a local residual, direct filter reads use both NoCs, alternating by
  worker index. Both use translated worker coordinates as described in
  the [Blackhole ISA](https://github.com/tenstorrent/tt-isa-documentation/blob/main/BlackholeA0/NoC/Coordinates.md#coordinate-translation).
* Most filter prefetches use a NoC1 multicast for each intersection of
  a column and a channel team. The compiler selects the sender at the
  highest logical Y. It waits for the filter read to finish, then
  sends one linked transaction over a fixed rectangle. Each sender
  waits for the nonposted write acknowledgments before the producer
  barrier. NoC1 ID 15 is reserved for those multicasts. Single-team
  filters of at least 64 KiB keep the distributed seed reads. In an
  eight-image pass of a larger batch, some workers may have no first
  unpack. Those workers drain peer reads explicitly before the barrier.
  The single-chip runtime assumes a quiescent NoC with reset command
  tags, translated coordinates and the default disabled request FIFOs.
* The 7×7 average uses LoFi with BF16 coefficients. The classifier uses
  HiFi2 with BF16 weights, bias and partials. The mean tiles occupy
  stripes in the workers’ existing transfer buffers. Each of 63 workers
  holds one weight panel for both eight-image groups and issues all
  eight output rows before waiting. The device writes 32,000
  bytes of BF16 output per batch. Widening the final logits preserves
  their BFP8_B values.

A resident session keeps the folded parameters across calls. At batch 16,
the compiler packs two eight-image tiles into one pass through the same
SRAM arena. Workers reuse their local filter copies across both tiles.
Of the 52 convolutions after the stem, 50 process the combined batch in
one wave. The other two split the spatial work into two waves, keeping
the filter and prepared inputs across the barrier. For two-wave 3×3
convolutions, neighboring channel teams start with opposite halves of the
batch to spread requests across SRAM owners.
For odd tile counts the compiler keeps one tile per pass. The plan reports
`batch_tiles_per_pass` and each convolution's `spatial_waves` after the stem.

The compiler uses the number of images in a pass when it chooses channel
teams. At 14×14, two teams each produce 128 channels in the 1024→256
contractions. In the 256→1024 expansions, four teams each reuse their
input for two 128-column blocks. Each block has its own packed filter
and bias. The team keeps both blocks' filters in SRAM. The two blocks
share one 256-column reduction and bias pass using both halves of Dst.
The wider scratch occupies unused space at the ends of the input banks.

Use the reported `mvmul` field for the matrix instruction count.
Multiplying every `mma` by two would double count the LoFi average.
The [warm timing model](calibration.md) reports `warm_estimated_cycles`
for the original profile and `warm_pipeline_estimated_cycles` for the
[pipeline profile](calibration.md#pipeline-timing-estimate). Both exclude
weight preload. The generic launch estimate remains the search score.
Compare these with simulator counters and [hardware references](validation.md).
Matching dtypes does not guarantee bitwise equality across host math
libraries or model versions.

#### Comparing accuracy

Use the same checkpoint, preprocessing, labels and image order for all
three inference paths. Save each set of logits as a finite N×1000 NumPy
array and the ground truth as N zero-based class indices. Undo any
runtime batch permutation first. Each flag accepts multiple files, in
matching batch order.

```sh
python -m tests.mosaic.backends.sonic.compare_imagenet \
  --sonic sonic.npy --ttnn ttnn.npy --reference torch.npy --labels labels.npy
```

The optional `--require-exact` flag checks every logit for identical dtype
and bits. The optimized 1×1 reduction changes the order of BF16 rounding,
so use the default accuracy checks to compare it with TTNN.

The command fails if Sonic falls below TTNN in top-1 accuracy, top-5
accuracy or mean per-image Pearson correlation against the FP32 reference.
It also reports paired wins and losses and top-1 agreement with FP32.
Ties favor the lowest class index. A small paired sample is a regression
check. Use the full ImageNet validation split for an accuracy claim.

On all 32 TTNN demo validation images (IDs 40000–40031, in ascending
order), Sonic and TTNN v0.84.0 both got the same 27 top-1 and 32 top-5
labels right. Mean per-image correlation with FP32 was 0.993734 for
Sonic and 0.993692 for TTNN. This used the torchvision ImageNet-1K V1
checkpoint `resnet50-0676ba61.pth`, two batches of 16 and the same
normalized images. The earlier paired reduction at `ee3b6c3` reproduced
all 32,000 TTNN logits bit for bit on this x86 host. The current schedule
changes BF16 rounding order and reproduced 12,292 exactly. The same
32 images informed the choice of reduction order. These results are
a regression check. Accuracy on a held-out dataset remains unverified.

The pipeline profile uses the same one-chip, 120-worker configuration
at an illustrative 1 GHz. These are simulated warm forwards. TTNN keeps
the input and output in SRAM and loads its weights. Sonic keeps the
weights in SRAM and transfers the input and output through DRAM.

| Pipeline profile, 16 images | Cycles | Images/s | Delivered NoC bytes |
| --- | ---: | ---: | ---: |
| TTNN v0.84.0, HiFi2 | 2,035,383 | 7,861 | 2,103,156,664 |
| Sonic at `16044f6` | 1,859,096 | 8,606 | 1,445,302,184 |
| Sonic with direct residual storage | 1,529,024 | 10,464 | 1,265,032,536 |
| Sonic with shorter row replays | 1,508,651 | 10,606 | 1,265,032,536 |
| Sonic with overlapped packing and new spatial order | 1,477,814 | 10,827 | 1,265,032,536 |
| Sonic with inlined block dispatch | 1,455,443 | 10,993 | 1,265,032,536 |
| Sonic with column multicast | 1,437,865 | 11,128 | 1,265,032,536 |
| Sonic with direct halo writes, local sampling and split bias | 1,365,437 | 11,718 | 1,224,754,648 |
| Sonic with direct rows and earlier filter transfers | 1,354,698 | 11,811 | 1,189,351,768 |

The warm batch took 1,354.698 µs at the assumed 1 GHz. At this
clock 20,000 images/s requires 800 µs, leaving a gap of 554.698 µs.
The 36 pointwise convolutions took 723.016 µs including writing the
padded input of the next spatial convolution where applicable. The 16
spatial convolutions took 418.344 µs. Both batches took the same time.
The compiler reserved 1,560,832 bytes per worker, leaving 12,032 bytes.
Preparation loaded 29,089,472 bytes of weights before timing. The warm forward
read 4,816,896 bytes from DRAM and wrote 32,000 bytes.
The [NoC reconciliation](calibration.md#reproducing-the-reconciliation)
explains the difference between the search estimate and the actual
delivered payload. The transfer and instruction counts matched on all
72 timed operation intervals.

The following historical warm forward counts used the original timing profile
for one simulated Blackhole with 120 workers. Throughput assumes 1 GHz.

| Path | Estimated cycles | Images/s | MVMUL | NoC bytes |
| --- | ---: | ---: | ---: | ---: |
| Sonic `bfp8_b` at `190ac29` | 6,380,212 | 2,508 | 64,056,832 | 3,910,180,336 |
| Sonic `bfp8_b_folded` at `ee3b6c3` | 3,950,071 | 4,051 | 65,267,456 | 1,977,630,608 |
| Sonic `bfp8_b_folded` at `1e79cfd` | 3,066,137 | 5,218 | 65,267,456 | 1,946,506,688 |
| Sonic `bfp8_b_folded` at `b8b7657` | 2,522,797 | 6,342 | 65,267,456 | 1,454,413,544 |
| Sonic `bfp8_b_folded` at `1d74a4e` | 2,430,428 | 6,583 | 65,267,456 | 1,463,546,832 |
| Sonic `bfp8_b_folded` with grouped prefetch | 2,280,767 | 7,015 | 65,267,456 | 1,445,302,184 |
| TTNN v0.84.0 | 2,740,751 | 5,838 | 67,504,128 | 2,103,156,664 |

Compared with `1d74a4e`, throughput rose 6.6%. The original v4 timing
profile puts Sonic 20.2% ahead of TTNN. The number of grid barriers fell
from 142 to 117. Total NoC traffic fell by 1.2%. The classifier alone
saved 4,130,768 bytes by reusing its weight panels. The compiler reserved
1,559,296 bytes of L1 per worker including the firmware, leaving
13,568 bytes. These are simulator results. See the
[timing cross-checks](validation.md) for the effect of different timing
assumptions on the comparison.

The following times sum the intervals between grid barriers for a batch
of 16. Residual intervals include prefetching the next filter.

| Layers | `ee3b6c3` | `1e79cfd` | `b8b7657` | `1d74a4e` | Grouped prefetch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 pointwise convolutions | 2,322.9 µs | 1,479.5 µs | 1,175.7 µs | 1,095.0 µs | 1,090.5 µs |
| 16 spatial convolutions | 1,214.2 µs | 1,173.6 µs | 999.8 µs | 968.7 µs | 876.0 µs |
| 16 residuals | 158.6 µs | 158.6 µs | 106.5 µs | 126.0 µs | 127.0 µs |

These estimates exclude compilation and host transfers. The grouped-prefetch build retained
29,089,856 bytes of folded parameters in L1, read 4,816,896 bytes of
images from DRAM and wrote 32,000 bytes of logits per forward. TTNN uses
L1 input and output tensors and reads 30,181,440 bytes from DRAM. Both
Sonic batches gave the same cycle count. The TTNN warm timing used the
first batch. These numbers require hardware validation.

### Work distribution and memory

The planner assigns operations remaining after fusion to consecutive
pipeline stages, up to one per chip. Each stage normally runs its own
operations locally and passes live tensors to the next stage. Starting
from equal operation counts, the planner looks up to one third of a
stage in either direction for a boundary with fewer live bytes. Each
residual counts once per hop. The planner keeps scatter and gather
endpoints fixed during this search and sizes SRAM after placement. A single
forward pass still respects every dependency. This schedule does not
overlap separate requests or microbatches.

On Galaxy, the C++26 planner can also split an individual matrix product
or convolution across all 32 chips. It divides the output into contiguous
bands of eight rows. For convolutions the rows are output pixels in batch
order. Each chip accumulates the entire reduction dimension for its band,
so there is no cross-chip sum. FlashAttention stays on its pipeline stage.

The default compile-time heuristic requires at least 32 row strips and
4,160 output tiles of 8×16 across the product. A partial last strip counts.
For batched products, each matrix must have a multiple of eight rows.
The planner also requires 64 elements of reduction depth per potential
Ethernet exchange, before removing compatible transfers. Each distinct operand
produced on device counts once, as does a result needed downstream.
For example, a matmul between a ReLU
and a bias addition needs at least K = 128. Convolution depth is the filter
height times width times input channels. These cutoffs are heuristics for
the simulator and have yet to be tuned on hardware.

For a single-use left input, the host uploads just the required rows,
including the halo around each convolution band. Broadcasts, shared inputs
and replicated right operands can increase aggregate DRAM reads. The host
reads terminal result bands in order directly into the final tensor. For
intermediates the [device code](../../src/extensions/sonic/include/sonic/blackhole_shard.hpp)
streams bands over Ethernet between a local stage and the participating
chips. When every downstream reader can use the same partition, the
rows stay in place, even through a fork and a residual add. A ReLU before
a product and a bias addition after it can run on the same chips without
exchanging activations. A broadcast operand of at most one row can stay
in shared SRAM. Requested intermediates and incompatible readers retain
a gathered copy.

For a single NHWC image, the planner can keep whole rows on each chip
through 2× nearest-neighbor upsampling and same-size convolutions with
unit stride. The image height must be divisible by 32 and the pixel count
by 256. For a vertically centered filter the [halo exchange](../../src/extensions/sonic/include/sonic/blackhole_halo.hpp)
sends only the required rows to neighboring chips. Each halo must fit in
one band and contain a multiple of 16 bytes. The two rounds pair even
and then odd boundaries.

With fusion enabled, the planner also recognizes the single-image
[GroupNorm](../../src/extensions/sonic/include/sonic/blackhole_group_norm.hpp)
pattern from `composit.nn.layers`. It requires at least 256 pixels and
128 FP32 values per worker on average. The number of groups and the
channels per group must be multiples of four, at most 64 and 32 respectively.
Both reductions must retain dimensions and use axes (1, 2, 4) of [1,H,W,G,D].
Each core computes partial sums for the mean and then for the centered
variance. A four-way NoC tree combines the sums within each chip. The
chips reduce each vector toward the middle of the route and distribute
the result back to every rank. With 32 groups this sends 15,872 payload
bytes across 31 links. The affine transform runs on the same pixel bands.
Requesting a reduction result or reusing a private intermediate preserves
the original operations.

Within a chip, workers own whole 8×16 output tiles for matrix products,
eight spatial positions by 16 channels for convolutions, or eight queries
for attention. The stage launches the maximum number of workers needed
by any one operation. A [tree barrier](../../src/extensions/sonic/include/sonic/blackhole_grid.hpp)
synchronizes them over the on-chip network (NoC). Each parent can have
12 children, so even a 130-worker grid needs just two arrival levels.
For three or more complete columns of ten workers, the root releases the
grid with one multicast. It waits for one acknowledgment from each peer.
The [NoC helper](../../src/extensions/sonic/include/sonic/blackhole_noc.hpp)
uses separate static virtual channels for the grid and the stem's disjoint
column broadcasts to avoid overlapping path reservations. Worker writes
drain before a broadcast starts. Prefetch reads may continue because
they use separate counters. Transaction ID 15 is reserved for multicast
because its outstanding count decrements once per recipient.
Partial columns and smaller grids use batched tree releases. The first
two columns are numbered in reverse physical order.
GroupNorm keeps its four-way tree to preserve the FP32 summation order.

At each stage boundary the [pipeline](../../src/extensions/sonic/include/sonic/blackhole_pipeline.hpp)
forwards every activation still needed downstream, including residuals
spanning multiple hops. The graph firmware sends up to 32 packets per
window. Each packet carries up to 8 KiB of data and a 16-byte trailer in a
distinct Ethernet SRAM slot. The sender checks that TXQ0 can accept the
next command. The receiver reads packets in order and acknowledges the last
ticket of each full or partial window before the sender reuses the slots.
Each 16-byte acknowledgment has its own mailbox, so the link can safely
reverse direction. The controller only needs one local packet buffer.
QuietBox follows chips 0, 1, 2, 3. Galaxy follows the folded mesh,
starting with 0, 1, 2, 3, 27, 26, 25, 24 and reversing on alternate rows.

Inspect the general graph schedule in `run.plan`.

* `methods`, `op_stages`, `op_chips` and `op_cores` give the kernel, logical
  stage, chip count and workers per chip for each operation. An operation
  with `op_chips` equal to 32 runs on every chip at its position in the
  stage sequence. `cores_per_stage` lists launch sizes and `routes`
  gives each physical source chip, source port, destination chip and port.
* `sram_bytes_per_core` covers the shared tensor arena. The compiler stripes
  it across workers in 4 KiB blocks, reserving up to 1 MiB of each core's
  1.5 MiB L1. It reuses storage after last use and preloads shared matrix
  inputs when space permits. Workers read remote stripes over the NoC.
  Before spilling an intermediate, the tuned single-stage allocator tries
  aligning the two inputs of a local residual and reusing one at its final
  read. It extends that slot through the result's last use and accepts the
  placement only if the entire trial fits. If it still overflows, the
  allocator reserves space for the prepared normalization vectors first.
  Moving even one small vector to DRAM can disqualify its convolution
  from the five-processor pipeline.
* `cached_input_bytes` sums the sizes of inputs selected for preloading.
  A preloaded input used by several operations stays resident for its
  consuming stage. With the default `reuse_buffers=True`, workers preload
  a single-use weight just before its operation. Later layers can reuse
  the same SRAM. For aligned DRAM reads the firmware queues up to 128
  transfers and drains them before the consumer barrier. Misaligned reads
  use a shared staging buffer and complete individually.
  For the standard BERT encoder on Galaxy, the 32-stage
  plan selects 339,739,140 input bytes for preloading and reserves
  106,496 bytes per core for the shared arena.
* `dram_bytes` covers the logical DRAM layout, including inputs, requested
  outputs and intermediates that do not fit in shared SRAM. The runtime
  stripes this address space across eight banks in 64 KiB blocks, leaving
  the first 64 KiB of each bank reserved.
* `l1_bytes` gives the complete per-worker reservation for the selected
  graph. Set `memory_limit_bytes` to cap this allocation. Compilation
  fails if no candidate fits.

#### Inspecting memory before execution

C++26 determines tensor lifetimes and addresses during compilation.
The cross-compiler sizes the device structures, including alignment.
After linking, Sonic adds the firmware image rounded up to 64 bytes.
Read the resulting byte counts directly after `mosaic.compile`.

```python
plan = run.plan
parts = ("arena", "scratch", "state", "stack", "completion", "firmware")
l1 = {name: plan[f"l1_{name}_bytes"] for name in parts}
assert sum(l1.values()) == plan["l1_bytes"]
print("L1 bytes per worker", plan["l1_bytes"], l1)
print("Logical DRAM layout in bytes", plan["dram_bytes"])
perf = plan["performance"]
print("Estimated DRAM bytes per forward", perf["dram_read_bytes"] + perf["dram_write_bytes"])
```

The arena includes the shared tensor stripes. If the planner uses no
stripes, the device structure still holds a 64-byte placeholder. Scratch
is a union sized for the largest selected kernel. State includes the
worker grid, stage ID, I/O buffers and alignment. Each worker reserves
16 KiB for its stack and 64 bytes for completion. The stack size is a
budget. These figures describe the ordinary firmware build.

In a tuned single-stage graph with `reuse_buffers=True` and only
single-use preloads, Sonic also tries [packing weights alongside live
activations](../../src/extensions/sonic/include/sonic/blackhole_graph.hpp).
A weight and the result of its operation must coexist through the final
write. An earlier activation that has already had its last reader can
give up its slot for that weight. In the [three-projection test](../../tests/mosaic/backends/sonic/test_blackhole_preload_lifetime.py),
the 64×1,792 weight reuses space from a 16×960 activation, reducing
the shared arena from 8 KiB to 4 KiB per worker.

#### Grid and sharding checks

The [grid tests](../../tests/mosaic/backends/sonic/test_blackhole_pipeline.py)
use a 96×64 by 64×160 product on one Blackhole and a 104×64 by 64×160
product on one Galaxy chip. Each operand is read from DRAM once. The
120 and 130 scheduled cores each execute four tile MMAs, for 480 and
520 respectively. A separate chain of 32 products exercises all 31 Galaxy
stage boundaries. The [sharding tests](../../tests/mosaic/backends/sonic/test_blackhole_sharding.py)
check tile counts, per-core work, uneven bands, convolution halos and
the absence of Ethernet traffic for two compatible sharded products.

For example, forwarding 524,352 bytes takes 65 data commands and three
acknowledgments. A 4 KiB stop-and-wait protocol required 129 data commands
and 129 acknowledgments for that transfer. The tests also check a
256×64 by 64×512 projection between pointwise chains. Moving the middle
boundary before the projection cuts payload across the three links from
1,114,112 to 655,360 bytes.

### Compile-time performance model and autotuning

Sonic scores the default schedule on every Blackhole, QuietBox and Galaxy
compile. Set `autotune=True` to compare schedules for **one forward pass**.
The [C++26 search](../../src/extensions/sonic/include/sonic/blackhole_search.hpp)
runs during constant evaluation. It needs neither a simulator nor example
tensor values. Python passes the graph and rates to C++, reads the report
and assembles the selected program. The device executes direct calls with
fixed block sizes and worker counts.

```python
run = mosaic.compile(
    logits, backend="sonic", target="galaxy", output_path="build/tuned",
    autotune=True, performance_model={"ethernet_bytes_per_cycle": 12},
)
p = run.plan["performance"]
print(p["selected"], p["baseline_cycles"], p["estimated_cycles"])
# Illustrative conversion only. Use the same clock for every schedule.
clock_ghz = 1.0
for name, cycles in (("placed floor", p["roofline"]["placed_cycles"]), ("estimate", p["estimated_cycles"])):
    us = cycles / (1_000 * clock_ghz)
    print(f"{name} {us:.3f} µs ({us / 1_000:.6f} ms)")
for c in p["candidates"]:
    print(c["name"], c["feasible"], c["estimated_cycles"])
for op in sorted(p["operations"], key=lambda op: -op["estimated_cycles"])[:5]:
    print(op["index"], op["method"], op["chips"], op["workers"],
          op.get("block"), op["estimated_cycles"])
```

The rates are **uncalibrated on silicon**. Use scores to rank schedules under
the same assumptions. TTSim can check output values, tile counts and byte
counts. It cannot determine hardware cycles, latency or peak utilization.
The illustrative clock rescales time with all rates held fixed per cycle.
It does not change the schedule or predict how bandwidth varies with frequency.

#### What the search changes

The baseline is the original schedule. The search compares it with applicable
alternatives. It breaks ties in favor of the first candidate.

| Graph policy | Decision |
| --- | --- |
| `blocked` | Keep placement and tune local products, convolutions and pointwise loops. |
| `streaming` | Read operands directly from DRAM and keep the intermediate arena. |
| `single_stage` | Run on one active chip and remove inter-chip transfers. |
| `pipeline` | Use stage-local kernels in place of Galaxy collectives. |
| `separate_norm` | Keep the normal sharding heuristic and evaluate GroupNorm as separate operations. |
| `wider_shards` | Try all 32 chips for products with more tiles than one chip has workers, including partial grids. Keep at least 32 row strips and the batched alignment requirement. |
| `shard_flash` | Extend `wider_shards` to long single-head FlashAttention. Divide whole query strips across the chips. Keep the softmax denominator for each query on one worker and optionally divide the value columns among peers on its chip. |
| `fused_stage` | On one chip, fuse private channel expressions, residual adds with ReLU, and row-local LayerNorm. Cache reusable channel vectors in SRAM when they fit. |
| `fused_shards` | Extend `shard_flash` with channel fusion on distributed activations. Keep whole rows on the same rank. |
| `conv_norm` | Extend `fused_stage` by applying inference BatchNorm and optional ReLU directly to convolution results in each worker's private L1. |

Each alternative rebuilds lifetimes, placements, transfers and SRAM/DRAM
allocations. Each product tries four output block shapes, plus three more
panels for eligible packed operands. Packed convolutions with fused
BatchNorm can also try 16×128 and 32×128 panels to share dispatch work
across multiple eight-row strips. Stage-local products can also use
the original worker count, half, or a quarter, rounded up. The launch grid stays
fixed for barriers and SRAM ownership. The planner caches per-depth
operand counts for identical output shapes, patch layouts and worker
counts during constant evaluation. Placement, operand traffic and kernel
scoring use separate constant expressions. The device retains only the chosen schedule.
Sharded products use the full grid. FlashAttention can assign a team
to each eight-row query strip. Idle cores still join the grid barriers.
K slices and accumulation order stay fixed. The search respects
`fuse_kernels` and keeps the chosen FlashAttention semantics, including
the behavior of fully masked rows.

The planner can reduce data movement and divide work across cores in several ways.

* With a multiple of 16 output channels, the compiler can pack matrix
  or OHWI filter weights in `[N/16, K, 16]` upload order. The final
  depth tile gets its missing rows filled with zeros locally, including
  for the 7×7 RGB filter in ResNet-50. A requested output or another
  reader needing the original layout prevents packing. See
  `run.plan["packed_inputs"]`. The host packs frozen weights once
  and repacks mutable inputs on each call.
* A multi-worker projection of one matrix with up to eight rows can
  also pack an incomplete final panel. The host appends zero columns to that panel.
  `rhs_padding_bytes` counts the extra upload and storage. The result
  keeps its logical width. A shared view or another consumer that needs
  the original order prevents this transformation.
* [Preloading](../../src/extensions/sonic/include/sonic/blackhole_device.hpp)
  packed weights alternates 4 KiB destination pages between two NoC
  ports on each DRAM bank. The eight banks and 64 KiB DRAM stripes stay
  unchanged. Both ports draw from the same bank bandwidth. The planner
  reports port 1 reads in `dram_read_bytes_port1_per_bank` and all
  reads in `dram_read_bytes_per_bank`. Other reads and writes use port 0.
* The [compile-time prefetch pass](../../src/extensions/sonic/include/sonic/blackhole_prefetch.hpp)
  schedules single-use DRAM operands of the winning single-stage plan.
  It extends each lifetime back to a safe boundary, after the last
  overlapping use and after the transaction counter is available. It
  tries alternate holes for packed weights, preserving address alignment
  and DRAM port parity. Persistent inputs, live activations and the
  private replica area stay reserved. An unaligned transfer, a full
  counter or insufficient room leaves the original blocking load intact.
  Each of seven counters (8 through 14) tracks one consumer's group of
  reads. When the previous operation ends with a grid barrier, each
  worker drains the counter before that barrier. This publishes both
  the result and the prefetched operands. Otherwise the consumer keeps
  its own barrier. Blocking uploads stay after the previous barrier
  because their destinations may reuse the previous operation's inputs.
  See `plan["performance"]["prefetches"]` for the input ID, launch and
  consumption indices, transaction ID, bytes and both L1 offsets. The
  schedule adds no staging buffer. It changes when a read happens, so
  the model still charges its bytes to the original consumer. Multi-stage
  and collective plans retain their stage-local loading schedule.
* A [layout pass](../../src/extensions/sonic/include/sonic/blackhole_layout.hpp)
  checks both ends of an internal tensor. A 128-channel producer team
  can write complete 8×128 FP32 tiles to striped L1, one page per tile.
  The logical order is `[C / 128, BHW / 8, 8, 128]`. A 1×1 consumer
  reads panels straight into its unpack banks. Local residual adds can
  preserve this layout when both branches and every consumer agree.
  A visible output, a view consumer, a spatial window or an incompatible
  team keeps row-contiguous NHWC. The selected operations expose
  `output_tile` and `input_tile`. After this graph-wide decision the
  planner scores spatial cuts again for tiled, stride-one projections
  with 1,024 input channels. It keeps the same channel teams. A 64-row
  block can unpack one eight-page panel while the next fills. For
  2,048 contiguous input channels, eight pixels fit exactly in a 64 KiB
  activation bank. One gather supplies the entire reduction.
* For a strided projection, each page
  owner can gather a subset of sampled pixels into its unused second
  filter slot. This takes at least eight channel teams for tiled input.
  For a stride-two 1×1 projection with 256 contiguous channels, four
  teams suffice. Four complete NHWC pixels fill each page and a team
  reads at most eight such pages per burst. This adds one copy of the
  sampled pixels in exchange for fewer NoC requests. A grid barrier publishes
  the compact tensor to all teams. The compiler checks the per-worker
  capacity and the end barrier before enabling this path. It charges
  `sampled_input_bytes` and the extra synchronization to that candidate.
  For related approaches see TT-NN's [ResNet stage layouts](https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/models/demos/vision/classification/resnet50/ttnn_resnet/tt/ttnn_functional_resnet50.py#L682-L859)
  and [convolution shard selection](https://github.com/tenstorrent/tt-metal/blob/33a2dc1ceca9a5b541344e16a487d635cdc740d6/ttnn/cpp/ttnn/operations/conv/conv2d/conv2d_utils.cpp#L1300-L1322).
* The [row kernel](../../src/extensions/sonic/include/sonic/blackhole_tile.inc)
  (`row_input`) takes eight strided LHS rows, with either a packed or
  plain RHS.
  It sets both operand addresses once per depth slice. The first
  16-wide depth tile records ten unpack and address instructions and
  the selected MVMUL precision phases. Each subsequent tile replays that
  sequence. Alternating source banks lets unpacking proceed while
  the previous matrix operation finishes. Adjacent output columns
  reuse the recorded sequence, LHS base and packer configuration
  across the entire panel. Changing panels preserves K order.
* A single-stage convolution can reuse a [private filter replica](../../src/extensions/sonic/include/sonic/blackhole_multicast.hpp).
  With `filter_replica_group=1`, workers rotate their first page and
  read the striped L1 copy asynchronously. For a full replica of 16 to
  256 KiB on at least eight complete columns, the compiler can choose
  `filter_replica_group=10`. Each worker gathers a share of the filter.
  A barrier publishes those fragments, then peers in each column pull
  the remaining fragments from one another. This distributes the reads
  across more SRAM endpoints while keeping the same private allocation.
  The normal consumer barrier protects the fragments until every peer
  finishes. Full replicas require at least two filter reads per worker
  on average. The planner also checks whether splitting a full-depth
  panel cuts total activation and filter traffic.
* In a resident graph, `prefetch_filter_for` on a local residual gives the
  index of the following convolution. Its frozen filter already lives in
  distributed L1. The compiler starts copying it into each worker's private
  filter buffer before the residual add and ReLU. The preceding barrier
  releases that buffer, and the residual uses separate activation pages.
  Each worker drains its direct reads before the next grid barrier.
  Multi-worker replica exchanges and unpinned filters keep their original
  schedule. The transfer still counts toward the convolution's NoC bytes.
* A replicated 1×1 convolution that reduces the channel count to 128
  can assign all channels of each eight-pixel strip to one worker.
  When `whole_strips` is set, the worker groups up to four of those
  strips into a 32×128 panel. The score includes the busiest worker's
  extra strip when the division is uneven. This avoids splitting output
  rows across workers and loading the same activation for each piece.
* Spatial averaging can hold six successive positions in the existing
  scratch buffer. It accumulates them in registers in the original FP32
  order and handles leftover positions individually.
* With `channel_teams`, each team computes one set of output channels
  over all pixels and divides eight-pixel strips among its workers.
  Cutting channels saves filter storage but adds activation reads.
  The compiler also considers the busiest worker and the number of
  transfers. A 3×3 filter can use a 288 KiB shard when the unpacker's
  column addressing permits it. `filter_replica_bytes` reports the
  per-worker reservation. The arena reserves the largest such slot
  once for the entire graph.
* A streamed 3×3 layer with `shift_window` set holds successive horizontal
  taps in the same activation bank. The next tap shifts the read base
  and repairs the edges. At stride two, one load covers both the left
  and center taps. For shifted windows with 128 or 256 input channels
  at stride two, the compiler limits each burst to two eight-pixel
  strips so that unpack can start earlier. It checks the stride, halo and scratch
  requirements before using this schedule. With a resident 64×64
  filter at stride one, a single team can unpack one 64-channel tap
  at a time. Math and pack keep the original 128-element reductions.
  For padding runs of at least 512 words, NCRISC queues a read from
  an aligned 2 KiB zero block in its own firmware. This uses the same
  NoC transaction ID as the activation reads, so unpack waits for
  both before consuming the bank. Shorter edges use scalar stores.
* When `vertical_window` is true, both operand banks form one sliding
  activation buffer. A stride-one filter can reuse the previous right
  tap as the next kernel row's left tap. The gather hart waits for
  unpack to release the window, then repairs the first two pixels.
  It falls back to a fresh gather at image boundaries and at partial
  rows outside the block. Selection requires a private filter, at least
  two rows in a block and space for the two-row halo. The traffic
  model approximates the partial row at each cut as half a row.
* With complete strips, a 7×7 image with 512 channels uses an
  eight-pixel row for one 16-channel filter panel. A 14×14 image with
  256 channels can use a 15-pixel row for two panels. The plan reports
  this width as `halo_row_pixels`. Adjacent rows share a zero pixel.
  BRISC initializes the zeros while NCRISC gathers rows in a different
  order for each channel team. A seven- or fourteen-entry REPLAY
  advances the L1 address an extra pixel at each seam, keeping the
  source registers dense.
  The three horizontal taps share this window. The planner counts
  complete rows, image boundaries and the vertical halo at each cut.
  The logical tensor, reduction order and number of MMAs stay unchanged.
* When a 512-channel stride-two layer has one spatial block per worker,
  the compiler can combine both activation banks into a single window.
  With `staged_filter` set, two 32-channel filter slices alternate in
  the unused tail of the result buffer. Each worker reads its filter
  once and needs no replica. `activation_slots` reports one for this
  schedule. The right tap can repair even positions as soon as the left
  reader releases them, while the center tap reads odd positions.
  `filter_slices_in_flight` limits the filter stream to one outstanding
  slice so its page requests leave room for the activation reads.
  Stores wait for the final filter slice to retire.
  On 14×14 inputs with complete strips, `halo_row_pixels` is 16.
  A single gather brings in all three horizontal taps. The row starts
  with a zero, followed by 14 contiguous pixels and one unused slot.
  The seven-step REPLAY skips the seam and publishes two filter panels.
  Odd input widths keep the ordinary edge repairs.
* For a single LHS row, `broadcast_lhs` selects the hardware MVMUL
  broadcast mode. The worker unpacks a single row, packs one row and
  restores the 8-row configuration before the next kernel.
* The packer writes adjacent 8×16 tiles directly into the final row
  layout in L1. The first depth slice overwrites the accumulator.
  Later slices add FP32 results in order with [`Pack_L1_Acc`](https://github.com/tenstorrent/tt-isa-documentation/blob/main/TensixTile/TensixCoprocessor/Packers/Accumulation.md).
  The worker writes one contiguous range per output row and restores
  the pack and unpack settings for the next kernel.
* For NCHW to NHWC and reverse transposes with 2 to 64 source planes,
  a tiled loop reads consecutive values from each plane and writes the
  interleaved output. The compiler requires at least 16 values per
  plane and uses the general path for sharded transposes.
  A unit-stride 1×1 convolution can read an eight-pixel strip in one
  transfer when the input channels match the local pitch. For a resident
  RGB input with a 7×7 kernel, stride two, padding three and an output
  width divisible by eight, neighboring windows share horizontal reads.
  An interior strip reads 483 floats for eight 147-element patches.
  Splitting the last kernel row preserves the 128 + 19 reduction order.
  For 64-output normalized RGB stems up to 224 input pixels wide,
  the compiler can select [`rgb_stem`](../../src/extensions/sonic/include/sonic/blackhole_stem.hpp)
  on a single chip. Each worker keeps seven padded rows in a 19,712-byte
  ring (`patch_cache_bytes`). Five rows survive each vertical stride.
  It loads the 40 KiB padded filter and 1 KiB of normalization parameters
  once, applies the same two reduction slices, and stores up to 96
  complete output pixels per block.
  For an eligible private stem followed by 3×3 max pooling,
  [the paired kernel](../../src/extensions/sonic/include/sonic/blackhole_stem_pool.hpp)
  splits complete rows across workers, multicasts parameters within
  a column, and exchanges the halo rows for pooling. The unpooled
  activation stays in local scratch. `fused_pool_index` identifies
  the paired pool and `pool_halo_bytes` reports the halo size.
  If the batch exceeds seven convolution rows per worker, the compiler
  can split it into two waves at an image boundary. Each wave reuses
  the same row cache after its neighbors finish reading the halos.
  The waves can differ by one image. On 130 workers this covers up to
  16 images with a 112-row convolution result per image.
  When a private transpose reads a contiguous NCHW graph input and
  every worker owns at least two output rows, the two gather harts
  can read the three original planes directly. Workers exchange edge
  rows in L1. The plan records the eliminated transpose under
  `fused_interleave_index`. Each vertical step moves the patch base
  by 42 FP32 words. This retains five of seven rows, so the gather
  harts only expand two new rows. At image and worker boundaries they
  rebuild all seven. The unpacker handles the half-vector offset on
  alternating rows and streams ten K tiles together. Math and pack
  still round after tile eight. The SFPU keeps its configuration
  across a whole pooled row and compares taps in their original order.
* For 3×3 stride-one convolutions with one pixel of padding, the
  [row kernel](../../src/extensions/sonic/include/sonic/blackhole_image.hpp)
  can cache eight pixels and two neighbors. All three horizontal taps
  share the window. This works at widths of at least eight pixels with
  128, 256 or 512 input channels within a 96 KiB scratch limit.
  When a strip crosses a row boundary, the left tap needs a zero before
  the second row. The center tap restores the last pixel of the first
  row. The right tap masks the first pixel of the second row. This
  preserves the flattened tile count and works across batch boundaries.
  `ZEROACC` and the packer fill padding in 128-float units.
  The compiler caps the window allocation at the number of eight-row
  strips the busiest worker can own. `patch_cache_bytes` reports this
  storage within kernel scratch.
* [Dense FP32 loops](../../src/extensions/sonic/include/sonic/blackhole_pointwise.hpp)
  can use the Tensix special function unit (SFPU) for add, subtract and
  multiply. The [instruction generator](../../src/extensions/sonic/include/sonic/blackhole_vector_isa.hpp)
  records the first group of 64 values and uses `REPLAY` for additional
  groups in a strip of at most 512. The packer writes back into the left
  L1 buffer. Multiplication uses a negative zero addend to preserve the
  sign of zero. Unsupported shapes keep the scalar traversal.
* [Channel fusion](../../src/extensions/sonic/include/sonic/blackhole_channel_plan.hpp)
  combines a trailing bias with a scale, activation or both. A single
  chip can include the preceding centering and division by a channel
  vector. The kernel caches the reciprocals and evaluates each FP32
  operation separately. Large denominators that need numerator rescaling
  use the scalar path. A fused SFPU ReLU tests the FP32 sign and
  magnitude together to keep negative zero and NaNs intact.
* With a private `sqrt(variance + epsilon)` feeding a normalized channel
  kernel, a single-stage plan can prepare one reciprocal vector per
  forward pass. The compiler requires a channel vector and a scalar
  supplied directly as inputs. Consecutive `prepare_norm` kernels
  share a final barrier and rotate `first_worker` across the grid to
  balance short vectors. The planner charges each preparation only for
  the increase in the longest worker's firmware time. The report still
  counts each transfer and all arithmetic. The `prepared_inverse`
  consumers reuse the values across row teams. Visible or shared
  intermediate results keep the original computation.
* A private NHWC convolution followed by this inference BatchNorm
  can run as one [output kernel](../../src/extensions/sonic/include/sonic/blackhole_normalized_image.hpp).
  The output channel count must be a multiple of 16 and there must be
  more than one output pixel. In the single-processor schedule the
  worker reuses its first filter panel after the final K slice for
  mean, prepared inverse, gain and bias.
  It broadcasts the four vectors across eight rows and replays the SFPU
  sequence across the block, keeping separate FP32 rounding steps.
  Only the final valid rows go to shared SRAM or DRAM. In
  `p["operations"]`, `conv_norm` marks the combined operation.
  `convolution_index` identifies its original producer and `index`
  identifies the final add or ReLU. `fused_ops` counts five operations
  without ReLU and six with it. Preparing the inverse remains separate.
* For sufficiently large packed `conv_norm` blocks with aligned resident
  operands, the compiler can select a
  [five-processor schedule](../../src/extensions/sonic/include/sonic/blackhole_stream.hpp).
  `riscv_cores_per_worker=5` refers to processors **inside each Tensix
  worker**. BRISC stages filters and stores results. NCRISC gathers
  activations. TRISC0 unpacks operands, TRISC1 issues matrix instructions
  and TRISC2 packs results. TRISC0 applies the SFPU epilogue after the
  matrix and pack queues drain. The compiler emits the geometry and
  indexing reciprocals into the same firmware image as the other layers.
  Consecutive stream convolutions share a single launch of the four
  helper processors. BRISC initializes both Dst semaphores once,
  publishes each job with a new sequence number, and waits for all four
  acknowledgments before reusing the scratch. Before any ordinary
  kernel runs, BRISC resets the helpers to reclaim the Tensix queues.
  `buffer_slots=2` selects two operand slots in the kernel scratch union.
  `noc_transaction_ids` lists the two IDs reserved for each of the
  activation, filter and output transfers. NCRISC and BRISC publish a
  sequence number once the NoC accepts a slot's requests. TRISC0 waits
  for that slot's reads before unpacking, so the next slot can fill
  concurrently. TRISC2 checks that a previous store has finished before
  overwriting its result slot. BRISC drains both output IDs before
  returning. Hardware semaphores protect the destination registers.
  TRISC1 and TRISC2 each run one call per 128-word depth slice.
  With a local filter and at most 64 output columns, TRISC0 can
  unpack several slices in one call. It stops at the end of the
  contiguous activation group or the end of K, whichever comes first.
  Tiled inputs require separate calls because the row layout changes
  at each slice boundary.
  The [matrix kernel](../../src/extensions/sonic/include/sonic/blackhole_split.inc)
  records REPLAY sequences on the first slice. Nested hardware loops
  (MOP) reuse them on later slices, including a shorter final slice.
  Each group holds up to four 16×16 filter panels in SrcA and up to
  eight 8×16 activation strips in SrcB. Both sources have two banks.
  TRISC0 can refill one bank while TRISC1 reads the other.
  TRISC1 walks every strip and panel before advancing TF32 fidelity.
  Six or more independent output tiles in the group hide the
  [five-cycle Blackhole destination hazard](https://github.com/tenstorrent/tt-isa-documentation/blob/83f27dc43260e51753bfe8e69b7e61997218fe3c/TensixTile/TensixCoprocessor/Dst.md#blackhole).
  Each accumulator receives the same sequence of depth tiles and
  fidelity phases. The last MVMUL of a depth tile releases both banks.
  Each half of Dst holds up to 256 FP32 rows and has its own semaphore.
  TRISC2 can pack one half while TRISC1 computes into the other.
  [Activation groups](../../src/extensions/sonic/include/sonic/blackhole_stream_layout.hpp)
  can span multiple slices. `activation_pitch` counts FP32 words per row
  in a 64 KiB input slot. A group holds up to 1,024 words per row.
  When the entire reduction fits, consecutive panels with the same
  row interval reuse one gather. The producer waits until the last
  use before overwriting the slot. The planner bounds
  outstanding requests even for gathers that cross pages or kernel rows.
  For replicated filters, private scratch holds the four
  normalization vectors for the worker's channels
  (`resident_norm_bytes` per worker). For fused
  layers with 4,096 or more output channels the parameter stride cannot
  fit the unpacker, so the compiler stages individual panels instead.
  Sharded, spilled and unsupported blocks retain the regular kernel.
* The stream reserves 104 KiB of result scratch per worker. With
  `defer_stores=true`, the worker appends each block to that scratch,
  including padding to a whole eight-row strip. The grid finishes
  all operand reads before BRISC writes the completed blocks to
  shared SRAM. This avoids contention between readers and writers.
  The compiler uses this schedule for staged filters and channel
  teams when the busiest worker needs at most 208 tiles of 8×16 FP32
  values. For teams the bound uses the smallest team, since its
  workers cover the most spatial strips. The barrier lets every team
  finish reading the same input pixels before stores start.
  Otherwise two 64×128 slots in the same scratch overlap calculation
  and stores. Normalization parameters have separate double buffers.
  For eligible layers the planner tries aligning worker boundaries to
  a complete column of strips. A positive `cut_strips` counts tiles in
  one unit of work. An aligned cut can save repeated operand reads,
  at the cost of assigning extra tiles to the busiest worker.
* For deep convolutions, `cut_strips=0` gives each worker one rectangle
  of output pixels and channels. The compiler divides the spatial strips
  into `worker_bands` bands, then divides each band's output channels
  among an equal number of workers. This avoids restarting a gather for
  a partial column at a worker boundary. For example, eight 7×7 outputs
  with 512 channels have 49 eight-pixel strips. Thirteen bands of three
  or four strips each use ten workers per band. Two workers cover 64
  channels each and eight cover 48 each. The planner checks that every
  rectangle fits the existing buffers and charges for the busiest worker
  before comparing the schedule with linear cuts.
* Adjacent streamed convolutions can pass a private feature map directly
  through the same 104 KiB result bank. Both assign the same eight-pixel
  strips to each worker. The producer leaves up to 128 channels in the
  tail of the bank. A stride-one, unpadded 1×1 consumer unpacks those
  rows in place and writes its own results in the disjoint prefix.
  `retained_output_bytes` and `retained_input_bytes` report the same
  reservation per worker, including padding on the busiest worker.
  `retained_from` identifies the producer. This skips the shared SRAM
  store and gather while keeping the graph's arena layout unchanged.
  The planner requires a single reader, the same full grid on one chip
  and a lower combined cost after accounting for uneven strip counts.
* The [SFPU max-pool kernel](../../src/extensions/sonic/include/sonic/blackhole_image.hpp)
  combines four neighboring outputs (`pool_strip_pixels=4`) for a
  64-channel 3×3 window with stride 2 and padding 1. It reads up to nine
  adjacent pixels per input row, sharing the overlaps. The input must
  reside in shared SRAM and the output width must be divisible by four.
  The comparison order preserves signed-zero ties and NaN payloads.
* A single-stage plan can also combine a dense addition with ReLU
  (`residual_relu`). The inputs must have identical shapes and contain
  a whole number of 64-element groups. The sum must be private. A
  shortcut input can still feed other branches. For large resident
  tensors, the allocator tries aligning both inputs and the result to
  a full round of 4 KiB pages across the grid. With `local_residual`
  each worker reads and writes its own contiguous span in L1, including
  any final partial page. This eliminates operand traffic on the NoC.
  Smaller, spilled or misaligned residuals use the vector path. The
  original placement is retained if alignment would exceed capacity or
  take away space needed for a filter replica.
* [SFPU activations](../../src/extensions/sonic/include/sonic/blackhole_activation.hpp)
  support bias followed by GELU and scale plus bias followed by SiLU.
  The `sfpu_activation` field identifies these two cases. C++ generates
  a counted loop because each body exceeds the 32-word replay buffer.
  It interleaves two groups of 32 floats so each multiply-add can issue
  while the preceding group's result is pending. Temporaries reuse the
  destination registers after unpacking. Gain and bias still round
  separately. Standalone activations and unsupported combinations keep
  the BRISC activation path.

  Stock TTSim matched the scalar kernels bit for bit for 184,320 tested
  results, including signed zero, NaNs and the exponential underflow
  boundary. The scalar kernels themselves approximate GELU and SiLU.
  Partially fused multiply-add can round differently on silicon.
* The planner tries scalar channel tiles and wider SFPU tiles. A team
  loads each slice of a parameter once for its band of rows. On narrow
  inputs a fused strip can cover several complete rows. `bias_columns`
  reports the strip length in words, `channel_chain` marks a fused
  traversal, `fused_ops` counts the operations it replaces, and `sfpu`
  marks vector arithmetic. Distributed GroupNorm can retain centered
  values between variance and normalization when the largest worker
  slice fits in 64 KiB.
* [Row-local LayerNorm](../../src/extensions/sonic/include/sonic/blackhole_layer_norm.hpp)
  computes both last-axis means, centering and normalization in one
  kernel for widths up to 1,024. The worker uses the existing elementwise
  scratch buffer and preserves reduction order. The following gain and
  bias can use a separate vector strip.
* Embedding workers whose index stride reaches a cache line read one
  ID word at a time. When converting planar images to interleaved channels,
  workers can take complete cache lines from every plane.
* A single-stage spatial mean can read NHWC activations directly when
  the intervening NCHW transpose is private, the channel count is a
  multiple of 16 and there are at least four spatial positions. Each
  worker accumulates `spatial_mean_tile` adjacent channels at a time,
  visiting pixels in the original FP32 reduction order. For ResNet-50
  at batch eight this avoids writing and rereading a 3,211,264-byte
  transpose.
* When that average feeds a single packed projection, the planner
  can leave each channel strip in its producing worker's private L1.
  The [projection workers](../../src/extensions/sonic/include/sonic/blackhole_pooled_projection.hpp)
  read the other strips directly while fetching their own weight panels.
  Both operations report `pooled_projection`. This path requires eight
  rows, one strip per pooling worker, one 16-column panel per projection
  worker and resident operands. The final panel may be partial. Each
  256-element dot-product slice rounds at the same boundary as the
  ordinary product. A shared or requested mean keeps its normal storage.
* With autotuning and fusion enabled, an [image classifier](../../src/extensions/sonic/include/sonic/blackhole_batch.hpp)
  can compete with a single-stage `image_tiles` schedule. The compiler
  checks that every operation on the image path preserves independent
  batch rows. It requires a single planar image input followed by a
  transpose, shared weights, and one final rank-two output. Reducing
  over the batch axis, moving it in a transpose, using per-image
  parameters or exposing an intermediate disables this schedule.
  The largest aligned divisor of the batch size between two and eight
  defines the tile. If it wins, `batch_tiles` and `batch_tile_size`
  describe a loop in one firmware launch. For example, two tiles of
  eight can reuse the same SRAM and frozen preloads for 16 images.
  The report counts those preloads once in `batch_shared_input_bytes`.
  Input and output addresses advance by a tile while the spill arena
  stays private to each iteration. Traffic and matrix counts cover the
  complete batch, including partial DRAM stripes and shared reads.
* For evenly distributed activations whose readers agree on the row
  partition, each rank can reserve just its own band plus enough halo
  rows on both sides for all readers. The report records `band_bytes`
  for the local band, excluding the halo. Gathered results retain global
  storage.
* When a sharded key or value projection feeds only sharded attention
  and has a complete SRAM slot, the ranks can retain forwarded packets
  in two sweeps of the chain. Each band crosses each edge once. The
  report charges this all-gather to the producer. Sharding a head can
  still add traffic compared with running the head on one chip.
* For unmasked single-head attention with evenly split query strips
  and a value width divisible by 16, a producer computes scores and
  online softmax. It sends alternating packets of weights and rescaling
  factors to `value_workers` peers on the same chip. Each peer applies
  those weights to disjoint value columns in key order. The planner
  charges for the busiest role, pipeline fill and drain, packet traffic
  and a grid barrier per key block. Zero peers selects the original
  one-worker traversal.

The compiler excludes plans that fail allocation. Firmware size becomes
known at link time. If the selected image exceeds L1, Sonic excludes that
policy and repeats the compile-time choice. The final report marks these
candidates with `rejected="l1_bytes"`. Compilation fails if no schedule fits.
The search covers a bounded set of policies. It does not exhaust all
possible partitions or optimize throughput across independent requests.

#### Reading a score

For each materialized operation, the [cost model](../../src/extensions/sonic/include/sonic/blackhole_cost.hpp)
uses integer arithmetic and rounds transfer times up.

```text
tile     = max(mma_cycles, replay_words_per_mma × scalar_cycles)
compute  = peak tile MMAs on a worker × tile + scalar work per worker × scalar_cycles
DRAM     = busiest bank bytes / dram_bytes_per_cycle
NoC      = busiest endpoint bytes / noc_bytes_per_cycle
Ethernet = busiest directed link bytes / ethernet_bytes_per_cycle
sync     = synchronization events × sync_cycles + acknowledgments × ack_cycles
firmware = ceil(extra firmware cycles × firmware_percent / 100)
score    = max(compute, DRAM, NoC) + Ethernet + sync + firmware
```

The [firmware estimate](../../src/extensions/sonic/include/sonic/blackhole_firmware.hpp)
prices work outside the overlapping resource limits. The host C++26
compiler evaluates it for every candidate before selecting a schedule.
It uses the emitted loop structure, shapes and placement. No simulator
or runtime profiling step is required.

* Grid dispatch includes tag invalidation, partition setup and the
  arrival and release levels of the grid barrier. A full 130-worker
  grid has three events per barrier, two arrivals followed by one
  multicast release. Candidate scores count preload barriers before
  the winning schedule merges tagged waits.
* Products pay for panel packing, blocking transfers and depth slices.
  An implicit convolution also gathers image patches. Reusing a window
  avoids repeated address calculations for individual pixels. For packed
  filters, the model estimates a local SRAM copy on the busiest worker.
  With direct row unpacking, the worker handling a short final strip
  must also zero all its missing rows before the next barrier.
  The local search compares five-processor block shapes using the
  longest of input, compute and output work plus startup and drain.
  Once adjacent layers agree on a layout, the compiler revises each
  policy's score before choosing the winner.
  The compiler counts expanded instructions on each TRISC after worker
  cuts and rounds the busiest queue's words per tile MMA up. For example,
  one 32×128 by 128×128 block has 256 tile MMAs. At four phases,
  TRISC0 issues 592 instructions for the operands and Z resets,
  TRISC1 issues 1,024 MVMULs and TRISC2 issues 256 PACRs.
  This gives `replay_words_per_mma=4`. Each of the 64 filter panels
  needs 16 transfer beats, which sets a separate throughput floor.
  For 1×1 and stride-one sliding windows with private filters, the
  policy score counts the matrix pipeline once in the compute limit.
  It estimates controller work at 64 cycles per SRAM command, using
  pages for contiguous transfers and rows for scattered stores.
  Gathers can overlap the local work after filling the first window
  row. Pipelined stores pay for the last block. Deferred stores pay
  for a grid barrier and the full drain. For streamed filters the
  two input ports can overlap up to half the transfer budget, bounded
  by the exposed input time. A staged filter with only one slice in
  flight instead pays for serialized endpoint service. These are
  estimates of available overlap. Queue contention or late operands
  can prevent a kernel from achieving it.
  For sustained streams (at least 1,024 tile MMAs per worker on average),
  the model also charges for issuing staged filter requests. It counts
  one command per 4 KiB of each 16-column panel, rounding up, and four
  normalization reads per block. A private filter avoids those repeated
  requests. This threshold is a tuning heuristic.
  Count multicast traffic
  once per destination when comparing delivered NoC bytes.
* When each chip receives a single eight-row strip of a matrix, its
  column workers read the same rows. The estimate charges the queue at
  the shared SRAM page owner. Streaming packed panels directly from DRAM
  can win because blocking reads overlap endpoint service.
* Elementwise kernels pay per strip and per value. A broadcast can
  shorten a strip. A transpose or reduction with a large stride can
  replace contiguous loads with individual cache lookups. The model
  distinguishes scalar math from vector setup and drain.
* FlashAttention uses the busiest query worker's visible key blocks.
  When a team splits the value columns, the slower of the score and
  value loops determines steady-state time. The first and final
  packets also contribute to elapsed time.
* Graph reports include `serial_commands`, the estimated number of
  Ethernet commands on the critical path, including replies. Halo
  exchanges use two rounds of adjacent links. Group reductions use
  the longer arm of the route. `controller_copy_bytes` counts local
  SRAM copies by stage forwarding controllers. The `commands` and
  `wire_bytes` totals still include every active link.

The row kernel counts 15 issued words per tile including replay.
The single-row broadcast variant counts seven. The five-processor
schedule estimates 11 unpack words per tile. The unpacker issues
eight row reads and one replay per strip. The filter read, row reset
and next depth step are shared across one to eight strips. Four
parallel math replays cover all strips. The estimate uses three strips
per panel and rounds up the shared work. For image windows,
`packer_zero_tiles` counts the estimated padding tiles, charged at
20 work units each. The planner accounts for the specific bands
repeated by worker cuts on one chip and on equal, row-aligned shards.
Other shard layouts use the mean window cost. A scalar read through
`io.get` costs one 64-byte cache line per worker.
The model assumes the instruction stream can overlap matrix execution.
It charges 23 setup and restore work units per depth slice per block
for the five-processor kernel and per output tile for the regular kernel.
A strided pack costs ten additional units. Adjacent columns
can share some of this work. The scalar traversal charges
for all lanes of each tile it packs and accumulates, including the
ones that hold padding. Other paths have zero replay
words per MMA. Device stalls, routing contention and imperfect overlap
can increase actual costs. In particular a preload barrier can serialize
memory access and arithmetic even when the model uses their maximum.

For SFPU strips the `scalar_ops` term includes estimated instruction
issue on the busiest worker. A binary strip costs 72 fixed work units
plus 10 per 64 values. A scale and bias cost 88 plus 14 per group,
and normalized scale and bias cost 112 plus 22 per group. Fused vector
ReLU adds two fixed units plus ten per group. For bias and GELU, the
whole strip costs 84 plus 139 per group. For scale, bias and SiLU it
costs 100 plus 108 per group. The latter two formulas count the
generated instructions (136 or 105), two loop instructions and one pack
per group. Fixed costs estimate setup and restoration.
The model prices scalar activations and parameter preparation separately.
Variable device stalls and exceptional scalar fallback costs are excluded.

For `conv_norm`, the model charges 112 setup units per output block
and 24 per eight-row strip, averaged over participating workers. It
charges the busiest tile count for arithmetic, with two 64-value groups
per tile at 22 units each, or 32 with ReLU. A partial final strip still
executes all eight rows. Each block fetches the four parameter vectors
once, including repeated reads when a worker boundary splits a panel.

The graph sums **operation scores**. It also sums each component across
operations, so different layers can have different limiting resources.
`max_mma_per_core` for a graph sums the operation peaks. The busiest
worker can change from one operation to the next. `idle_mma_slots` counts
unused tile slots relative to each operation's grid and busiest worker.
`links` lists active directions by logical stage. Match them to physical
ports with `run.plan["routes"]`. Graph-level `busiest_link_bytes` is the
maximum cumulative wire traffic over those directions.

| Optional rate override | Default | Unit |
| --- | ---: | --- |
| `mma_cycles` | 4 × `fidelity_phases` (16 by default) | estimated cycles per 8×16×16 tile MMA |
| `scalar_cycles` | 1 | cycles per scalar work unit |
| `dram_bytes_per_cycle` | 48 | bytes per bank per cycle |
| `noc_bytes_per_cycle` | 32 | bytes per endpoint per cycle |
| `ethernet_bytes_per_cycle` | 20 | bytes per directed link per cycle |
| `sync_cycles` | 32 | cycles per blocking event |
| `ack_cycles` | 128 | cycles per Ethernet acknowledgment |
| `firmware_percent` | 100 | percent of the estimated extra firmware work |

Pass any subset as `performance_model` to `mosaic.compile`,
`mosaic.compile_graph` or `mosaic.evaluate`. Use positive 32-bit integers.
The two synchronization rates and `firmware_percent` may also be zero.
The effective rates appear in `p["rates"]`. Changing rates without enabling
tuning rescores the default schedule. Cached evaluation includes the rate values and tuning flag in its key.

Use `performance_model={"firmware_percent": 0}` to restore the original
bandwidth and issue score. With tuning enabled this can change which
schedule wins. To isolate the prediction change, keep `autotune=False`
and use the same graph and target for both builds. The firmware term
appears in `p["firmware_cycles"]` and in each graph operation and
scored candidate. The compiler rounds and sums the individual operations.
Cycle totals saturate at the maximum unsigned 64-bit value.
For example, at an assumed 1 GHz, divide `p["estimated_cycles"]` by
1,000 for microseconds or by 1,000,000 for milliseconds.

Tile counts include edge padding and causal FlashAttention skips. The
[traffic model](../../src/extensions/sonic/include/sonic/blackhole_traffic.hpp)
follows packet windows, ACKs, forwarding, halo exchanges and reductions.
The [local estimates](../../src/extensions/sonic/include/sonic/blackhole_estimate.hpp)
approximate partial blocks, SRAM locality, scalar work, synchronization and
accesses to the eight DRAM banks. They exclude compilation, host packing
and transfers, instruction fetch, routing contention and launch time.
The loop budgets are approximate. Cache conflicts, short tails, bank
queueing and data-dependent fallback paths can change the result.
Compare `run(profile_path=...)` counters against the selected plan to
check the predicted work. Hardware timing still requires a device run.

Two specialized schedules have separate reports.

* `scope="gemm"` compares streaming, single-operand panels and both
  whole-operand cache orders that fit the L1 limit. The model counts
  padded transfers and 16 KiB bursts. A single blocking endpoint
  serializes command issue, payloads and matrix work. The firmware
  term includes this serialization and the traversal loop. For 8×256
  by 256×16, caching reduces the number of reads from 32 to two for
  the same 24,576 bytes. The corresponding compiler estimates are
  5,162 and 1,842 cycles.
* `scope="v4_projections"` reports entries such as
  `p["projections"]["gate"]["batch"]` for one projection invocation on
  one chip. The [projection search](../../src/extensions/sonic/include/sonic/blackhole_v4_cost.hpp)
  chooses worker counts for both single-token and eight-row execution.
  It scores producers and consumers of resident inputs together and
  requires each mode to score at least as well as its baseline. The decoder
  has no single static score because cache lengths and expert routes vary.
  These specialized assembly projections retain their own issue and
  bandwidth model. `firmware_percent` has no effect on their scores.

#### Full-size Galaxy example with firmware costs disabled

Compiling the [standard model-zoo cases](../../tests/mosaic/backends/sonic/test_blackhole_zoo.py)
with `firmware_percent=0` produced these scores for one forward pass. All
four builds targeted Galaxy. Active chips count the stages in the selected
program. Exact scores can vary with tensor placement in the DRAM banks.

| Model | Selected policy | Active chips | Baseline cycles | Tuned cycles | Tile MMAs |
| --- | --- | ---: | ---: | ---: | ---: |
| BERT | `fused_stage` | 1 | 11,674,838 | 1,519,720 | 5,455,872 |
| BERT QA | `fused_stage` | 1 | 11,696,248 | 1,532,099 | 5,456,640 |
| ResNet-50 | `conv_norm` | 1 | 8,727,214 | 606,503 | 2,072,704 |
| VAE decoder | `fused_shards` | 32 | 40,809,426 | 7,439,280 | 615,825,408 |

The first three programs avoided inter-chip transfers. The VAE kept
160 of 162 operations distributed. For 4,096 queries, each chip uses
16 FlashAttention teams of one producer and seven value workers. This
raises participation from 16 to 128 workers per chip and halves the
busiest worker's tile count from 16,384 to 8,192. The attention score
falls from 1,507,840 to 395,008 cycles including the extra NoC traffic
and 256 grid barriers per chip.

The full-size host comparison uses synthetic weights and a functional
model of device arithmetic with truncated TF32 matrix inputs and FP32
fused multiply-add. The checks compare logical inputs after undoing
any weight repacking, the output bytes, tile MMAs and DRAM traffic.
The per-bank estimate for embeddings uses consecutive table rows.
The actual token IDs change the bank distribution.

A transport-only check on stock 32-chip TTSim matched the predicted
1,074,216,960 payload bytes and 1,076,504,544 wire bytes on all 62 directed
links. The probe ran one controller per chip and skipped tensor arithmetic.
The 5,890 ordered transfers were unchanged. Hardware timing is still needed
to verify a speedup.

#### Comparing the model with a roofline

Use `p["issue_roofline"]` for a peak-throughput calculation. At maximum
throughput each matrix pipe accepts one independent MVMUL per cycle.
A tile requires `fidelity_phases` MVMULs. The planner separately uses
`rates.mma_cycles` to rank schedules. Its default of 16 cycles for a
four-phase tile includes a throughput penalty, so that score gives
a different ceiling. The compiler evaluates both sets of limits at
compile time.

* `cores` counts all matrix pipes on the chips the program uses.
  `matrix_cycles` divides the issued MVMULs evenly across these pipes.
  `placed_matrix_cycles` respects each operation's chosen workers.
  `busiest_matrix_cycles` sums the slowest worker's matrix work per
  operation. These are optimistic issue times with operands ready.
* `dram_cycles` divides scheduled reads and writes by the active
  chips' aggregate bank rate. `cycles` is the larger of this time and
  `matrix_cycles`. `noc_cycles` uses uniform endpoint traffic at the
  configured NoC rate. `with_noc_cycles` takes the maximum of all three.
  Real routes, concurrent transfers and dependencies can raise the time.
* For a graph session, `forward_issue_roofline` excludes the reads
  performed during initialization. Matrix work is unchanged. The
  original `issue_roofline` includes the initial reads.
* For a selected `bfp8_b_folded` schedule, the compiler counts
  [NoC deliveries](calibration.md#counting-noc-deliveries) using the
  final shard geometry. The matrix bounds use the reported `mvmul`
  counts, including LoFi average pooling. The busiest-worker bound sums
  `max_mvmul_per_core` across operations.

For example, ResNet-50 with eight 224×224 inputs needs 65.427 GFLOPs
of useful matrix work. One 130-worker chip at an illustrative 1 GHz
and four phases can issue 130 × 4,096 / 4 = 133,120 FLOPs per cycle.
The useful compute floor is 491.49 µs per batch. The compiled graph
issues 16,014,208 tile MMAs including padding, raising the issue floor
to 492.75 µs. The busiest workers raise the matrix time to 527.47 µs.
For another schedule, read its counts directly from the compiled plan.

```python
p = forward.plan["performance"]
peak = p["forward_issue_roofline"]
clock_hz = 1_000_000_000
for key in ("matrix_cycles", "dram_cycles", "noc_cycles", "with_noc_cycles"):
    print(key, peak[key] * 1e6 / clock_hz, "µs")
```

For general graphs and compact GEMM, `p["roofline"]` contains the
[compile-time lower bounds](../../src/extensions/sonic/include/sonic/blackhole_roofline.hpp)
for that same schedule and its estimated DRAM traffic. Each graph
candidate also has its own roofline. A smaller score is better.

```python
roof = p["roofline"]
traffic = p["dram_read_bytes"] + p["dram_write_bytes"]
if traffic and p["estimated_cycles"]:
    print("Tile FLOP per DRAM byte", roof["tile_flops"] / traffic)
    print("Model cycles per ideal placed cycle", p["estimated_cycles"] / roof["placed_cycles"])
```

One tile MMA accounts for 4,096 issued FLOPs, including padding and
counting a multiply-add as two FLOPs. This measure excludes scalar work.
With the default rates a Galaxy has an assumed ceiling of
32 × 130 × 4,096 / 16 = 1,064,960 tile FLOP per model cycle. The raw
DRAM ceiling is 32 × 8 × 48 = 12,288 bytes per cycle. Their ratio is
86.67 FLOP/byte. The raw roof is bandwidth-limited for BERT, QA and
ResNet-50 and compute-limited for the VAE.

* `system_cycles` takes the larger of `system_compute_cycles` and
  `system_dram_cycles`, allowing the whole graph to balance perfectly
  across the entire target. `system_noc_fed_cycles` also bounds the
  busier of the two DRAM ports, averaged over all banks and chips.
  With one port per bank this allows 8,192 bytes per cycle on Galaxy.
  With two balanced ports, the raw DRAM ceiling still applies.
* `active_cycles` restricts the raw roof to launched chips.
  `placed_cycles` sums each operation's raw roofline time at its chosen
  chip and worker counts. These floors still assume perfect balance.
* `with_hotspots_cycles`, `with_scalar_cycles` and `with_noc_cycles`
  successively restore the busiest worker and bank, scalar work and NoC
  pressure. Add `p["ethernet_cycles"]`, `p["sync_cycles"]` and
  `p["firmware_cycles"]` to the last value to recover the
  full score. The differences depend on this order because local resources can overlap.

The tables below compare the earlier resource-only estimates at
[`b8128d1`](https://github.com/arakhmati/composit/commit/b8128d1)
with their predecessor, both with firmware costs disabled.
At an **illustrative 1 GHz**, one model cycle is 1 ns. The raw system
floor uses all 32 chips. The placed floor uses the chosen placement.
The previous estimates use [e5e517e](https://github.com/arakhmati/composit/commit/e5e517e8902a70b15d97d2f6c3b0a5c931bd8093)
with the same logical inputs, tile counts and rates.
A hardware benchmark is needed to determine the actual latency.

| Model | FLOP/byte | Raw floor (µs) | Placed floor (ms) | Previous (ms) | Resource estimate (ms) | Estimate / placed floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BERT | 65.45 | 27.79 | 0.907 | 1.520 | 1.520 | 1.68× |
| BERT QA | 65.54 | 27.75 | 0.907 | 1.532 | 1.532 | 1.69× |
| ResNet-50 | 82.33 | 8.39 | 0.380 | 0.665 | 0.607 | 1.60× |
| VAE decoder | 397.99 | 2,368.56 | 2.445 | 7.439 | 7.439 | 3.04× |

ResNet-50 fuses BatchNorm into 53 convolutions, including 33 with
ReLU. Each worker writes its final block once. Removing the separate
normalization passes reduces modeled synchronization time from
60.416 to 33.280 µs. DRAM reads stay at 103,112,592 bytes per forward
and writes at 4,000 bytes. The host functional check reproduced the
previous output byte for byte.

The compiler reduced the shared arena from 151,552 to 81,920 bytes
per worker. The new plan uses 144,384 bytes of scratch, 8,896 of state,
16,384 of stack, 64 for completion and 51,968 for the linked image.
The total L1 reservation fell from 339,264 to 303,616 bytes per worker.
The logical DRAM layout still spans 103,112,384 bytes.

The NoC columns below sum modeled traffic, in decimal megabytes.
Gap closed compares each estimate minus its own placed floor.

| Model | Previous NoC (MB) | New NoC (MB) | Forward time saved (µs) | Remaining gap (ms) | Gap closed |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT | 4,127.40 | 4,127.40 | 0.000 | 0.612 | 0.0% |
| BERT QA | 4,127.89 | 4,127.89 | 0.000 | 0.625 | 0.0% |
| ResNet-50 | 1,800.44 | 1,605.12 | 58.648 | 0.227 | 20.4% |
| VAE decoder | 344,664.33 | 344,664.33 | 0.000 | 4.994 | 0.0% |

The following breakdown attributes that remaining gap in **microseconds**
using the order above. The scalar column includes vector work and
instruction overhead. These components are estimates under the overlap
assumptions of the cost model.

| Model | Worker and bank imbalance | Scalar and vector | NoC | Ethernet | Synchronization |
| --- | ---: | ---: | ---: | ---: | ---: |
| BERT | 54.4 | 424.1 | 18.4 | 0.0 | 115.5 |
| BERT QA | 54.1 | 437.0 | 17.7 | 0.0 | 116.2 |
| ResNet-50 | 33.9 | 157.8 | 2.0 | 0.0 | 33.3 |
| VAE decoder | 203.9 | 1,546.3 | 630.4 | 1,377.8 | 1,235.8 |

### Model zoo checks

The [model tests](../../tests/mosaic/backends/sonic/test_blackhole_zoo.py)
compile standard output shapes for Galaxy and compare smaller, complete
graphs against PyTorch. The measured counts below are for the smaller
single-chip runs with synthetic weights. Each wrote only its final output
to DRAM.

| Model | Standard output compiled | Output simulated | Tile MMAs | DRAM bytes read | DRAM bytes written |
| --- | --- | --- | ---: | ---: | ---: |
| BERT | 1×128×768 | 2×7×16 | 64 | 45,052 | 896 |
| BERT QA | 1×128×2 | 2×7×2 | 66 | 45,316 | 112 |
| ResNet-50 | 1×1000 | 1×7 | 182 | 37,068 | 28 |
| VAE decoder | 1×3×512×512 | 1×3×8×16 | 7,256 | 2,520,972 | 1,536 |

```bash
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_{attention,ops,pipeline,sharding,spatial,zoo}.py
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_{isa,tuning,packing,patch,classifier,bias_tiles,flash_sharding,flash_teams}.py
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_{channels,layer_norm,vector,vector_relu,residual,prepare_norm,conv_norm,preload_lifetime}.py
```

## Profile Sonic on stock TTSim

Pass `profile_path` to a compiled graph, GEMM, decoder or decoder session.
Sonic builds separate instrumented firmware on first use. The default
firmware omits profiling instructions. For example, after compiling `run`
in the [GEMM setup](../../README.md#run-a-gemm-on-simulated-blackhole),
inspect the counters as follows.

```python
import json
from pathlib import Path

path = Path("gemm.json")
output = run(profile_path=path)
report = json.loads(path.read_text())
for phase in report["phases"]:
    print(phase["name"], phase["totals"]["mma"], phase["totals"]["dram_read_bytes"])
    print(phase["scheduled_cores"], phase["available_cores"])
    print(sum(core["mma"] > 0 for core in phase["cores"]))
    for link in phase["links"]:
        print(link)
```

The [Sonic profiler](../../src/mosaic/backends/sonic/blackhole_profile.py)
reads a fresh L1 counter record from each participating Tensix worker
after completion. A split convolution updates the same MMA counter
from TRISC1, with exclusive ownership until the worker rejoins BRISC.
The JSON has totals for the run and for each phase. General graphs
produce a single `graph` phase. V4 emits three phases per batch.

* `cores` lists every available core by chip, local core index and translated
  NoC coordinates `x` and `y`. Use `scheduled` to distinguish idle cores
  from workers running scalar operations or barriers with zero MMAs.
  `scheduled_cores` and `available_cores` give the phase counts. `chips`
  aggregates counters by physical chip ID.
* `mma` counts 8×16 by 16×16 tile multiply-accumulates including padded
  tiles. The profiler reads the phase count from the firmware header
  and reports `mvmul = fidelity_phases × mma`. A V4 projection contributes
  `(K/16) × (N/16)` tile MMAs for a batch of one to eight rows.
* DRAM requests and bytes count device transfers, with byte totals per
  bank. They include KV cache and compressor traffic. Host uploads,
  validation reads and on-chip SRAM transfers are excluded.
* `links` lists directed Ethernet transfers by chip and port. Sonic checks
  TX and RX commands against the [peer metadata](../../src/mosaic/backends/sonic/blackhole_links.py).
  `bytes` includes ready trailers and padding. `payload_bytes` excludes
  them. `acknowledgments` counts zero-payload replies within each link's
  `commands`, even if a link also sends data. `ethernet_ack_commands`
  sums these replies across links. TX and RX totals describe the
  same transfers, so use one direction when summing bytes. The profiler
  does not measure physical framing or retries.
* `host_relays` lists logical activation copies once each, with source and
  destination instance and chip. A host copy has no simulated Ethernet port.
* `steps` is simulator progress sampled in batches of up to 256 steps.
  `wait_wall_ns` measures the host wait including polling and instrumentation.
  It excludes compilation, uploads, host relays and counter readback.

For a custom one-core GEMM chain use `run.link_firmware(receive=rx, send=tx, profile=True)`
with `SonicDevice(library, chips, profile_path=path)` inside an isolated
worker. Give each `wait` a phase name and wait for all chips launched together.
This one-shot kernel supports one send and one receive per chip per launch.
The [pipeline test](../../tests/mosaic/backends/sonic/test_blackhole_galaxy.py)
shows the complete launch sequence.

## DeepSeek-V4-Pro layer zero on four chips

This [specialized decoder](../../src/mosaic/backends/sonic/blackhole_v4.py)
takes four full-width residual streams per token and returns four updated
streams. It runs mHC with 20 Sinkhorn iterations around attention and
the feed-forward sublayer, RMSNorm, attention with 128 heads and sinks,
grouped output projections, routing, six hash-selected experts and one
shared expert. It supports single-token forwards, mixed prefill and decode
batches, and a decode loop with persistent KV caches. Token embedding,
later layers, vocabulary projection, sampling and loading
quantized checkpoints are outside this layer-zero experiment.

Compile `DecoderLayer()` through the same Sonic entry point as other models.
The stateful decoder has a specialized C++26 schedule and shares the
instruction generator, FlashAttention tile, assembler, device runtime
and counters. Use `target="quietbox"` for the smallest stock configuration.
`target="blackhole"` selects the same four-chip layout for this model.
`target="galaxy"` runs on chips 0–3 of the 32-chip simulator.

Allow about 3.1 GB of temporary disk for the sample's memory-mapped
weights, plus 252 MiB per additional routed expert. Also allow enough RAM
for the original arrays, simulator copies and reference.

```bash
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_{v4,requests,cache}.py
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_galaxy.py -k quietbox
```

```python
import numpy as np
import mosaic
from model_zoo.deepseek_v4 import DecoderLayer, reference, sample

block = mosaic.compile(
    DecoderLayer(), backend="sonic", target="quietbox", output_path="build/blackhole"
)
print(block.assembly_path, block.plan)
x, weights, ids = sample(seed=11)
expected = reference(x, weights, ids)
actual = block(x, weights, ids, profile_path="v4.json")
print(actual.shape, np.linalg.norm(actual - expected) / np.linalg.norm(expected))
```

### Prefill and decode

Use one session for the lifetime of the requests. It starts an isolated
worker, uploads the weights once and keeps all four chips live. Each
request ID names an independent sequence. The IDs may be strings or
integers and can arrive in any order. This example uses the same
`block` and imports as above.

```python
from model_zoo.deepseek_v4 import reference_sequence

_, weights, row = sample(seed=11, compression=True)
rng = np.random.default_rng(27)
a = rng.standard_normal((3, 4, 7168), dtype=np.float32)
b = rng.standard_normal((2, 4, 7168), dtype=np.float32)

with block.session(weights, row, profile_path="requests.json") as session:
    prompts = session.prefill({"A": a[:2], "B": b[:1]})
    assert session.lengths == {"A": 2, "B": 1}

    # The current tokens have different absolute positions, 1 and 2.
    current = session.decode({"B": b[1], "A": a[2]})
    assert session.lengths == {"A": 3, "B": 2}
    session.release("A")

    # Append to B while starting C in the released slot.
    mixed = session.step({"B": a[0], "C": b[:1]})
    assert session.lengths == {"B": 3, "C": 1}

expected = reference_sequence(a, weights, row)
actual = np.concatenate((prompts["A"], current["A"][None]))
print(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
```

* `prefill` accepts a nonempty FP32 array of shape `[tokens, 4, 7168]`
  per request. Repeat the call to append more prompt chunks.
* `decode` accepts one FP32 `[4, 7168]` state per selected live request.
  `step` accepts both shapes in one call. Each result has the same shape
  and request ID as its input. Omitted requests keep their positions.
* The [scheduler](../../src/mosaic/backends/sonic/blackhole_requests.py)
  validates all inputs before the first launch. It interleaves requests
  round-robin, preserving the order within each prompt. If the inputs
  exceed eight rows, waiting decode tokens go first. Each call returns
  after all its batches finish. Supply prompts in chunks to bound the
  amount of prefill work between decode iterations.
* `release` frees a slot. Only rows written since the new request began
  are visible. Leaving the context shuts down the worker and discards
  all slots. The profile is written on session exit. Each physical batch
  has one `generation` and three phases, each with the same ordered
  `batch` list of slot, absolute position and decode flag.

#### Mixed batches and the decode loop

One call to `step` can mix current tokens and prompt chunks. Use
`decode_loop` to repeat it. In this example A decodes while three tokens
of B's prompt run in the same four-row batch. The next iteration decodes
both requests at different positions. The example uses synthetic residuals
and a fixed expert row.

```python
b = rng.standard_normal((4, 4, 7168), dtype=np.float32)

def next_step(outputs):
    assert outputs["A"].shape == (4, 7168)
    assert outputs["B"].shape == (3, 4, 7168)
    return {"B": b[3], "A": a[2]}, None

with block.session(weights, row, profile_path="mixed.json") as session:
    session.prefill({"A": a[:1]})
    mixed, decoded = session.decode_loop(
        {"A": a[1], "B": b[:3]}, max_steps=2, next_step=next_step
    )
    assert session.lengths == {"A": 3, "B": 4}
```

The generator yields the outputs of each step. When asked for the next
iteration, it calls `next_step(outputs)` unless it reached `max_steps`.
Return `(inputs, token_ids)` to continue, or `None` to stop. The callback
can omit a paused request, release a finished one or admit a new prompt.
A complete model would run the remaining layers, sample and embed the
next tokens here. Layer zero alone cannot generate text.

For token-dependent routing, pass a mapping from vocabulary token ID to
six distinct expert indices instead of a fixed `row`. Provide weights for
the union of those experts. The token IDs select the layer's routing rows.
The caller still supplies residual states from the embedding stage.

```python
# Give expert 97 synthetic weights so the second token uses a different row.
for projection in ("gate", "up", "down"):
    weights[f"expert_97_{projection}"] = weights[f"expert_383_{projection}"]
routes = {11: row, 22: (95, 96, 192, 288, 383, 97)}
with block.session(weights, routes) as session:
    session.prefill({"A": a[:2], "B": b[:1]}, token_ids={"A": [11, 22], "B": [22]})
    current = session.decode({"A": a[2], "B": b[1]}, token_ids={"A": 11, "B": 22})
```

#### What runs together

The firmware handles up to `block.plan["batch_size"]` (eight) real rows
per batch. Each batch runs attention and routing, experts, then a residual
update. An [eight-row Tensix kernel](../../src/extensions/sonic/include/sonic/blackhole_matvec.inc)
streams each 16×16 weight tile once and applies it to eight input rows.
Activations use the layout `[columns / 16, 8, 16]` in L1. Incomplete tiles
use zero-filled lanes, which never enter the cache or network packets.
A single row uses the broadcast kernel.

The [projection kernel](../../src/extensions/sonic/include/sonic/blackhole_projection.hpp)
assigns complete 16-column strips to workers. Unless the activation is
already resident, each worker fetches it from the chip controller over
the NoC. The worker streams its own weights over the full K dimension
and returns the result to the controller. Wide projections use the
entire chip. In the one-token sample both
`attention_and_router` and `experts` issued MMAs on all 480 QuietBox cores
or 520 of the 4,160 Galaxy cores. Cache scans, routing and reductions stay
on the controllers. The final `residual` phase uses only chip 0's controller.

The shared expert and each distinct routed expert run once per batch.
Only rows that selected an expert use its output, each with its own routing
score. The savings depend on the overlap between requests' selected
experts. Within attention the firmware commits and reads KV rows in
causal order. A later prompt token cannot evict a key before an earlier
token uses it, even when both tokens share a batch.

For example, the following stock four-chip TTSim run used synthetic
weights with compression, one decode at position 1 and three new prompts
of lengths 3, 2 and 2. The eight rows selected seven distinct routed
experts using the two hash rows above. Both runs excluded the initial
prefill of the decoding request and used the same inputs and positions.

| Firmware counter | Eight single-token batches | One eight-token batch |
| --- | ---: | ---: |
| Issued tile MMAs | 24,200,192 | 3,287,552 |
| DRAM bytes read | 24,775,890,944 | 3,361,347,584 |
| DRAM bytes written | 114,688 | 114,688 |
| Ethernet sends | 96 | 12 |
| Ethernet bytes sent | 2,262,912 | 2,261,760 |

The eight outputs were bitwise identical across runs. The mixed batch
read 86.4% fewer DRAM bytes. Both runs wrote the same cache and compressor
data. The mixed batch held all eight residuals in worker L1. Packing
rows into the same Ethernet message reduced the number of sends while
moving almost the same payload.

### KV cache layout

The [firmware](../../src/extensions/sonic/include/sonic/blackhole_cache.hpp)
reserves 32 slots in DRAM bank 2 on each chip. Each slot occupies 17,045,504
bytes of address space, with a 128-row sliding window, space for 8,192
compressed rows, and three 512-element vectors for the unfinished group's
online softmax. The compiler checks that this region fits beyond the
weights. Each row is a shared 512-element FP32 vector used as both key
and value by the chip's 32 heads.

Chip 0 computes the new KV vector and broadcasts it with the query latent.
Every chip appends it to its own ring. The [rotary transform](../../src/extensions/sonic/include/sonic/blackhole_rope.hpp)
uses the request's absolute position and the layer's YaRN frequencies on the
last 64 channels. The device includes the current token, the preceding
127 tokens at most and every completed 128-token compression group.
Position zero uses a direct single-key calculation. For later positions
the controller streams up to 16 KV rows into L1 at a time for all 32
local heads. The ring and compressed history share one online reduction
per head. The learned sink initializes the maximum to its logit and the
mass to one, with zero weighted value. The [same FlashAttention tile](../../src/extensions/sonic/include/sonic/blackhole_flash_tile.hpp)
used by general graphs processes eight heads at a time. After normalizing,
the controller undoes the current rotation on the result.

With `sample(compression=True)`, chip 0 projects and pools each group
incrementally. At positions 127, 255 and so on, it normalizes the pooled
row, rotates it at the group's starting position and broadcasts it with
the current KV. The layout accommodates up to 1,048,576 tokens per request.
This is a capacity limit. The tests exercise short requests and compression
boundaries. With the original sample's weights, the session accepts up to
127 tokens and rejects a batch requiring a missing compressor before
advancing any request.

### Memory plan

The [C++26 program](../../src/extensions/sonic/include/sonic/blackhole_v4.cpp)
selects the smallest stock configuration that holds the complete FP32
routed expert layout. Each of the 384 experts requires three 7,168×3,072
matrices, totaling 94.5 GiB across the block. Two Blackholes have less
than 64 GiB usable DRAM. Four chips fit 96 experts each. Every expert
occupies 33,030,144 bytes in each of eight banks, with a separate region
for dense weights. The layout is specific to FP32
storage. Precision and residency choices change the minimum.

The firmware exports its offsets and Ethernet routes through ELF sections.
Each participating core reserves 1,478,848 bytes of L1 on QuietBox and
1,478,912 bytes on Galaxy, including code and stack. Intermediates with
disjoint lifetimes share storage. The compiler divides each packed matrix
into eight equal byte ranges aligned to 16 KiB reads, one per DRAM bank.
The host reads the per-bank offset and stripe size from the compiled
layout. Wide projections assign complete 16-column strips to workers
across banks. The narrow residual mixers have just two strips. Each
worker advances through four banks while preserving its accumulator.
The KV cache and compression bias remain in bank 2. Compile-time checks
bound both allocations.

In the first-token Galaxy example, chip 0 reads 45,285,376 bytes per
bank during attention and routing and 99,090,432 bytes per bank during
expert execution. The total weight traffic and tile MMA count are unchanged.
Hardware latency remains unmeasured.

A single residual stays on chip 0's controller. For batches of two to eight
rows, each row occupies 114,688 bytes in the existing residual buffer of
one of chip 0's workers 1–8. Those buffers survive worker resets between
projections. The controller accesses them over the NoC and the host reads
the final rows directly from L1. Residuals incur no DRAM transfers.

The [sample](../../src/model_zoo/deepseek_v4.py) supplies synthetic weights
for the active hash row (0, 95, 96, 192, 288, 383), shared expert and dense
projections. It leaves inactive slots unpopulated. Before uploading weights,
Sonic checks both ends of every compiled link against the simulator's
Ethernet boot results.

### Attention sharding

Chip 0 mixes the residual streams and computes the normalized 1,536-element
query latent and 512-element shared KV vector once. All four chips use these
two vectors. Each chip holds a contiguous slice of the query expansion
(`q_b`) and the corresponding sink weights. Each output group covers eight
heads, so a chip can evaluate four complete groups (`o_a`) locally.

| Chip | Heads | Output groups | Rows of the final projection (`o_b`) |
| ---: | ---: | ---: | ---: |
| 0 | 0–31 | 0–3 | 0–4,095 |
| 1 | 32–63 | 4–7 | 4,096–8,191 |
| 2 | 64–95 | 8–11 | 8,192–12,287 |
| 3 | 96–127 | 12–15 | 12,288–16,383 |

For a batch of B tokens, each chip multiplies a B×1,536 input by its
1,536×16,384 query matrix, runs attention, then computes four B×4,096 by
4,096×1,024 group projections.
Multiplying the concatenated groups by the local 4,096×7,168 slice of
`o_b` produces a partial output. The chips sum these 7,168-element vectors
over Ethernet. Chip 0 then updates the residual and runs the router.

Each shard's projections account for 278,528 tile MMAs per batch.
For a single token at position zero, shared projections, mixing and routing
bring chip 0 to 353,792 tile MMAs in `attention_and_router`. Across all four
chips, this phase uses 1,189,376 tile MMAs and `experts` uses 1,806,336.
The standalone call totals 2,995,712 tile MMAs and reads 3,067,609,088
bytes of weights from DRAM. Enabling compression adds 28,672 tile MMAs
per batch.

At each later position, a block of up to 16 cached KV rows costs four
groups of eight heads times 32 tile MMAs for scores and 32 for weighted
values. That adds 256 tile MMAs per chip, or 1,024 across the four chips.
The sliding window and compressed history each round up to whole blocks.

### Ethernet traffic per batch

On QuietBox both phases use the same tree. Chip 0 connects to chip 1
through ports 8 and 3, and to chip 3 through ports 2 and 5. Chip 1 connects to chip 2
through port 4 on each end. The latter two links cross boards. On the
return path chip 1 adds chip 2's partial output to its own before sending
the sum to chip 0. On Galaxy the decoder follows a chain from chip 0
through chips 1 and 2 to chip 3, using port 4 at each parent and port 2
at each child. Each intermediate chip adds its partial output on the way
back. Both topologies traverse three links in each direction when all four
chips participate.

[BRISC firmware](../../src/extensions/sonic/include/sonic/blackhole_ethernet.hpp)
moves each packet over the local NoC in chunks of up to 16 KiB and triggers
one Ethernet TXQ0 command. A port alternates between sending and receiving.
Packets share one end address in Ethernet SRAM, with a ready word that
identifies the batch generation, phase and direction. The receiver can
poll that word even when consecutive batches have different sizes.

| Rows | Phase | Outbound bytes per active link | Return bytes per active link | Sample total over three links |
| ---: | --- | ---: | ---: | ---: |
| 1 | Attention and router | 8,208 | 28,688 | 110,688 |
| 1 | Experts | 28,704 | 28,688 | 172,176 |
| 8 | Attention and router | 65,552 | 229,392 | 884,832 |
| 8 | Experts | 229,584 | 229,392 | 1,376,928 |

Each row contributes 8,192 bytes of attention input, 28,696 bytes of
expert input (7,168 FP32 activations and six scores), and 28,672 bytes
on each return path. The table includes a ready word and padding to a
16-byte boundary. A newly completed compression group adds 2,048 bytes
per outbound attention link. Existing cache rows stay local.

Both sample batches use 12 Ethernet commands. The one-row batch sends
282,864 bytes and the eight-row batch sends 2,261,760 bytes. Each hop
counts once. The expert phase skips branches with no selected expert
downstream across the entire batch. Active branches carry all real rows.
The host launches the phases and reads the final results. No intermediate
tensor goes through the host.

## Two Blackhole Galaxies with simulated Ethernet

This separate link experiment is optional. The graph compiler, profiling
and decoder examples use unmodified release libraries. For two Galaxies
with stock libraries, see [two stock simulator processes](#two-stock-simulator-processes).

Tenstorrent publishes a [32-chip build](https://github.com/tenstorrent/ttsim/releases/tag/v1.19.0).
The [local patch](ttsim-bh-x64.patch) adds a 64-chip configuration to the
[Apache-2.0 licensed simulator](https://github.com/tenstorrent/ttsim/blob/v1.19.0/LICENSE).
It presents all endpoints to one process in a synthetic PCI domain, with
a separate board ID per chassis. It retains the upstream ISA, NoC and
Ethernet transfer implementations. The patch applies only to the local
source tree in the build directory.

```bash
mkdir -p build/ttsim
curl -fL https://codeload.github.com/tenstorrent/ttsim/tar.gz/refs/tags/v1.19.0 -o build/ttsim/v1.19.0.tar.gz
echo "09f608f6d7200af568e2bb22ebfdcf263781b024a38d9c8f9845137f71616263  build/ttsim/v1.19.0.tar.gz" | sha256sum -c -
tar -xf build/ttsim/v1.19.0.tar.gz -C build/ttsim
tree=build/ttsim/ttsim-1.19.0
patch -d "$tree" -p1 < docs/blackhole/ttsim-bh-x64.patch
(cd "$tree" && ./make.py -j4 src/_out/bh_x64/libttsim.so)
export COMPOSIT_BLACKHOLE_X64_SIMULATOR="$PWD/$tree/src/_out/bh_x64/libttsim.so"
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_galaxy.py -k dual_galaxy
```

The topology follows TT-Metal's
[16×4 mesh](https://github.com/tenstorrent/tt-metal/blob/6170f5da00a48ac794f75609704222d580c298c3/tt_metal/fabric/mesh_graph_descriptors/16x4_dual_bh_galaxy_2d_mesh_graph_descriptor.textproto)
and [Rev A/B cabling rules](https://github.com/tenstorrent/tt-metal/blob/6170f5da00a48ac794f75609704222d580c298c3/tools/scaleout/src/2d_big_mesh_cabling_gen.cpp#L165-L203).
The patch removes the outer torus connections and joins the adjacent
edges on channels 2 and 3. Each adjacent chip pair has two bidirectional
links. Eight of the 216 links cross the chassis boundary.

![Two 8×4 Galaxy grids with two bidirectional links per chip pair across chassis. Chips 24, 28, 20 and 16 connect to 32, 36, 44 and 40 respectively.](../images/dual-galaxy.svg)

The [test](../../tests/mosaic/backends/sonic/test_blackhole_galaxy.py)
launches four independent rows of sixteen GEMMs. Each chip multiplies an
8×16 input by its own 16×16 matrix. Only the first chip in each row gets
its input from the host. Each following chip reads the previous result
from its local Ethernet tile. [BRISC firmware](../../src/extensions/sonic/include/sonic/blackhole_link.S)
writes the result and a ready flag to Ethernet SRAM, then triggers TXQ0.
It uses a fresh mailbox per port for a single packet. Every chip keeps a
DRAM copy for validation after the entire chain finishes.

Both directions on both channels are checked against NumPy for a total of
256 stage outputs. The test checks functional packet delivery using one-shot mailboxes.

### Two stock simulator processes

The [public API](https://github.com/tenstorrent/ttsim/blob/v1.19.0/docs/libttsim_api.md#embedding-model)
allows one simulator instance per process. An alternate test starts two
stock 32-chip instances. Each runs four eight-chip chains. The 56 Ethernet
transfers within the two instances move 512 payload bytes and a 16-byte
trailer each. A host pipe carries the four 512-byte row outputs between
instances. Those 2,048 bytes appear in the receiving profile as host relays.

```bash
python -m pytest -q tests/mosaic/backends/sonic/test_blackhole_galaxy.py -k host_relay
```
