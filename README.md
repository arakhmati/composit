# `composit`
ML framework for composing neural networks and mapping them to heterogeneous backends with as minimum levels of abstraction as possible

![tests](https://github.com/arakhmati/composit/actions/workflows/python-app.yml/badge.svg)

# Installation Instructions

Use 64-bit Python 3.15. The development environment uses PyTorch 2.15.0 and
torchvision 0.29.2 from the PyTorch CPU wheel index. Create a fresh virtual
environment if you are upgrading from an older Python version.

## Native Windows (CPU)

In PowerShell, from a checkout:

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:COMPOSIT_BUILD_PYIMMER = "0"
python -m pip install torch==2.15.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install .
python -c "import composit as cnp; print(cnp.evaluate(cnp.ones((2, 3))))"
```

Install Graphviz and put its `bin` directory on PATH to render graphs.
For both Mosaic CPU backends, install MSYS2's UCRT64 GCC package (GCC 14 or newer)
(`pacman -S mingw-w64-ucrt-x86_64-gcc` in the UCRT64 shell) and add
`C:\msys64\ucrt64\bin` to the Windows PATH. Run Python from PowerShell,
using the standard Windows Python interpreter. `CXX` can select an alternative
GCC executable. Generated libraries use `.dll` and statically link the MinGW runtime.
MSVC is not supported by Mosaic's GCC-specific generated code.

The CPU platforms workflow checks Windows and Linux package installation,
core operations, Flashlight, graph compatibility, buffer alignment, and
native compilation and execution for x86 and Sonic. Windows CI excludes
the full model zoo, OpenCL, Tracy, and the experimental `pyimmer` extension.
Mosaic requires an x86-64 processor with AVX2 and FMA.

## Ubuntu/Linux

Install Python 3.15 and pipx first. The native builds require C++26. On
Ubuntu 24.04, set `CXX` to `g++-14` before installation and in subsequent
shells that build the package or run Mosaic. The installer adds that compiler
alongside the system default. If `g++` is already GCC 14 or newer,
you can omit the export.

```bash
export CXX=g++-14
pipx install --python python3.15 poetry==2.5.3
./install.sh
```

The installer fetches native dependencies **before** building the Python package.
CPU setup does not install GPU drivers. Use `./install.sh -o` to install OpenCL
headers and the ICD loader, and install a compatible GPU vendor driver separately.
Use `./install.sh -m dev` for the existing Tracy development setup.

For a core-only installation without `pyimmer` or native setup:

```bash
python3.15 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
COMPOSIT_BUILD_PYIMMER=0 python -m pip install .
```

`pyimmer` remains enabled by default on Linux; it requires the pinned
`vendor/immer` checkout fetched by `install_native_deps.sh`. It is disabled by
default on Windows. Set `COMPOSIT_BUILD_PYIMMER=0` explicitly for portable builds.

### Running the tests on Linux

Use `./install.sh -o` for the full suite. On Ubuntu, PoCL runs the OpenCL tests
on the CPU. The native tests allocate large arrays on the stack.

```bash
sudo apt-get install -y pocl-opencl-icd opencl-clhpp-headers
ulimit -s unlimited
SONIC_USE_OPENCL=1 poetry run pytest
```

Set `SONIC_USE_OPENCL=0` to run without OpenCL. The ResNet test downloads
weights and a sample image. The Stable Diffusion tests use small seeded models
by default. Set `COMPOSIT_TEST_PRETRAINED=1` to also run the pretrained
Stable Diffusion check used in CI, which downloads weights from Hugging Face.

## PromptC contracts

Composit uses [PromptC 0.2.0](https://github.com/arakhmati/promptc/releases/tag/v0.2.0)
for development. The Python package and native backends run independently
of PromptC. In a Python 3.15 environment with Git, run these commands
from the repository root. The coverage check needs only PromptC.

```sh
python -m pip install -r requirements-promptc.txt
promptc coverage
promptc coverage --json
```

The JSON output maps each source to its prompt, including tests, scripts,
headers and C++ templates. For example, compare the
[chain rule specification](specs/src/composit/nn/chain_rule.py.prompt)
with [its implementation](src/composit/nn/chain_rule.py). Coverage
validates these descriptions without running the code.

After installing Composit in the same environment, run the executable
checks. The native audit also needs the x86-64 CPU features and C++26
compiler described above. Linux CI runs both audits.

```sh
promptc audit contracts/composit.prompt
promptc audit contracts/native.prompt
```

| Contract | What it measures |
| --- | --- |
| [Core](contracts/composit.prompt) | A shared matrix product with bias, gradients for both operands and a repeated input, and stable softmax on shifted logits |
| [Native](contracts/native.prompt) | Compile the same projection on x86 and Sonic. Change the live input and the original weight array to check frozen constants and output ownership |

The [adapter](contracts/adapter.py) runs this checkout. For instance,
the softmax case compares `[0, 1]` and `[1000, 1001]` against the same
probabilities. PromptC requires matching shapes and checks each value
against the tolerances written in the contract.

To measure only the core timing case, run
`promptc performance contracts/composit.prompt`. It evaluates an existing
32 × 64 by 64 × 16 graph 20 times after three warmups. The p95 budget
is 10 ms. The all-ones result must sum to 32 × 64 × 16 = 32,768.
This measures CPU graph evaluation, excluding compilation and startup.

See [the contribution instructions](AGENTS.md) before changing code.
Continue to run the relevant pytest suites for broader coverage.

# Why `composit`?
There are plenty of ML frameworks out there, so what's the point of this one?
The best way to answer this question is to let the reader try to add a new hardware-specific feature to an existing framework.
That could be something as small as adding a new operation and as big as implementing a backend for a whole new accelerator.
That's usually when most of the frameworks out there stop being user-friendly and start becoming very cumbersome to deal with.

The aim of `composit` is to make it easier to add new hardware-specific features. And, in general, to encourage hand-made approach
for writing neural networks. That means giving the user an ability to map a given neural network architecture to the desired hardware
and allowing the user to manually optimize during any step of the process.

`composit` is written in a way that allows it to be easily extended. Adding a new operation or a new backend means adding on top of `composit`, not to it.

`composit` is written using pure functions which helps it achieve the stated goals.

# Using `composit`
## `composit.numpy`
The main building block of `composit` is its `numpy` submodule.

This submodule allows writing computational graphs using `numpy` APIs.
It's important to note that it's not `numpy`-like, but instead it's exactly like `numpy` (with, so far, only the notable exception of `__setitem__` method of `np.ndarray`)

#### Simplest example
Here is one of the simplest examples of specifying computations using `composit`'s `numpy`:
```python
import composit.numpy as cnp
from composit.types import LazyTensor

input: LazyTensor = cnp.ones((2, 3), dtype="float32")
output: LazyTensor = cnp.exp(input)
```
The code above looks exactly the same as the one that would be written using `numpy` itself if `cnp` was replaced with `np`.
The difference is that no computations have been actually performed.
What happened instead was:
1. `np.ones` created a constant array of ones and stored it in a node
2. `np.exp` created an exponent instruction that will be used to evaluate the `output`, stored it in another node and added an edge from the node of `input` to the new node

And that is possible because every `LazyTensor` stores the computational graph, needed to evaluate it, as `graph` attribute.
But obviously having the `graph` is not always enough to know what node is the output one, so it also has a `node` attribute to specify which node corresponds to the given `LazyTensor`.
And finally, some instructions like `np.split` can have multiple outputs themselves, so `LazyTensor` has an `output_index` attribute
to handle that case.

As part of `numpy` interface, `LazyTensor` has `shape`, `dtype` and `rank` property methods.

Finally, it also has a `name` property method.

An obvious question, is "Where are these properties stored?". And the answer is that they are stored inside of the `graph`.
This will be explained in more detail later, but for now, all that is needed be to known is that 
the `graph` is a persistent version of `networkx.MultiDiGraph`. And `networkx.MultiDiGraph` allows storing the attributes on both nodes and edges.


Finally, let's evaluate the graph:
```python
np_output: np.ndarray = cnp.evaluate(output)
```

All that was needed was just a call to `cnp.evaluate`. 
Internally, it traversed the graph, skipped over the input and ran the exponent instruction using `numpy` as the backend.

A key thing to get out of this example is that `cnp.evaluate` operates on top of the tensors.
So, theoretically (and practically, as will be shown later), it can be re-written using any other backend.

#### Multi-input and multi-output example
Let's dive into another example. This time with multiple inputs and outputs.
```python
import composit as cnp
from composit.types import LazyTensor

input_a: LazyTensor = cnp.ones((5, 10), dtype="float32")
input_b: LazyTensor = cnp.random.random((10,))
input_c: LazyTensor = cnp.random.random((5, 1))
exp: LazyTensor = cnp.exp(input_a + input_b)
tanh: LazyTensor = cnp.tanh(input_a + input_c)
```

`composit` is built with visualization in mind and so the computational graph 
can be easily visualized. All that needs to be done is to pass in the output `LazyTensor`s into `visualize` function:
```python
from composit.types import visualize
visualize(exp, tanh, render=True)
```
![Example 0](docs/images/composit_numpy_0.svg)

As mentioned earlier, a tensor in the computational graph is only aware of the operations leading towards it and the visualization obivously reflects that:
```python
from composit.types import visualize
visualize(exp, render=True)
```
![Example 1](docs/images/composit_numpy_1.svg)

And so does, evaluation:
```python
# Evaluate `input_c` by simply returning the data stored in `input_c`'s node
assert len(input_c.graph) == 1
np_input_c: np.ndarray = cnp.evaluate(input_c)

# Evaluate `exp` (`exp`'s graph only has nodes need to evaluate it)
assert len(exp.graph) == 4
np_exp: np.ndarray = cnp.evaluate(exp)

# Evaluate `exp` and `tanh` (re-use common subgraph)
np_exp, np_tanh = cnp.evaluate(exp, tanh)
```

There is a lot more to explain about the internals of `composit.numpy` but it's more exciting to show what can be built on top of its APIs.

## `composit.nn` (neural networks submodule)
`numpy` by itself is not enough to build a machine learning framework.
Because a machine learning framework needs to have convolution, pool, relu, gelu and a lot of other operations.
Also, it needs to provide the user with an ability to train the network 
which means having functionality to compute the loss, run backward pass, update parameters using an optimizer, etc. 

`nn` module does exactly that.

### Adding a new operation
A new operation can be defined by simply using `wrap_as_operation` decorator around a function that runs numpy operations.

As an example, let's implement `relu`:
```python
import numpy as np

import composit.numpy as cnp

@cnp.wrap_as_operation()
def relu(input_tensor: np.ndarray) -> np.ndarray:
    return np.maximum(input_tensor, 0)

input = cnp.random.random((2, 3))
output = relu(input)
assert len(output.graph) == 2
```

That's all it takes to add a new operation.

### Training Infrastructure

`nn` module implements support for training neural networks using backpropagation with 2 functions: `chain_rule` and `optimize`

Here is an example of using them:
```python
import composit as cnp
from composit.nn import chain_rule, optimize
from composit.nn.optimize import sgd_optimizer

def model(input, weight):
    return input @ weight

def loss_function(logits):
    return cnp.mean(logits)
    
weight = cnp.random.random((32, 8))

num_iterations = ...
for iteration in range(num_iterations):
    # Forward
    input = cnp.random.random((16, 32))
    output = model(input, weight)
    loss = loss_function(output)

    # Forward + Backward (only compute the gradient for the weight)
    inputs_that_require_gradients = [weight]
    gradients = chain_rule(
        {loss: loss},
        inputs_that_require_gradients,
    )

    # Forward + Backward + Optimizer
    (weight,) = optimize(
        inputs_that_require_gradients,
        gradients,
        sgd_optimizer(learning_rate=1e-3)
    )
```


`chain_rule` has 2 arguments:
- Dictionary of forward outputs as keys and their gradients as values. Losses map to themselves.
- List of all inputs that require a gradient.
- 
`chain_rule` returns a list of gradients.
If a mapping from input to a gradient is required, it could be achieved by iterating over `zip(inputs_that_require_gradients, gradients)`.


`optimize` has 4 arguments:
- List of all inputs that require a gradient.
- List of their respective gradients.
- Optimizer function that will be used to update the input with the gradient 
- An optional argument to override the evaluate function

`optimize` returns a list of updated inputs.

`optimize` is the only place where evaluation happens and the reason why it allows to override evaluate function is
to let the user run the evaluation using a different backend.


### Layers
Finally, `nn` module also has a library of layers such as `softmax`, `multi_head_attention`, `resnet_module` that implement
those functions using `composit.numpy` and `composit.nn` operations.

All of the layers could be wrapped as an operation but that is not done on purpose within `composit` itself to reduce the number of 
primitives. However, the user can decide whether a particular function should be an operation or not and implement their own version.

## `flashlight`

`flashlight.trace` converts a PyTorch module or function into a lazy Composit
graph using `torch.export`. For example, this traces a linear layer as a
transpose, matrix multiplication, and bias addition followed by ReLU.

```python
import numpy as np
import torch

import composit as cnp
import flashlight

model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()).eval()
x = torch.randn(2, 4)
output = flashlight.trace(model, x)
np.testing.assert_allclose(cnp.evaluate(output), model(x).detach().numpy(), atol=1e-6)
```

Trace in evaluation mode. Torch tensors, parameters, and buffers are
copied into graph inputs. Passing a Composit `LazyTensor`
instead connects the existing graph without evaluating it. Tuples, lists,
and dictionaries of outputs keep their structure. Evaluate the tensor leaves
with `cnp.evaluate` or pass them to further Composit operations.

Flashlight only emits existing Composit operations. Supported cases include
arithmetic, matrix multiplication, reshaping, transposes, basic slicing,
splitting, concatenation, reductions, linear layers, activations, 2D embedding
indices, normalization, unmasked attention, ungrouped 1D and 2D convolutions
with unit dilation, and common 2D pooling configurations.

Unsupported exported operations and options raise `flashlight.UnsupportedOperation`
during conversion. Examples include grouped convolutions, attention masks,
and returning the indices of a maximum. There is no PyTorch fallback during
evaluation. The model must also be exportable by PyTorch. See the
[Flashlight tests](tests/flashlight/) for more examples.

### Dynamic input shapes

By default, `trace` returns lazy outputs for the example inputs. Pass
`dynamic_shapes` to get a callable that reuses one PyTorch export and one
snapshot of the weights. Each call builds a lazy Composit graph with concrete
dimensions for the new inputs. For example, a single trace can handle
different batch sizes and sequence lengths while keeping the feature width at 4.

```python
import torch
import composit as cnp
import flashlight

model = torch.nn.Linear(4, 3).eval()
batch = torch.export.Dim("batch", min=1, max=8)
length = torch.export.Dim("length", min=2, max=128)
run = flashlight.trace(model, torch.randn(8, 5, 4), dynamic_shapes=({0: batch, 1: length},))

assert cnp.evaluate(run(torch.randn(1, 7, 4))).shape == (1, 7, 3)
assert cnp.evaluate(run(torch.randn(3, 12, 4))).shape == (3, 12, 3)

# Two rows can use the batch-8 graph. A new sequence length needs a new graph.
x = torch.randn(2, 5, 4)
assert run.forward(x).shape == (2, 5, 3)
assert run.forward(torch.randn(4, 9, 4)).shape == (4, 9, 3)
assert run.forward(torch.randn(1, 9, 4)).shape == (1, 9, 3)

# Build and cache a graph specifically for (2, 5, 4).
assert run.forward(x, exact_shape=True).shape == (2, 5, 3)
```

Use `run(x)` to build a lazy graph for further Composit operations.
`run.forward(x)` evaluates immediately and returns NumPy arrays. It checks
the input constraints before selecting a cached graph. Each trace keeps
up to eight concrete graphs, starting with the example shape. All graphs
from that trace share the same parameters and buffers.

`forward` prefers an exact match. For eligible non-image batches, it next
looks for the smallest cached graph with enough rows and matching trailing
dimensions. Only the actual rows are evaluated, so batch reductions stay
correct. If no graph fits, Flashlight builds one for the input shapes.

Use `exact_shape=True` to require an exact match. Flashlight builds that
graph only if it is missing and can reuse it on later calls. Image operations,
inputs of rank four or higher, and operations that capture sizes such as
reshapes always use exact shapes. For grayscale images shaped `(batch, height,
width)`, pass `exact_shape=True` because their rank also fits sequence data.

Use one shape specification per input, or a dictionary keyed by argument
name. For nested inputs, `torch.export.ShapesCollection` can assign shapes by
tensor. Reuse a `Dim` across inputs to require equal sizes. Start with example
sizes of at least 2 for dynamic axes. Some models, including the tested
Transformer encoder, require `min=2` because PyTorch treats a size of 1
differently when exporting those operations.
Input structure, ranks, dtypes, and undeclared dimensions stay fixed. A
call outside the exported ranges or shape constraints raises `ValueError`.
Data-dependent output sizes and control flow that cannot be exported remain
unsupported.

## `mosaic`

Mosaic compiles fixed-shape Composit graphs for x86 CPUs and simulated
Tenstorrent Blackhole systems. The host build needs
an AVX2/FMA CPU and GCC 14 or newer (`g++` by default, configurable with
`CXX`). Both backends compile with `-std=c++26`. The model zoo uses float32 tensors and int64 embedding indices.
On CPUs with AVX-512, Mosaic uses wider vectors for suitable convolutions
and matrix products. Contiguous GELU uses the vector error function from
glibc when available and a scalar implementation elsewhere.

### Backends

![Mosaic compiles a Composit graph with x86 or Sonic. Both can run on the CPU. Sonic also targets Blackhole in TTSim.](docs/images/composit-backends.svg)

Mosaic selects one backend for the whole graph. `backend="x86"` uses its
built-in x86 kernel generators. `backend="sonic"` uses Sonic's C++ tensor
library on the CPU by default. Select `target="blackhole"`, `"quietbox"` or
`"galaxy"` for [simulation](#compile-a-model-for-blackhole). The CPU paths
share the C++ toolchain and worker pool implementation. An unsupported
operation fails at compile time. Sonic never
delegates individual operations to the x86 kernel generator or to Python.

Use `mosaic.evaluate(output, output_path=...)` for a single forward. For
repeated calls, compile once and list the inputs that should stay fixed.
Mosaic copies those inputs once and reads the others on each call.

```python
from pathlib import Path
import numpy as np
import composit as cnp
import mosaic
from model_zoo.bert import bert_for_question_answering, create_parameters

ids = np.array([[1, 2, 3]], dtype=np.int64)
arrays = create_parameters(num_encoders=1, hidden_size=16, vocab_size=32,
                           num_question_answering_labels=2)
weights = {name: cnp.asarray(array, name=name) for name, array in arrays.items()}
logits = bert_for_question_answering(
    cnp.asarray(ids), cnp.asarray(np.zeros_like(ids)), None, weights,
    num_encoders=1, head_size=8,
)
run = mosaic.compile(logits, output_path=Path("build/mosaic"), constants=weights.values())
assert run().shape == (1, 3, 2)
ids[0, 1] = 4
np.testing.assert_allclose(run(), cnp.nn.evaluate(logits), atol=1e-5)
```

To compile the same model with Sonic, select it explicitly.

```python
run_sonic = mosaic.compile(
    logits, backend="sonic", output_path=Path("build/sonic"),
    constants=weights.values(), num_threads=3,
)
np.testing.assert_allclose(run_sonic(), run(), atol=1e-5)
```

### Compile a model for Blackhole

For the BERT example above, this emits one assembly file with a stage
dispatcher for the 32-chip Galaxy simulator.

```python
run = mosaic.compile(
    logits, backend="sonic", target="galaxy", constants=weights.values(),
    output_path=Path("build/galaxy"),
)
print(run.assembly_path, run.plan["cores_per_stage"], run.plan["sram_bytes_per_core"])
```

The graph compiler also targets one Blackhole and the four-chip QuietBox.
It supports the BERT encoder and QA head, ResNet-50 and the Stable Diffusion
AutoencoderKL decoder. For the stateful DeepSeek-V4-Pro decoder, pass
`model_zoo.deepseek_v4.DecoderLayer()` to the same API. This selects a
specialized layer-zero program on four adjacent chips. Bind its per-request
KV cache and weights with [a session](docs/blackhole/README.md#prefill-and-decode).

The [C++26 scheduler](src/extensions/sonic/include/sonic/blackhole_graph.hpp)
divides large operations over up to 120 workers per Blackhole or QuietBox
chip and 130 per Galaxy chip. On Galaxy it can
[shard a single matmul or convolution across all 32 chips](docs/blackhole/README.md#work-distribution-and-memory)
and keep compatible pointwise operations on the same chips. It places
pipeline boundaries where fewer bytes need to cross Ethernet and sends
up to 32 packets per acknowledgment. Inspect `run.plan["op_chips"]`
for the placement of each operation. Workers share SRAM through the NoC, reusing
space after a tensor's last reader. Weights needed by only one operation
can use the same SRAM as weights in subsequent layers. If an intermediate
doesn't fit, the compiler assigns it a DRAM slot. An image that exceeds the
L1 budget fails compilation.

Set `autotune=True` to compare schedules during C++26 compilation.
Inspect `run.plan["performance"]` for the chosen schedule, estimated
costs and per-link traffic. The [performance model and autotuner](docs/blackhole/README.md#compile-time-performance-model-and-autotuning)
accept rate overrides through `performance_model`. The default rates
are uncalibrated, so the scores only rank schedules under those assumptions.

[FlashAttention](docs/blackhole/README.md#compile-and-run-flashattention)
uses online softmax over 16 keys at a time and keeps just eight query rows
per tile. Requesting the scores or probabilities as outputs preserves
those tensors. For model compilation on Linux, install GNU RISC-V binutils
and a RISC-V cross-compiler with C++26 support (`g++-14-riscv64-linux-gnu`).
See [the simulator setup and profiles](docs/blackhole/README.md) for the
required environment variables and per-core counters.

### Run a GEMM on simulated Blackhole

Small standalone rank-two products can use a compact single-core program.
The host packs float32 data, the unpackers convert it to TF32, and four
`MVMUL` fidelity phases accumulate into FP32. Expect differences from full
FP32 multiplication.

On x86-64 Linux, install the usual Mosaic build dependencies. Generating
assembly for this compact example only needs the host C++26 compiler. To run the program, install
RISC-V GNU binutils and the [Blackhole simulator](https://github.com/tenstorrent/ttsim/releases/tag/v1.19.0).

```bash
sudo apt-get install binutils-riscv64-linux-gnu
mkdir -p build/ttsim
export TT_METAL_SIMULATOR="$PWD/build/ttsim/libttsim_bh.so"
curl -fL https://github.com/tenstorrent/ttsim/releases/download/v1.19.0/libttsim_bh.so -o "$TT_METAL_SIMULATOR"
echo "8213c41249872cfc7f582b4cf6fa4a85df4958d337fb6f4e9dfdd34e7501a215  $TT_METAL_SIMULATOR" | sha256sum -c -
```

```python
import numpy as np
import composit as cnp
import mosaic

rng = np.random.default_rng(11)
a = rng.integers(-4, 5, (16, 32)).astype(np.float32)
b = rng.integers(-4, 5, (32, 32)).astype(np.float32)
weight = cnp.asarray(b)
run = mosaic.compile(
    cnp.asarray(a) @ weight, constants=[weight], output_path="build/blackhole",
    backend="sonic", target="blackhole",
)
print(run.assembly_path, run.arena_bytes, run.plan)
np.testing.assert_array_equal(run(), a @ b)
```

For this compact path, the [C++26 planner](src/extensions/sonic/include/sonic/blackhole.hpp)
chooses the loop order and L1 SRAM offsets at compile time. It reserves
4 KiB for firmware and its completion word. Within the remaining space it
chooses a schedule that minimizes input bytes read from DRAM, breaking
ties by SRAM use. It tries caching a full operand plus one panel of the
other, caching just a panel, and streaming both operands. A panel spans K
for one block row of A or one block column of B. The output can overwrite
a streamed input only after the matrix unit finishes.

For the 16×32 by 32×32 example, `memory_limit_bytes` selects among these
plans. Each writes 2,048 bytes of output. A budget below 5,632 bytes fails
at compile time. The numbers include the firmware reservation.

| L1 bytes used | Kept in L1 between output tiles | Planned DRAM read bytes |
| ---: | --- | ---: |
| 8,704 | All of A and one B panel | 6,144 |
| 6,656 | One B panel | 8,192 |
| 6,144 | One A panel | 10,240 |
| 5,632 | Neither operand | 12,288 |

Each tensor uses a separate DRAM bank. A is stored in row-block then K-block
order, B in column-block then K-block order. Individual blocks are row-major,
so both inputs can be read sequentially along K. Cached panels use NoC reads
of up to 16 KiB. The output follows the chosen traversal order. The host pads
partial tiles with zeros and trims the result to its original shape.

The generated `.S` includes BRISC control code and encoded Tensix instructions.
Accessing `run.firmware` assembles it once. Each call uploads the program and
packed inputs to a fresh simulator process. The device moves tiles through
the NoC, computes the product, and writes the result to DRAM. This path tests
functional correctness. It does not drive a physical card or predict its timing.
Run `python -m pytest tests/mosaic/backends/sonic/test_blackhole.py` with
`TT_METAL_SIMULATOR` set to include device execution tests.
Use `run(profile_path="gemm.json")` for [Sonic firmware counters on stock
TTSim](docs/blackhole/README.md#profile-sonic-on-stock-ttsim), including
tile MMAs, DRAM traffic per bank and Ethernet bytes per active link.

### Multi-chip Blackhole experiments

* The [V4-Pro decoder](src/mosaic/backends/sonic/blackhole_v4.py) runs layer
  zero on the stock four-chip simulator. Its [persistent session](docs/blackhole/README.md#prefill-and-decode)
  batches up to eight prompt and decode tokens in one set of projections.
  A callback-driven decode loop keeps a separate KV cache for each request.
  Each chip handles
  [32 attention heads and four output groups](docs/blackhole/README.md#attention-sharding)
  and reserves space for 96 routed experts. The sample uses synthetic FP32
  weights for the selected experts and shared projections.
  Sonic firmware broadcasts inputs and combines partial outputs over
  simulated Ethernet. The host reads the final residual.
* The [Ethernet firmware](src/extensions/sonic/include/sonic/blackhole_link.S)
  chains single-tile GEMMs directly between chips. The tests cover four
  Blackholes and an experimental 64-chip build with two Blackhole Galaxies.
  The largest stock Blackhole simulator has 32 chips.

See [setup, memory layouts and verification](docs/blackhole/README.md)
for both experiments, including the simulator patch and its limitations.

### How the default x86 backend compiles a graph

For an expression such as `cnp.nn.relu(x @ weight)`, Composit records the
matrix product and ReLU in a graph. Passing the result to `mosaic.compile`
produces a callable in four steps.

1. [Plan layouts](src/mosaic/backends/x86/passes/compile_to_mosaic_model.py).
   Mosaic follows the dependencies of the requested outputs and determines
   how each fixed-shape tensor is stored. The default layout is contiguous.
   Explicit tiling schemes can add conversions at the graph boundaries.
2. [Assign buffers](src/mosaic/backends/x86/passes/create_buffers.py).
   Mosaic allocates aligned storage and tracks the last use of each value.
   ReLU reads the product before another operation can reuse its buffer.
   For each new tensor the planner chooses the smallest free buffer of the
   same data type that fits. If necessary it grows the largest free buffer.
   Reshapes share storage with their inputs. Set `reuse_buffers=False` to
   keep separate temporaries.
3. [Generate C++](src/mosaic/backends/x86/passes/generate_and_compile.py).
   Mosaic specializes kernels for the shapes, layouts and data types.
   For this example it emits a `run_model` function that calls the matrix
   product and then ReLU. This gives Python one native call while keeping the two
   kernels distinct. With `fuse_kernels=False`, Python calls each kernel
   separately. Unsupported operations fail during compilation.
4. [Build and load](src/mosaic/backends/x86/compile.py). Mosaic writes a
   `mosaic_*.cpp` file under `output_path`, invokes the C++ compiler, links a
   shared library (`.so` or `.dll`) and loads it through `ctypes`. Builds with
   identical source, output path and threading mode can reuse a loaded
   library within the same process.

The [returned callable](src/mosaic/backends/x86/passes/evaluate.py) owns
its buffers. If you pass `constants=[weight]`, Mosaic copies the weight once
at compile time. Each `run()` reads the current values of `x`, checks the
shape and data type, runs the native code and returns an independent NumPy
array. Changing values needs no rebuild. Compile a new graph for new shapes.

### Compile a Sonic graph and reuse its arena

Python validates the operations and emits the whole fixed-shape model as
one C++26 [lazy expression graph](src/extensions/sonic/include/sonic/graph.hpp).
The compiler sees typed operations and fixed dimensions. Sonic uses
saturating arithmetic to check tensor sizes and estimate kernel work,
and computed `static_assert` messages to report memory requirements.
A compiler that lacks these features fails the build.

Each node refers to its operands by ID, so shared subexpressions appear once.
The [`consteval` constructor](src/extensions/sonic/include/sonic/fusion.hpp)
chooses which expressions to evaluate together and which tensors to store.
Templates specialize the kernels and generate a direct sequence of calls.
The forward performs no graph traversal or scheduling.

The [arena planner](src/extensions/sonic/include/sonic/arena.hpp) computes
the last reader of each stored tensor. It follows reshape views and deferred
expressions to the kernel that reads the original data. Temporary slots
can be reused after that kernel finishes, even if the next tensor only
needs part of a slot. The compiler places tensor lifetimes in reverse order
of their final read. When the layout already reaches the lower bound from
simultaneously live tensors, the search stops. Otherwise, for up to 256
temporaries, Sonic also tries largest first and chooses the smaller layout.
The compiler includes specialized worker scratch and fixes all offsets in
the same compilation.

`mosaic.compile_graph` returns the loaded code, prepared weights and exact
arena requirement. `bind()` allocates the arena once. You can instead attach
your own writable, contiguous, 64-byte aligned `uint8` array.

```python
from mosaic.aligned_array import create_aligned_array

program = mosaic.compile_graph(
    logits, backend="sonic", output_path=Path("build/sonic"),
    constants=weights.values(), num_threads=3,
)
storage = create_aligned_array((program.arena_bytes,), np.uint8, alignment=64)
forward = program.bind(arena=storage)
out = np.empty(logits.shape, dtype=logits.dtype)
forward(out=out)
np.testing.assert_allclose(out, run(), atol=1e-5)
```

Both binding modes use the same offsets. Values whose lifetimes do not
overlap can occupy the same bytes. Each call reuses the arena, including
worker scratch. You can share one arena across sequential bindings. Give
concurrent forwards distinct arenas. A new binding shares the compiled
graph's frozen weights. Without `out=`, each call returns independent results.

The arena excludes inputs, weights, final outputs, and thread stacks. By
default `arena_bytes == required_bytes`. Set `memory_limit_bytes` to reject an
oversized plan during compilation. Optionally supply `arena_sizes` as candidate
capacities in bytes. The compiler chooses the first fit and rounds it up to
64-byte alignment within the limit. An exhausted list, a short buffer or a
failed native allocation raises `MemoryError`. `mosaic.compile` combines
compilation and binding, so these failures occur before the first forward.

The compiler includes the required arena size in a budget error.
For example, a 65,536-byte limit on a graph that needs 65,600 bytes
produces `MemoryError: Sonic arena requires 65600 bytes, but the limit is
65536 bytes`.

The native `run_model` receives the arena, input, weight and output pointer
tables, and a worker pool. Python checks live inputs and prepares the caller's
output buffers. All forward operations run in C++.

### Sonic fusion

With `backend="sonic"`, the compiler groups compatible operations before it
assigns buffers. For example, `cnp.nn.relu(x @ weight + bias)` can compute
the dot products, add a channel bias and apply ReLU in one kernel. The
matrix product and biased result need no separate full-size arrays.
Sonic also folds GELU into linear projections and a channel bias into
channels-last convolutions. For attention, a projection can write directly
in head order when the reshape and transpose are private to the operation
and the head width is a multiple of 16. This also works for the reverse
transpose after the batched attention product.

A single-use chain of elementwise operations can feed a reduction or
softmax directly. For example, `cnp.sum((x + b) * (x + b), axis=-1)` computes
each sum once, squares it and accumulates the result without writing a
temporary tensor. A masked softmax evaluates its input as it finds each
row maximum, using the output row as scratch. Broadcast operands use zero
strides along repeated dimensions.

At its last use, a same-shaped temporary can become the destination for a
pointwise operation, softmax or normalization. The compiler keeps shared
tensors available for later readers and writes requested values to the caller's output
buffers. A reshape can use its producer's storage. Operations on smaller
intermediate shapes stay separate to avoid repeating work across a broadcast. Inspect `program.plan[var.node]`
to see the compiler's choice for any original node. Values include `input`,
`view`, `inline`, and the name of the kernel that produces a stored result.

Sonic recognizes the stable last-axis softmax and the affine LayerNorm and
GroupNorm expressions used by the model zoo. Softmax writes exponentials
into the output buffer and normalizes them there. The normalization kernels
compute statistics directly from the input, then apply scale, bias and an
optional SiLU without storing full tensors for the centered or squared values.

C++ templates specialize the row and channel tiles, loop bounds and activation
for each shape. Index sequences unroll register operations. Wide projections
use up to 12 rows and 32 columns on AVX-512. Large 3×3 convolutions reuse
filter slices across nearby pixels. On AVX2 the same graphs use narrower
vectors. Vectorized exponential and GELU use FP32 approximations, so small
rounding differences from scalar functions are expected.

When `constants` includes a wide projection weight used only as the right
operand of matrix products, Sonic packs it into 32-column panels during
compilation. The panels replace the original copy in the compiled model.
Requesting the weight as an output or using it in another operation preserves
its original layout. Dynamic weights are read afresh on each call.

For large 3×3 convolutions with fixed filters, unit stride and one pixel
of padding, Sonic can select Winograd F(2×2, 3×3). The generated C++ file
includes a filter transform that runs once when constructing the callable.
It stores 16 coefficients per input/output channel pair instead of nine.
Each 2×2 output tile then takes 16 products per channel pair instead of
36. The transform changes FP32 summation order. Odd spatial dimensions,
filters with other uses and dynamic filters keep the direct convolution.
When a private nearest-neighbor 2× upsampling feeds Winograd, the kernel
reads the original pixels directly. Duplicate samples cancel seven of the
16 transform planes, leaving nine products and no expanded image buffer.

Eligible 1×1 and small spatial convolutions pack frozen filters once into
panels shared by the workers. If a filter is requested as an output or
another operation needs the original layout, it stays in its original order.

Sonic accepts contiguous FP32 tensors and int64 embedding indices. It
supports all four model zoo graphs below. Custom tile schemes are specific
to the x86 backend. Set `fuse_kernels=False` to disable Sonic fusion.
Sonic still calls the kernels from a single native entry point. Either mode
emits one C++ source file per build. The compiler also produces an object
file and a shared library.

### CPU threads

Both `mosaic.compile` and `mosaic.evaluate` accept `num_threads`, which
defaults to one and includes the calling thread. For example,
`mosaic.compile(output, output_path=path, num_threads=3)` uses the caller
and two persistent workers. Large matrix products split across batches,
column panels or row blocks. Large convolutions split across image rows or
output channels. Each worker computes complete output elements, preserving
the order of accumulation. Small kernels stay on the calling thread.

Sonic starts its workers when binding the arena. The x86 backend starts
them on the first forward. Each callable reuses its workers across calls. Graphs with no eligible kernels create no workers.
Calls to the same model run one at a time to protect its scratch buffers.
When running several models concurrently, budget threads across all of them.
Multithreaded builds require a C++ toolchain with `-pthread` support.

### Model zoo coverage and benchmarks

The [native integration tests](tests/mosaic/backends/x86/test_model_zoo.py)
compare each Composit model with PyTorch and disable Python computation
inside the compiled graph. Run them with
`poetry run pytest tests/mosaic/backends/x86/test_model_zoo.py` to measure
forward passes with fixed weights after three warmups. Timings exclude
graph construction and compilation.

Compare Mosaic and eager PyTorch at matching CPU thread counts with the same
FP32 inputs and weights. The benchmark reports median forward latency after
warmup and checks every measured output against PyTorch. Include one thread
to also compare each parallel run with serial Mosaic.

```bash
poetry run python -m tests.mosaic.backends.x86.benchmark_model_zoo --threads 1 2 3 4
```

To compare the Sonic Python wrapper with and without fusion against eager PyTorch, run

```bash
poetry run python -m tests.mosaic.backends.x86.benchmark_model_zoo --backend sonic --threads 3 --compare-unfused
```

For runtime-only measurements on Linux, run

```bash
poetry run python -m tests.mosaic.backends.x86.benchmark_runtime --threads 3
```

A C++ steady clock times Sonic's `run_model` and LibTorch's `forward` on
frozen TorchScript graphs. Both use preloaded inputs. Tracing, compilation,
loading, packing, warmups, Python dispatch and validation copies are outside
the timers. Internal work during each forward is included. Each timed result
is checked against the other backend and eager PyTorch. This benchmark needs
the LibTorch headers and libraries from the CPU PyTorch wheel. TorchScript is
deprecated and may emit compatibility warnings on recent Python releases.

Use
`--models bert qa resnet50 vae` to select models or `--small` for the
offline test shapes. The full benchmark uses 12-layer BERT with 128 tokens,
a 224×224 ResNet-50 with torchvision ImageNet weights (downloaded on first
use), and a 512×512 VAE decoder. BERT and the VAE use seeded random weights.
The BERT model in this repo uses a precomputed additive mask in Composit.
Transformers expands its binary mask during the forward pass.

| Model | Native coverage |
| --- | --- |
| BERT encoder | Embeddings, masked attention, normalization, feed-forward layers |
| BERT question answering | Encoder and start/end logits |
| ResNet-50 | Channels-last convolution, max pooling, residual blocks, spatial mean and classifier |
| Stable Diffusion VAE | Four-stage decoder with group normalization, SiLU, attention and nearest-neighbor upsampling |

The complete Stable Diffusion pipeline in `tests/model_zoo/test_stable_diffusion.py`
is a separate PyTorch integration test. Only its decoder has a Composit model.
