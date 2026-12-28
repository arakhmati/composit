"""Compile Sonic's expression table into a single stage-selectable Blackhole program."""

import ctypes as ct
import json
from contextlib import contextmanager
from functools import cached_property
from math import prod
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from composit.introspection import class_name
from composit.numpy.core import Input, get_operands
from mosaic.backends.x86.passes.evaluate import _embedding_limits
from mosaic.backends.x86.passes.generate_and_compile import _compile

from . import blackhole_bfp as bfp
from . import blackhole_worker, program
from .blackhole import BlackholeGemm
from .blackhole_compiler import build
from .blackhole_performance import cpp_rates


def _input_ranges(library, i, stages, size):
    """Group ranks that need the same slice so the host sends it to the worker once."""
    readers = library.sonic_readers(i)
    if readers >> stages:
        raise ValueError("Invalid Blackhole graph input stage mask")
    ranges = {}
    for rank in range(stages):
        bit = 1 << rank
        if not readers & bit:
            continue
        begin, end = library.sonic_input_begin(i, rank), library.sonic_input_end(i, rank)
        if not 0 <= begin <= end <= size or begin % 4 or end % 4:
            raise ValueError("Invalid Blackhole graph input range")
        if begin != end:
            ranges[begin, end] = ranges.get((begin, end), 0) | bit
    return ranges


def _output_ranges(library, i, stages, size):
    """Emit final reads in tensor order. All-zero endpoints designate a single owner."""
    address = library.sonic_address(i)
    ends = [library.sonic_output_end(i, rank) for rank in range(stages)]
    if not any(ends):
        yield address, library.sonic_stage(i), size
        return
    begin = 0
    for rank, end in enumerate(ends):
        if not begin <= end <= size or end % 4:
            raise ValueError("Invalid Blackhole graph output range")
        if end != begin:
            yield address + begin, rank, end - begin
        begin = end
    if begin != size:
        raise ValueError("Incomplete Blackhole graph output ranges")


def _precision_defines(precision):
    if precision == "fp32":
        return ()
    flags = ("SONIC_BF16_INPUT", "SONIC_BFP8_WEIGHTS")
    if precision in ("bfp8_b", "bfp8_b_folded"):
        flags += ("SONIC_BFP8_ACTIVATIONS", "SONIC_BF16_FC")
    return flags + (("SONIC_BFP8_FOLDED",) if precision == "bfp8_b_folded" else ())


def _lower(
    graph,
    outputs,
    frozen,
    path,
    chips,
    reuse,
    fuse,
    limit,
    autotune,
    performance_model,
    rejected,
    fidelity_phases,
    precision,
    *,
    resident=False,
):
    table, _, _, inputs, weights, order = program.expressions(graph, outputs, frozen)
    folded = precision == "bfp8_b_folded"
    if folded and (
        len(outputs) != 1
        or tuple(graph.nodes[outputs[0]]["shapes"][0]) != (16, 1000)
        or not any(tuple(graph.nodes[node]["shapes"][0]) == (16, 3, 224, 224) for node in inputs)
        or sum(class_name(graph.nodes[node]["operation"]) == "convolution" for node in order) != 53
    ):
        raise NotImplementedError("Folded BFP8_B requires a frozen NCHW batch-16 ResNet-50 graph")
    defines = "\n".join(f"#define {flag} 1" for flag in _precision_defines(precision))
    source = f"""
{defines}
#include <sonic/blackhole_emit.hpp>
#include <sonic/blackhole_search.hpp>
#ifdef SONIC_BFP8_FOLDED
#include <sonic/blackhole_bfp_validate.hpp>
#endif
using sonic::graph::Op;
using sonic::graph::Packing;
constexpr sonic::graph::Node expressions[] = {{
    {table}
}};
constexpr sonic::graph::model model(expressions, 1, {int(fuse)}, true);
// Keep constexpr candidates local to this model. GNU unique template
// statics would otherwise be shared between separately loaded programs.
namespace {{
using Base = sonic::blackhole::Graph<model, {chips}, {int(reuse)}, {limit}ULL>;
struct Graph : Base {{ using Base::Base; }};
using Search = sonic::blackhole::Search<Graph, {cpp_rates(performance_model, fidelity_phases)},
                                        {int(autotune)}, {rejected}u, {int(resident)}>;
constexpr auto& plan = Search::scheduled;
#ifdef SONIC_BFP8_FOLDED
static_assert(sonic::blackhole::valid_folded_plan(plan), "Unsupported folded ResNet-50 layout");
#endif
}}
extern "C" unsigned sonic_next_search() {{ return Search::next_search(); }}
extern "C" const char* sonic_performance() {{
    static const auto text = Search::report();
    return text.c_str();
}}
extern "C" const char* sonic_program() {{
    static const auto text = sonic::blackhole::Emitter<plan>{{}}.generate({chips});
    return text.c_str();
}}
extern "C" unsigned sonic_stages() {{ return plan.stages; }}
extern "C" unsigned sonic_dram_bytes() {{ return plan.dram_bytes; }}
extern "C" const char* sonic_method(int i) {{ return plan.method(i); }}
extern "C" unsigned sonic_sram() {{ return plan.sram_bytes; }}
extern "C" unsigned sonic_cached_inputs() {{ return plan.cached_input_bytes; }}
extern "C" unsigned sonic_cores(int i) {{ return plan.workers[i]; }}
extern "C" unsigned sonic_parallelism(int i) {{ return plan.actions[i].workers; }}
extern "C" unsigned sonic_shard_count(int i) {{ return plan.shard_count(i); }}
extern "C" unsigned sonic_input_begin(int i, unsigned rank) {{ return plan.input_begin(i, rank); }}
extern "C" unsigned sonic_input_end(int i, unsigned rank) {{ return plan.input_end(i, rank); }}
extern "C" unsigned sonic_output_end(int i, unsigned rank) {{ return plan.output_end(i, rank); }}
extern "C" unsigned sonic_stage(int i) {{ return plan.actions[i].stage; }}
extern "C" unsigned sonic_address(int i) {{
    const auto& action = plan.actions[i];
    return action.preload ? action.preload - 1 : action.address;
}}
extern "C" int sonic_fold(int i, unsigned j) {{
    const auto& a = plan.actions[i];
    if (plan.skip[i] || a.convolution < 0 || a.args[3] < 0) return -1;
    const auto& inv = plan.actions[a.args[3]];
    const int operands[] = {{a.args[1],a.args[2],inv.args[0],a.args[4],a.args[5],inv.args[1]}};
    return operands[j];
}}
extern "C" unsigned sonic_storage_bytes(int i) {{ return plan.actions[i].storage_bytes; }}
extern "C" unsigned sonic_bfp_columns(int i) {{ return plan.actions[i].bfp_columns; }}
extern "C" unsigned sonic_bfp_group(int i) {{ return plan.actions[i].bfp_group_tiles; }}
extern "C" unsigned sonic_bfp_depth(int i) {{ return plan.actions[i].bfp_depth; }}
extern "C" unsigned sonic_packed_input(int i) {{ return plan.packed_input[i]; }}
extern "C" unsigned sonic_readers(int i) {{ return plan.actions[i].readers; }}
"""
    library = _compile(source, path, backend="sonic")
    library.sonic_program.restype = library.sonic_method.restype = library.sonic_performance.restype = ct.c_char_p
    performance = json.loads(library.sonic_performance())
    performance.update(scope="graph", fidelity_phases=fidelity_phases, rates=performance_model, autotune=autotune)
    for field in ("links", "operations", "candidates"):
        performance[field] = tuple(performance[field])
    for name in (
        "storage_bytes",
        "bfp_columns",
        "bfp_depth",
        "bfp_group",
        "stages",
        "dram_bytes",
        "stage",
        "address",
        "readers",
        "cached_inputs",
        "shard_count",
        "input_begin",
        "input_end",
        "output_end",
    ):
        getattr(library, "sonic_" + name).restype = ct.c_uint
    position = {node: i for i, node in enumerate(order)}
    methods = tuple(library.sonic_method(i).decode() for i in range(len(order)))
    # A watchdog bound in simulator steps, not an estimate of hardware cycles.
    work = sum(prod(graph.nodes[node]["shapes"][0]) for node in order)
    plan = dict(
        chips=chips,
        performance=performance,
        stages=library.sonic_stages(),
        methods=methods,
        dram_bytes=library.sonic_dram_bytes(),
        max_cycles=1_000_000 + 65536 * work,
    )
    plan.update(
        cores_per_stage=tuple(library.sonic_cores(i) for i in range(plan["stages"])),
        sram_bytes_per_core=library.sonic_sram(),
        cached_input_bytes=library.sonic_cached_inputs(),
        packed_inputs=tuple(i for i in range(len(order)) if library.sonic_packed_input(i)),
        op_cores=tuple(library.sonic_parallelism(i) for i in range(len(order))),
        op_chips=tuple(library.sonic_shard_count(i) for i in range(len(order))),
        op_stages=tuple(library.sonic_stage(i) for i in range(len(order))),
    )

    # Both FP32 tensors and bounds-checked embedding IDs use one device word.
    def size(node):
        return 4 * prod(graph.nodes[node]["shapes"][0])

    folds = {}
    if precision == "bfp8_b_folded":
        for i in range(len(order)):
            if library.sonic_fold(i, 0) < 0:
                continue
            ids = tuple(library.sonic_fold(i, j) for j in range(6))
            if min(ids) < 0 or any(order[j] not in frozen for j in ids[:5]):
                raise ValueError("Folded inference needs private frozen convolutions and batch normalization")
            folds[order[ids[4]]] = tuple(order[j] for j in ids)
        if not folds:
            raise NotImplementedError("No foldable convolutions in the selected graph")
    formats = []
    uploads = {}
    for node in inputs + weights:
        i = position[node]
        packed = i in plan["packed_inputs"]
        shape = graph.nodes[node]["shapes"][0]
        upload_size = size(node)
        if library.sonic_storage_bytes(i):
            columns, depth = library.sonic_bfp_columns(i), library.sonic_bfp_depth(i)
            group = library.sonic_bfp_group(i)
            packed = (columns, depth, group) if columns else "bf16"
            if node in folds:
                packed = "folded_bias"
            upload_size = library.sonic_input_end(i, 0)
            formats.append(
                dict(
                    index=i,
                    format="bfp8_b" if columns or node in folds else "bf16",
                    storage_bytes=upload_size,
                    columns=columns,
                    depth=depth,
                    group_tiles=group,
                )
            )
        elif packed and len(shape) == 2:
            upload_size += 4 * shape[0] * (-shape[1] % 16)
        uploads[node] = (
            library.sonic_address(i),
            _input_ranges(library, i, plan["stages"], upload_size),
            packed,
        )
    if precision != "fp32" and not any(f["columns"] for f in formats):
        raise NotImplementedError("Reduced precision requires a pooled RGB stem or streamed convolutions")
    plan.update(precision=precision, precision_inputs=tuple(formats))
    if folded:
        plan["output_format"] = "bf16"
    reads = [
        span
        for node in outputs
        for span in _output_ranges(library, position[node], plan["stages"], size(node) // (2 if folded else 1))
    ]
    return library.sonic_program().decode(), plan, uploads, reads, library.sonic_next_search(), folds


def compile_program(
    graph,
    outputs,
    frozen,
    path,
    limit,
    reuse,
    fuse,
    target,
    *,
    autotune,
    performance_model,
    fidelity_phases=4,
    precision="fp32",
):
    chips = {"blackhole": 1, "quietbox": 4, "galaxy": 32}[target]
    if precision != "fp32" and not any(
        class_name(data["operation"]) == "convolution" for _, data in graph.nodes(data=True)
    ):
        raise NotImplementedError("Reduced precision requires a convolution graph")
    if any(graph.nodes[node]["dtypes"][0] != np.float32 for node in outputs):
        raise NotImplementedError("Blackhole graph outputs must be float32")
    # Keep the panel scheduler and the 4 KiB boot image for a standalone
    # rank-two GEMM. Larger graphs use the same emitted Tensix primitives.
    if (
        precision == "fp32"
        and chips == 1
        and len(outputs) == 1
        and class_name(graph.nodes[outputs[0]]["operation"]) == "matmul"
    ):
        args = [graph.nodes[node] for node, _ in get_operands(graph, outputs[0])]
        shape = graph.nodes[outputs[0]]["shapes"][0]
        if all(isinstance(data["operation"], Input) and len(data["shapes"][0]) == 2 for data in args) and (
            (shape[0] + 7) // 8 * ((shape[1] + 15) // 16) < 120 or limit < 131072
        ):
            return BlackholeGemm(
                graph,
                outputs,
                frozen,
                path,
                limit,
                reuse,
                autotune=autotune,
                performance_model=performance_model,
                fidelity_phases=fidelity_phases,
            )
    return BlackholeProgram(
        graph, outputs, frozen, path, limit, reuse, fuse, chips, autotune, performance_model, fidelity_phases, precision
    )


class BlackholeProgram:
    def __init__(
        self,
        graph,
        outputs,
        frozen,
        path,
        limit,
        reuse,
        fuse,
        chips,
        autotune,
        performance_model,
        fidelity_phases=4,
        precision="fp32",
        *,
        resident=False,
        snapshots=None,
    ):
        self._session_args = (
            graph,
            outputs,
            frozen,
            path,
            limit,
            reuse,
            fuse,
            chips,
            autotune,
            performance_model,
            fidelity_phases,
            precision,
        )
        self._precision = precision
        self._fidelity_phases = fidelity_phases
        self._limits = _embedding_limits(graph)
        path.mkdir(parents=True, exist_ok=True)
        self.assembly_path = path / f"blackhole_{uuid4().hex}.S"
        rejected = 0
        while True:
            self._source, plan, self._bindings, self._outputs, rejected, folds = _lower(
                graph,
                outputs,
                frozen,
                path,
                chips,
                reuse,
                fuse,
                limit,
                autotune,
                performance_model,
                rejected,
                fidelity_phases,
                precision,
                resident=resident,
            )
            try:
                stream = resident and any(
                    op.get("riscv_cores_per_worker") == 5 for op in plan["performance"]["operations"]
                )
                self._fit_firmware(plan, limit, stream)
                break
            except MemoryError:
                # Feed the failed policy back to the compile-time search.
                if not rejected:
                    raise
        self.plan = MappingProxyType({**plan, **self._layout, "l1_bytes": self.required_bytes})
        self._inputs = {key: graph.nodes[key] for key in self._bindings}
        self._epsilons = {}
        self._frozen = snapshots if snapshots is not None else {}
        for bias, args in folds.items():
            weight, *_, epsilon = args
            self._epsilons[epsilon] = float(self._inputs[epsilon]["operation"]())
            if snapshots is None:
                columns, depth, group = self._bindings[weight][2]
                scaled, packed_bias = bfp.fold_bn(*(self._inputs[key]["operation"]() for key in args), columns)
                if group and depth == 256:
                    # Fold the padded 8x8 RGB filter like the device's
                    # four neighbouring pixels per group of 16 channels.
                    scaled = np.pad(scaled, ((0, 0), (0, 1), (0, 1), (0, 1)))
                    scaled = scaled.reshape(64, 4, 2, 4, 2, 4).transpose(0, 1, 3, 2, 4, 5).reshape(64, 4, 4, 16)
                elif scaled.shape[1:3] == (3, 3) and depth < scaled.shape[-1]:
                    # The host planner selected channel groups before taps.
                    n, _, _, c = scaled.shape
                    scaled = scaled.reshape(n, 9, c // depth, depth).swapaxes(1, 2)
                self._frozen[weight] = (
                    bfp.pack_bfp8_b(scaled, group_tiles=group)
                    if group
                    else bfp.pack_stream_filter(scaled, columns, depth)
                )
                self._frozen[bias] = packed_bias
        if snapshots is None:
            for key in self._inputs:
                if key in frozen and key not in self._frozen and self._bindings[key][1]:
                    self._frozen[key] = self._value(key).copy()
        self._shapes = [tuple(graph.nodes[key]["shapes"][0]) for key in outputs]

    def _fit_firmware(self, plan, limit, stream):
        # A resident image is uploaded once. Spend spare L1 on faster
        # controller loops, then retry the same schedule at minimum size
        # before asking the graph planner to choose a different schedule.
        for optimize in (("-O3", "-Os") if stream else ("-Os",)):
            try:
                firmware, layout = self._build(False, optimize)
                code = (len(firmware) + 63) & ~63
                required = layout["reserved"] + code
                if required > limit:
                    raise MemoryError(f"Blackhole firmware and scratch require {required} L1 bytes")
            except MemoryError:
                if optimize == "-Os":
                    raise
                continue
            self.firmware, self._layout = firmware, layout
            self.arena_bytes = self.required_bytes = required
            plan.update(l1_firmware_bytes=code, firmware_optimization=optimize)
            return

    def _build(self, profile, optimize="-Os"):
        path = self.assembly_path
        if profile:
            path = path.with_suffix(".profile.S")
        src = path.with_suffix(".cpp")
        src.write_text(self._source)
        return build(
            path,
            src,
            profile=profile,
            fidelity_phases=self._fidelity_phases,
            defines=_precision_defines(self._precision),
            kernels=("blackhole_tile.inc", "blackhole_vector.inc", "blackhole_split.inc")
            + (
                ("blackhole_bfp_pack.inc", "blackhole_bfp_act.inc")
                if self._precision in ("bfp8_b", "bfp8_b_folded")
                else ()
            )
            + (
                (
                    "blackhole_bfp_dot.inc",
                    "blackhole_bfp_reduce.inc",
                    "blackhole_bfp_bias.inc",
                    "blackhole_bfp_residual.inc",
                    "blackhole_stem_fold.inc",
                    "blackhole_bfp_fc.inc",
                    "blackhole_bfp_head.inc",
                    "blackhole_bfp_partial.inc",
                    "blackhole_bfp_staged.inc",
                )
                if self._precision == "bfp8_b_folded"
                else ()
            ),
            optimize=optimize,
        )

    @cached_property
    def profile_firmware(self):
        firmware, layout = self._build(True, self.plan["firmware_optimization"])
        if layout != self._layout:
            raise RuntimeError("Sonic profiling changed the graph layout")
        return firmware

    def bind(self, arena=None):
        if arena is not None:
            raise ValueError("Blackhole SRAM is local to the device")
        return self

    def _value(self, node):
        data = self._inputs[node]
        value = np.asarray(data["operation"]())
        if value.dtype != data["dtypes"][0] or value.shape != data["shapes"][0]:
            raise ValueError(f"Blackhole input {node.name} changed shape or dtype")
        if value.dtype == np.int64:
            limit = self._limits[node]
            if np.any(value < 0) or np.any(value >= limit):
                raise IndexError(f"Embedding index outside [0, {limit}) in {node.name}")
            return value.astype("<u4", order="C")
        # C++ selects the upload layout. One physical panel holds all K
        # rows of 16 output channels. Frozen inputs are converted only once.
        packing = self._bindings[node][2]
        if packing:
            if isinstance(packing, tuple):
                columns, depth, group = packing
                if group:
                    return bfp.pack_bfp8_b(value, group_tiles=group)
                return bfp.pack_stream_filter(value, columns, depth)
            if packing == "bf16" and value.ndim != 2:
                return bfp.pack_bf16(value)
            if value.ndim == 4:  # OHWI filter
                value = value.reshape(value.shape[0], -1).T
            k, n = value.shape
            if n % 16:
                # The last panel has fewer than 16 output columns. Populate
                # it directly in panel order, without a padded K x N copy.
                panels = np.zeros(((n + 15) // 16, k, 16), dtype="<f4")
                panels[:-1] = value[:, : n // 16 * 16].reshape(k, n // 16, 16).transpose(1, 0, 2)
                panels[-1, :, : n % 16] = value[:, n // 16 * 16 :]
                value = panels
            else:
                value = value.reshape(k, n // 16, 16).transpose(1, 0, 2)
            if packing == "bf16":
                return bfp.pack_bf16(value)
        return np.ascontiguousarray(value, dtype="<f4")

    def _uploads(self, *, frozen=None):
        for key, epsilon in self._epsilons.items():
            if float(self._inputs[key]["operation"]()) != epsilon:
                raise ValueError("Batch normalization epsilon changed after folding")
        for key, (address, ranges, _) in self._bindings.items():
            if not ranges or (frozen is not None and frozen != (key in self._frozen)):
                continue
            value = self._frozen[key] if key in self._frozen else self._value(key)
            for (begin, end), readers in ranges.items():
                # _value guarantees contiguous storage, so partial uploads are views.
                part = value if end - begin == value.nbytes else value.view(np.uint8).reshape(-1)[begin:end]
                yield address + begin, readers, part

    def _output_buffers(self, out):
        if out is None:
            outputs = [np.empty(shape, dtype=np.float32) for shape in self._shapes]
        else:
            outputs = [out] if isinstance(out, np.ndarray) else list(out)
            if len(outputs) != len(self._shapes):
                raise ValueError("Wrong number of Blackhole output buffers")
            for i, (value, shape) in enumerate(zip(outputs, self._shapes, strict=True)):
                if (
                    not isinstance(value, np.ndarray)
                    or value.shape != shape
                    or value.dtype != np.float32
                    or not value.flags.writeable
                    or not value.flags.c_contiguous
                ):
                    raise ValueError(f"Expected a writable, contiguous float32 output of shape {shape}")
                if any(np.shares_memory(value, other) for other in outputs[:i]):
                    raise ValueError("Blackhole outputs must not overlap")
        return outputs

    @contextmanager
    def _device_outputs(self, outputs):
        if self.plan.get("output_format") != "bf16":
            yield outputs
            return
        words = np.empty(outputs[0].shape, dtype="<u2")
        yield [words]
        outputs[0][...] = bfp.unpack_bf16(words)

    @cached_property
    def _resident(self):
        # Preserve compile-time snapshots even if a constant's original
        # array changed before the first session. Its packed layout must
        # be identical in the resident variant.
        run = BlackholeProgram(*self._session_args, resident=True, snapshots=self._frozen)
        run._epsilons = self._epsilons
        if run._bindings != self._bindings:
            raise RuntimeError("Resident Blackhole compilation changed the input bindings")
        return run

    @contextmanager
    def session(self, *, library=None, profile_path=None):
        """Keep a single-stage graph's frozen inputs on device across forwards.

        Enter with ``with run.session() as forward:``. Each ``forward(out=...)``
        reads the current mutable inputs. ``forward.plan`` describes the resident
        firmware. A profile records initialization and each forward separately.
        """
        if self.plan["stages"] != 1:
            raise ValueError("Blackhole sessions require a single-stage graph")
        run = self._resident
        firmware = run.firmware if profile_path is None else run.profile_firmware
        with blackhole_worker.session(
            firmware, run.plan, run._uploads(frozen=True), run._outputs, library=library, profile_path=profile_path
        ) as submit:

            def forward(*, out=None):
                outputs = run._output_buffers(out)
                with run._device_outputs(outputs) as buffers:
                    submit(run._uploads(frozen=False), buffers)
                return outputs[0] if len(outputs) == 1 else outputs

            forward.plan = run.plan
            yield forward

    def __call__(self, *, out=None, library=None, profile_path=None):
        outputs = self._output_buffers(out)
        firmware = self.firmware if profile_path is None else self.profile_firmware
        with self._device_outputs(outputs) as buffers:
            blackhole_worker.run(
                firmware,
                self.plan,
                self._uploads(),
                self._outputs,
                out=buffers,
                library=library,
                profile_path=profile_path,
            )
        return outputs[0] if len(outputs) == 1 else outputs
