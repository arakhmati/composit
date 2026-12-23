"""Compile one rank-two Composit product for a Blackhole Tensix tile."""

import ctypes as ct
from functools import cached_property
import json
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from composit.introspection import class_name
from composit.numpy.core import Input, get_operands
from extensions.sonic import INCLUDE_DIR
from mosaic.backends.x86.passes.generate_and_compile import _compile
from . import matmul, ttsim
from .blackhole_compiler import assemble, instructions
from .blackhole_performance import cpp_rates, rates


class _Symbol(ct.Structure):
    _fields_ = [("name", ct.c_char_p), ("value", ct.c_uint64)]


def _plan(path, m, k, n, limit, reuse, autotune, performance_model, fidelity_phases):
    source = f"""
#include <sonic/blackhole.hpp>
using Program = sonic::blackhole::gemm<{m}, {k}, {n}, {limit}ULL, {int(reuse)},
                                      {int(autotune)}, {cpp_rates(performance_model, fidelity_phases)}>;
extern "C" const sonic::blackhole::symbol* sonic_layout() {{ return Program::symbols; }}
extern "C" const char* sonic_performance() {{
    static const auto report = Program::report();
    return report.c_str();
}}
"""
    library = _compile(source, path, backend="sonic")
    library.sonic_layout.restype = ct.POINTER(_Symbol)
    symbols = {}
    for item in library.sonic_layout():
        if not item.name:
            break
        symbols[item.name.decode("ascii")] = item.value
    library.sonic_performance.restype = ct.c_char_p
    report = json.loads(library.sonic_performance())
    report.update(
        scope="gemm",
        fidelity_phases=fidelity_phases,
        rates=rates(performance_model, fidelity_phases),
        autotune=autotune,
        links=(),
    )
    report["operations"] = tuple(report["operations"])
    report["candidates"] = tuple(report["candidates"])
    return symbols, report


def _tiles(array, left):
    # A[Mt,Kt,8,16], B[Nt,Kt,16,16]. Transpose the grid of B tiles only.
    rows, columns = array.shape
    h = 8 if left else 16
    if rows % h or columns % 16:
        array = np.pad(array, ((0, -rows % h), (0, -columns % 16)))
    tiles = array.reshape(array.shape[0] // h, h, -1, 16)
    axes = (0, 2, 1, 3) if left else (2, 0, 1, 3)
    return tiles.transpose(axes).astype("<f4", copy=False).tobytes()


class BlackholeGemm:
    """FP32 host tensors, TF32 matrix inputs, selectable fidelity phases and FP32 output."""

    def __init__(
        self, graph, outputs, frozen, path, limit, reuse, *, autotune=False, performance_model=None, fidelity_phases=4
    ):
        if len(outputs) != 1 or class_name(graph.nodes[outputs[0]]["operation"]) != "matmul":
            raise NotImplementedError("Blackhole requires a single matmul output")
        self.operands = tuple(node for node, _ in get_operands(graph, outputs[0]))
        self.inputs = {node: graph.nodes[node] for node in self.operands}
        if any(not isinstance(data["operation"], Input) for data in self.inputs.values()):
            raise NotImplementedError("Blackhole matmul requires two direct input tensors")
        a, b = (self.inputs[node]["shapes"][0] for node in self.operands)
        if len(a) != 2 or len(b) != 2:
            raise NotImplementedError("Blackhole requires rank-two matrices")
        self.shape = tuple(graph.nodes[outputs[0]]["shapes"][0])
        self.k = a[1]
        matmul.validate(a, b, self.shape)
        path.mkdir(parents=True, exist_ok=True)
        symbols, report = _plan(path, *a, b[1], limit, reuse, autotune, performance_model, fidelity_phases)
        self.arena_bytes = self.required_bytes = symbols["L1_BYTES"]
        self.assembly_path = path / f"blackhole_{uuid4().hex}.S"
        include = INCLUDE_DIR / "sonic"
        self._preamble = (
            f"# Sonic Blackhole GEMM {a} @ {b}\n"
            + "".join(f".equ {name}, {value}\n" for name, value in symbols.items())
            + instructions(fidelity_phases)
        )
        self.plan = MappingProxyType(
            {
                **symbols,
                "performance": report,
                "chips": 1,
                "stages": 1,
                "cores_per_stage": (1,),
                "l1_bytes": self.required_bytes,
                "methods": ("input", "input", "projection"),
            }
        )
        self.assembly = self._preamble + (include / "blackhole_gemm.S").read_text()
        self.assembly_path.write_text(self.assembly)
        self.frozen = self._pack(frozen)
        self.dynamic = self.inputs.keys() - frozen

    def _pack(self, nodes):
        values = {}
        for node in nodes:
            if node not in self.inputs:
                continue
            data = self.inputs[node]
            value = np.asarray(data["operation"]())
            if value.dtype != np.float32 or value.shape != data["shapes"][0]:
                raise ValueError(f"Blackhole input {node.name} changed shape or dtype")
            values[node] = value
        return {i: _tiles(values[node], i == 0) for i, node in enumerate(self.operands) if node in values}

    def bind(self, arena=None):
        if arena is not None:
            raise ValueError("Blackhole SRAM is local to the device")
        return self

    @cached_property
    def firmware(self):
        """Assemble on demand so inspecting generated assembly needs no RISC-V toolchain."""
        return self._assemble(self.assembly)

    @cached_property
    def profile_firmware(self):
        return self._assemble(".equ SONIC_PROFILE, 1\n" + self.assembly)

    def link_firmware(self, *, receive=None, send=None, profile=False):
        """One 8x16 @ 16x16 stage on a fresh set of point-to-point Ethernet links.

        Ports are local Blackhole Ethernet channel indices. A missing receive
        reads A from DRAM. Every stage writes C to DRAM for verification.
        """
        if self.shape != (8, 16) or self.k != 16:
            raise NotImplementedError("Ethernet forwarding requires 8x16 @ 16x16")
        if receive == send:
            raise ValueError("Use at least one port and distinct receive and send ports")
        source = (".equ SONIC_PROFILE, 1\n" if profile else "") + self._preamble
        for key, port in (("RX", receive), ("TX", send)):
            if port is not None:
                if type(port) is not int or not 0 <= port < 12:
                    raise ValueError("Expected a Blackhole Ethernet port in [0, 12)")
                source += f".equ {key}_NOC, {(20 + port) | (25 << 6)}\n"
        return self._assemble(source + (INCLUDE_DIR / "sonic" / "blackhole_link.S").read_text())

    def _assemble(self, source):
        return assemble(source, done=self.plan["DONE"])[0]

    def __call__(self, *, out=None, profile_path=None):
        if isinstance(out, (tuple, list)):
            if len(out) != 1:
                raise ValueError("Expected a single Blackhole output")
            (out,) = out
        if out is not None and (
            not isinstance(out, np.ndarray)
            or out.shape != self.shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError(f"Expected a writable, contiguous float32 output of shape {self.shape}")
        p = self.plan
        mt, kt, nt = p["M_TILES"], p["K_TILES"], p["N_TILES"]
        packed = self.frozen | self._pack(self.dynamic)

        def address(name):
            return (p[name + "_BANK"] << 32) + p["DRAM_BASE"]

        if profile_path is not None:
            from .blackhole_profile import run_gemm

            data = run_gemm(self.profile_firmware, packed, p, profile_path)
        else:
            data = ttsim.run(
                self.firmware,
                {address("A"): packed[0], address("B"): packed[1]},
                output_address=address("C"),
                output_size=mt * nt * p["C_STEP"],
                done_address=p["DONE"],
                max_cycles=4096 + 1024 * mt * nt * kt,
            )
        values = np.frombuffer(data, dtype="<f4")
        if p["B_OUTER"]:
            tiles = values.reshape(nt, mt, 8, 16).swapaxes(0, 1)
        else:
            tiles = values.reshape(mt, nt, 8, 16)
        m, n = self.shape
        result = tiles.transpose(0, 2, 1, 3).reshape(mt * 8, nt * 16)[:m, :n]
        if out is None:
            return result.copy()
        out[...] = result
        return out
