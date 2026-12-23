"""Compile and run a DeepSeek V4 Pro decoder block on simulated Blackhole."""

from contextlib import contextmanager
from functools import cached_property
import json
from pathlib import Path
import os
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from .blackhole_compiler import _SOURCE, build
from .blackhole_performance import cpp_rates, rates
from mosaic.backends.sonic.blackhole_links import ethernet_peer
from mosaic.backends.sonic.blackhole_profile import SonicDevice
from mosaic.backends.sonic.blackhole_requests import Requests
from model_zoo.deepseek_v4 import (
    EXPERTS,
    GROUPS,
    HEAD_DIM,
    HEADS,
    HIDDEN,
    INTERMEDIATE,
    O_RANK,
    Q_RANK,
    STREAMS,
    WINDOW,
)

_BATCH = struct.Struct("<II")  # real rows and decode mask
_TOKEN = struct.Struct("<8I")  # six expert IDs, request slot, absolute position
_STATE_BYTES = STREAMS * HIDDEN * 4
_COMPRESSOR = {
    "compress_kv": (HIDDEN, HEAD_DIM),
    "compress_gate": (HIDDEN, HEAD_DIM),
    "compress_bias": (WINDOW, HEAD_DIM),
    "compress_norm": (HEAD_DIM,),
}


def _projection(layout, name):
    """Unpack the compile-time projection counters from the 32-bit ELF entries."""

    def get(field):
        return layout[f"{name}.{field}"]

    def cycles(field):
        return get(field) | get(field + "+") << 32

    def mode(prefix):
        return dict(
            baseline_cycles=cycles(prefix + "base"),
            estimated_cycles=cycles(prefix + "cycles"),
            noc_bytes=get(prefix + "noc"),
            busiest_noc_bytes=get(prefix + "busy"),
            sync_events=get(prefix + "sync"),
            noc_cycles=cycles(prefix + "noc_cycles"),
            sync_cycles=cycles(prefix + "sync_cycles"),
        )

    return dict(
        k=get("k"),
        n=get("n"),
        resident=bool(get("resident")),
        baseline_workers=get("baseline_workers"),
        workers=get("workers"),
        mma=get("mma"),
        max_mma_per_core=get("max_mma"),
        dram_read_bytes=get("dram"),
        busiest_bank_bytes=get("bank"),
        compute_cycles=cycles("compute_cycles"),
        dram_cycles=cycles("dram_cycles"),
        single=mode("s."),
        batch=mode("b."),
    )


def _build(path, *, profile=False, galaxy=False, autotune=False, performance_model=None, fidelity_phases=4):
    defines = ["SONIC_TUNE=" + str(int(autotune)), "SONIC_RATES=" + cpp_rates(performance_model, fidelity_phases)]
    if galaxy:
        defines.append("SONIC_GALAXY")
    firmware, layout = build(
        path,
        _SOURCE / "blackhole_v4.cpp",
        profile=profile,
        fidelity_phases=fidelity_phases,
        defines=defines,
        kernels=("blackhole_matvec.inc", "blackhole_tile.inc"),
    )
    names = (key.removesuffix(".workers") for key in layout if key.endswith(".workers"))
    plan = {key: value for key, value in layout.items() if "." not in key}
    plan["performance"] = dict(
        scope="v4_projections",
        autotune=autotune,
        fidelity_phases=fidelity_phases,
        rates=rates(performance_model, fidelity_phases),
        projections={name: _projection(layout, name) for name in names},
    )
    return firmware, MappingProxyType(plan)


def _install(device, p, w, experts):
    """Install the union of requested experts and shared weights once per session."""
    # Check both ends of the compiled tree before uploading weights or
    # launching a receiver that could block on an incompatible topology.
    device._clock(256)  # Allow Ethernet firmware to publish boot results.
    for parent, tx, child, rx in p["routes"]:
        if ethernet_peer(device, parent, tx)[:2] != (child, rx) or ethernet_peer(device, child, rx)[:2] != (parent, tx):
            raise RuntimeError(f"Expected Blackhole x4 Ethernet link {parent}:{tx} to {child}:{rx}")
    for key in (
        "attn_base",
        "attn_scale",
        "attn_norm",
        "ffn_base",
        "ffn_scale",
        "ffn_norm",
        "q_norm",
        "kv_norm",
    ):
        device.write_l1(0, p[key], w[key])

    def upload(chip, key, value, *, index=0, base=None):
        # Pack one bounded chunk at a time. Each bank owns a consecutive
        # range of the packed matrix, including the two-strip mHC case.
        stripe = p[key + "_stripe"]
        offset = (p[key + "_offset"] if base is None else base) + index * stripe
        k, n = value.shape
        if n % 16:
            value = np.pad(value, ((0, 0), (0, -n % 16)))
        if value.nbytes != p["banks"] * stripe:
            raise ValueError(f"V4 {key} does not match its compiled DRAM layout")
        for i in range(0, n, 256):
            strips = value[:, i : i + 256].reshape(k, -1, 16).transpose(1, 0, 2)
            data = memoryview(np.ascontiguousarray(strips)).cast("B")
            bank, within = divmod(i * k * 4, stripe)
            while data:
                chunk = data[: stripe - within]
                device.write(chip, (bank << 32) + offset + within, chunk)
                data = data[len(chunk) :]
                bank += 1
                within = 0

    for key in ("attn_fn", "ffn_fn", "q_a", "kv", "router"):
        upload(0, key, w[key])

    if "compress_kv" in w:
        for key in ("compress_kv", "compress_gate"):
            upload(0, key, w[key])
        device.write(
            0, (p["compress_bias"] << 32) + p["compress_bias_offset"], np.ascontiguousarray(w["compress_bias"])
        )
        device.write_l1(0, p["compress_norm"], w["compress_norm"])

    # Preserve whole groups of heads from query expansion through o_b.
    # Only the local rows/columns are packed and uploaded to each chip.
    heads, groups = p["heads_per_chip"], p["groups_per_chip"]
    for chip in range(p["chips"]):
        first_head, first_group = chip * heads, chip * groups
        device.write_l1(chip, p["sinks"], w["sinks"][first_head : first_head + heads])
        columns = slice(first_head * HEAD_DIM, (first_head + heads) * HEAD_DIM)
        upload(chip, "q_b", w["q_b"][:, columns])
        for i, group in enumerate(w["o_a"][first_group : first_group + groups]):
            upload(chip, "o_a", group, index=i)
        rows = slice(first_group * O_RANK, (first_group + groups) * O_RANK)
        upload(chip, "o_b", w["o_b"][rows])

    for expert in (*experts, None):
        if expert is None:
            chip, base, name = 0, p["shared_offset"], "shared"
        else:
            chip, local = divmod(expert, p["per_chip"])
            base = p["expert_base"] + local * p["expert_stride"]
            name = f"expert_{expert}"
        for i, kind in enumerate(("gate", "up", "down")):
            upload(chip, "shared", w[f"{name}_{kind}"], base=base, index=i)


def _write_residuals(device, plan, states, count):
    """Keep batched residuals in the worker L1 slots reserved by the compiler."""
    if count == 1:
        device.write_l1(0, plan["residual"], states)
        return
    data = memoryview(states).cast("B")
    for row in range(count):
        state = data[row * _STATE_BYTES : (row + 1) * _STATE_BYTES]
        device.write_l1(0, plan["residual"], state, core=plan["residual_first_core"] + row)


def _forward(device, firmware, plan, positions=(0,)):
    """Launch the three phases. Intermediate tensors stay on Blackhole."""

    def launch(chip, phase):
        device.write_l1(chip, plan["phase"], struct.pack("<I", phase))
        if phase < 2 * plan["chips"] and plan.get("cores", 1) > 1:
            # Projection workers are woken by the controller only when
            # their strip range is needed. SRAM survives BRISC resets.
            device.start_cores(chip, firmware, plan["done"], plan["grid_address"], plan["cores"], leader_only=True)
        else:
            device.start(chip, firmware, plan["done"])

    chips = range(plan["chips"])
    for chip in chips:
        launch(chip, chip)
    # Dense projections share weights, while attention scans each row's
    # own sliding window and completed compression groups.
    count = len(positions)
    budget = sum(200_000_000 + 600_000 * (position // WINDOW) for position in positions)
    device.wait(chips, budget, phase="attention_and_router")
    for chip in chips:
        launch(chip, plan["chips"] + chip)
    device.wait(chips, 300_000_000 * count, phase="experts")
    launch(0, 2 * plan["chips"])
    device.wait([0], 10_000_000 * count, phase="residual")
    if count > 1:
        return b"".join(
            device.read_l1(0, plan["residual"], _STATE_BYTES, core=plan["residual_first_core"] + row)
            for row in range(count)
        )
    return device.read_l1(0, plan["residual"], _STATE_BYTES)


def _shapes(ids):
    shapes = {
        "q_a": (HIDDEN, Q_RANK),
        "q_b": (Q_RANK, HEADS * HEAD_DIM),
        "q_norm": (Q_RANK,),
        "kv": (HIDDEN, HEAD_DIM),
        "kv_norm": (HEAD_DIM,),
        "sinks": (HEADS,),
        "o_a": (GROUPS, HEADS * HEAD_DIM // GROUPS, O_RANK),
        "o_b": (GROUPS * O_RANK, HIDDEN),
        "router": (HIDDEN, EXPERTS),
    }
    for site in ("attn", "ffn"):
        shapes[site + "_base"] = (24,)
        shapes[site + "_scale"] = (3,)
        shapes[site + "_norm"] = (HIDDEN,)
        shapes[site + "_fn"] = (STREAMS * HIDDEN, 24)
    for prefix in ("shared", *(f"expert_{i}" for i in ids)):
        shapes[prefix + "_gate"] = shapes[prefix + "_up"] = (HIDDEN, INTERMEDIATE)
        shapes[prefix + "_down"] = (INTERMEDIATE, HIDDEN)
    return shapes


class _Session(Requests):
    """A live, isolated simulator worker. No KV state crosses this pipe."""

    process = None

    def _run_batch(self, tokens):
        if self.process is None:
            raise RuntimeError("Decoder session is closed")
        try:
            count = len(tokens)
            decode_mask = sum(1 << i for i, token in enumerate(tokens) if token.decode)
            self.process.stdin.write(_BATCH.pack(count, decode_mask))
            for token in tokens:
                self.process.stdin.write(_TOKEN.pack(*token.row, token.slot, token.position))
            for token in tokens:
                self.process.stdin.write(token.state)
            self.process.stdin.flush()
            result = self.process.stdout.read(count * _STATE_BYTES)
            if len(result) != count * _STATE_BYTES:
                raise RuntimeError("Blackhole worker exited before returning the full batch")
            return np.frombuffer(result, dtype="<f4").reshape(count, STREAMS, HIDDEN)
        except BaseException:
            # An interrupted exchange may already have advanced the device.
            # Never issue another command against an ambiguous cache position.
            self.process.kill()
            self.process = None
            raise


class DecoderBlock:
    """Compiled V4-Pro layer 0 with four-way attention and per-request KV caching.

    plan["performance"]["projections"] describes one invocation on one chip.
    The kv plan also handles both compressor projections, mhc handles both
    residual projections and gate/up/down apply to shared and routed experts.
    """

    def __init__(
        self,
        output_path,
        *,
        target="blackhole",
        memory_limit_bytes=None,
        autotune=False,
        performance_model=None,
        fidelity_phases=4,
    ):
        if target not in ("blackhole", "quietbox", "galaxy"):
            raise ValueError("Expected a Blackhole topology")
        if type(autotune) is not bool:
            raise TypeError("autotune must be a bool")
        self._galaxy = target == "galaxy"
        self._options = dict(
            galaxy=self._galaxy,
            autotune=autotune,
            performance_model=rates(performance_model, fidelity_phases),
            fidelity_phases=fidelity_phases,
        )
        directory = Path(output_path)
        directory.mkdir(parents=True, exist_ok=True)
        self.assembly_path = directory / f"v4_pro_{uuid4().hex}.S"
        self.firmware, self.plan = _build(self.assembly_path, **self._options)
        self.arena_bytes = self.required_bytes = self.plan["l1_bytes"]
        if memory_limit_bytes is not None and self.required_bytes > memory_limit_bytes:
            raise MemoryError(f"V4 requires {self.required_bytes} bytes per Tensix core")

    def bind(self, arena=None):
        if arena is not None:
            raise ValueError("Blackhole SRAM is local to the device")
        return self

    @cached_property
    def profile_firmware(self):
        firmware, layout = _build(self.assembly_path.with_suffix(".profile.S"), profile=True, **self._options)
        if layout != self.plan:
            raise RuntimeError("Sonic profiling changed the V4 memory layout")
        return firmware

    def __call__(self, x, weights, ids, *, library=None, profile_path=None):
        if len(ids) != 6 or len(set(ids)) != 6 or any(type(i) is not int or not 0 <= i < EXPERTS for i in ids):
            raise ValueError("Expected six distinct expert indices from a V4-Pro hash row")
        if x.shape != (STREAMS, HIDDEN) or x.dtype != np.float32:
            raise ValueError(f"Expected float32 x of shape {(STREAMS, HIDDEN)}")
        # Keep the original standalone API cache-free, including its DRAM profile.
        with self._open(weights, ids, library, profile_path, cached=False) as session:
            return session.prefill({0: x[None]})[0][0]

    def session(self, weights, ids, *, library=None, profile_path=None):
        """Open a context manager for mixed batches with persistent KV slots.

        Use step for one submission and decode_loop for multiple iterations.
        Each submission is split into physical batches of up to batch_size
        token rows. The caller supplies new residual states after each step.

        ids is a fixed six-expert row or a token-ID to row mapping. In the
        latter case pass token_ids along with every batch of residual states.
        Supply compressor weights to use contexts of 128 tokens or more.
        """
        return self._open(weights, ids, library, profile_path, cached=True)

    @contextmanager
    def _open(self, weights, ids, library, profile_path, *, cached):
        variable = "COMPOSIT_BLACKHOLE_X32_SIMULATOR" if self._galaxy else "COMPOSIT_BLACKHOLE_X4_SIMULATOR"
        library = library or os.environ.get(variable) or os.environ.get("TT_METAL_SIMULATOR")
        if not library:
            raise ValueError(f"Set {variable} to the Blackhole simulator library")
        compression = cached and any(key in weights for key in _COMPRESSOR)
        if compression and not _COMPRESSOR.keys() <= weights.keys():
            raise ValueError("Expected all four V4 compressor weights")
        limit = self.plan["max_length"] if compression else WINDOW - 1
        session = _Session(
            ids,
            max_requests=self.plan["max_requests"] if cached else 1,
            max_length=limit,
            batch_size=self.plan["batch_size"],
        )
        shapes = _shapes(session.experts)
        if compression:
            shapes.update(_COMPRESSOR)
        for key, shape in shapes.items():
            if key not in weights or weights[key].shape != shape or weights[key].dtype != np.float32:
                raise ValueError(f"Expected float32 {key} of shape {shape}")

        # libttsim exits the process on faults. Isolate it in a persistent
        # worker and memory-map the weights once instead of sending GB per step.
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "firmware").write_bytes(self.firmware if profile_path is None else self.profile_firmware)
            layout = {key: value for key, value in self.plan.items() if key != "performance"}
            (path / "layout.json").write_text(json.dumps([layout, session.experts, cached, compression]))
            for key in shapes:
                np.save(path / (key + ".npy"), weights[key])
            args = [sys.executable, "-m", __name__, path, library]
            if profile_path is not None:
                args.append(profile_path)
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
                if worker.stdout.read(1) != b"1":
                    raise RuntimeError("Blackhole worker failed to initialize")
                session.process = worker
                try:
                    yield session
                finally:
                    session.process = None
                    worker.stdin.close()
            if worker.returncode:
                raise subprocess.CalledProcessError(worker.returncode, args)


def _serve(path, library, profile_path, source, destination):
    plan, experts, cached, compression = json.loads((path / "layout.json").read_text())
    firmware = (path / "firmware").read_bytes()
    weights = {p.stem: np.load(p, mmap_mode="r", allow_pickle=False) for p in path.glob("*.npy")}
    # Galaxy exposes an extra Tensix column on each of its 32 chips.
    # The layer's compiled routes select the four active chips.
    chips = 32 if plan.get("cores") == 130 else plan["chips"]
    with SonicDevice(library, chips, profile_path=profile_path) as device:
        _install(device, plan, weights, experts)
        del weights  # Drop the host memory maps once the weights are resident.
        destination.write(b"1")
        destination.flush()
        generation = 0
        while header := source.read(_BATCH.size):
            count, decode_mask = _BATCH.unpack(header)
            if not 1 <= count <= plan["batch_size"]:
                raise ValueError("Invalid Blackhole batch size")
            tokens = source.read(count * _TOKEN.size)
            states = source.read(count * _STATE_BYTES)
            if len(states) != count * _STATE_BYTES:
                raise EOFError("Truncated residual batch")
            rows = list(_TOKEN.iter_unpack(tokens))
            # All four chips see the same token order. One generation covers
            # one physical batch, including rows of newly reused cache slots.
            if cached:
                # Four nonzero 32-bit mailbox tickets per generation.
                # Every active link completes a round trip before reuse.
                generation = generation % ((1 << 30) - 2) + 1
            metadata = struct.pack("<III", count, generation, compression) + tokens
            for chip in range(plan["chips"]):
                device.write_l1(chip, plan["count"], metadata)
            _write_residuals(device, plan, states, count)
            result = _forward(device, firmware, plan, [row[-1] for row in rows])
            if cached and profile_path is not None:
                batch = [
                    dict(slot=row[-2], position=row[-1], decode=bool(decode_mask & (1 << i)))
                    for i, row in enumerate(rows)
                ]
                for phase in device.phases[-3:]:
                    phase.update(batch=batch, generation=generation)
                    if count == 1:  # Preserve the original one-token profile fields.
                        phase.update(slot=batch[0]["slot"], position=batch[0]["position"])
            destination.write(result)
            destination.flush()


if __name__ == "__main__":
    # Keep native simulator diagnostics out of the binary response stream.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        _serve(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None, sys.stdin.buffer, output)
