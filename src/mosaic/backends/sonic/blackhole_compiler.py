"""Sonic Blackhole firmware emission for every program and topology."""

import ctypes as ct
from functools import cache
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
from types import MappingProxyType

from extensions.sonic import INCLUDE_DIR
from mosaic.backends.x86.passes.generate_and_compile import _compile
from .blackhole_performance import validate_fidelity

_SOURCE = INCLUDE_DIR / "sonic"
_BOOT = """
.section .boot,"ax"
.global _start
_start:
    j .Lentry
    .org 0x20
    bh_profile_header
.Lentry:
    li sp, 0x180000
    bh_init
    call block
.Lhalt:
    .word 0x0100000f
    j .Lhalt
"""
_LINK = """
ENTRY(_start)
SECTIONS {
  . = 0;
  .text : { *(.boot) *(.text*) *(.rodata*) *(.srodata*) }
  .routes : { *(.routes) }
  .layout : { *(.layout) }
  .data : { *(.data*) *(.sdata*) *(.bss*) *(.sbss*) }
  ASSERT(SIZEOF(.data) == 0, "Unexpected global SRAM use")
  /DISCARD/ : { *(.eh_frame*) *(.note*) *(.comment*) }
}
"""
_METADATA = struct.Struct("<24sI")


@cache
def instructions(fidelity_phases=4):
    """Generate both single-row and tiled instruction bundles in C++26."""
    validate_fidelity(fidelity_phases)
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        library = _compile(
            f"""
#include <sonic/blackhole_isa.hpp>
extern "C" const char* instructions() {{ return sonic::blackhole::isa::assembly_for<{fidelity_phases}>.data(); }}
""",
            Path(tmp),
            backend="sonic",
        )
        library.instructions.restype = ct.c_char_p
        return library.instructions().decode() + (_SOURCE / "blackhole_ops.inc").read_text()


def assemble(source, *, done=None):
    """Link one flat BRISC image, retaining the compile-time layout and routes."""
    for prefix in ("riscv64-linux-gnu-", "riscv64-unknown-elf-"):
        if all(shutil.which(prefix + tool) for tool in ("as", "ld", "objcopy")):
            break
    else:
        raise RuntimeError("Install RISC-V binutils (binutils-riscv64-linux-gnu) to assemble Blackhole firmware")
    with TemporaryDirectory() as tmp:
        obj, elf, script = (Path(tmp) / name for name in ("block.o", "block.elf", "link.ld"))
        script.write_text(_LINK)
        subprocess.run([prefix + "as", *_FLAGS, "-o", obj], input=source.encode(), check=True)
        subprocess.run([prefix + "ld", "-m", "elf32lriscv", "--no-relax", "-T", script, obj, "-o", elf], check=True)

        def extract(section, *extra):
            target = Path(tmp) / section
            sections = [arg for name in (section, *extra) for arg in ("-j", name)]
            subprocess.run([prefix + "objcopy", "-O", "binary", *sections, elf, target], check=True)
            return target.read_bytes()

        layout = {key.rstrip(b"\0").decode(): value for key, value in _METADATA.iter_unpack(extract(".layout"))}
        layout["routes"] = tuple(struct.iter_unpack("<4I", extract(".routes")))
        firmware = extract(".text", ".routes")
        if len(firmware) > (done if done is not None else layout["done"]):
            raise MemoryError("Blackhole firmware exceeds the reserved L1 region")
        return firmware, MappingProxyType(layout)


_FLAGS = ["-march=rv32imf", "-mabi=ilp32f", "-mno-relax"]


def build(path, program, *, profile=False, kernels=(), optimize="-O3", defines=(), fidelity_phases=4):
    """Lower a freestanding C++26 program and its Tensix kernels into a single assembly file."""
    prefix = "riscv64-linux-gnu-"
    compiler = shutil.which(prefix + "g++-14") or shutil.which(prefix + "g++")
    if not compiler:
        raise RuntimeError("Install a RISC-V C++26 compiler (g++-14-riscv64-linux-gnu)")
    result = subprocess.run(
        [
            compiler,
            "-std=c++26",
            "-ffreestanding",
            "-fno-pic",
            "-fno-pie",
            "-fno-stack-protector",
            "-fno-exceptions",
            "-fno-rtti",
            "-fno-tree-loop-distribute-patterns",
            "-nostdlib",
            optimize,
            "-fno-math-errno",
            "-ffp-contract=fast",
            *(["-DSONIC_PROFILE"] if profile else []),
            *("-D" + name for name in defines),
            *_FLAGS,
            "-I",
            _SOURCE,
            "-S",
            program,
            "-o",
            "-",
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode:
        if "SONIC_MEMORY_BUDGET_EXCEEDED" in result.stderr:
            raise MemoryError("Blackhole scratch and stack exceed the available L1 memory")
        raise RuntimeError(f"Blackhole firmware compilation failed\n{result.stderr}")
    source = result.stdout
    if profile:
        source += "\n.equ SONIC_PROFILE, 1\n"
    assembly = (
        source + instructions(fidelity_phases) + _BOOT + "".join((_SOURCE / name).read_text() for name in kernels)
    )
    path.write_text(assembly)
    return assemble(assembly)
