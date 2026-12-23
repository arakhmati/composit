"""Compile Composit graphs with x86 or Sonic, including the Sonic Blackhole target."""

from mosaic.backends.x86.passes.evaluate import compile, evaluate
from mosaic.backends.sonic.runtime import compile_graph

__all__ = ["compile", "compile_graph", "evaluate"]
