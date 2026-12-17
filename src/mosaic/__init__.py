"""Native compilation of Composit graphs with the x86 and Sonic CPU backends."""

from mosaic.backends.x86.passes.evaluate import compile, evaluate
from mosaic.backends.sonic.runtime import compile_graph

__all__ = ["compile", "compile_graph", "evaluate"]
