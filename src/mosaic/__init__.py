"""Native compilation of Composit graphs for x86."""

from mosaic.backends.x86.passes.evaluate import compile, evaluate

__all__ = ["compile", "evaluate"]
