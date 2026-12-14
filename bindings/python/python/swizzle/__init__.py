"""Swizzle Runtime: open engine for running AI locally.

`swizzle.Model` loads a .gguf or .ktc file; `swizzle.llama_cpp` offers the
`Llama` class of llama-cpp-python on top of it.
"""

try:
    from ._swizzle import Model, TextStream, __version__
    __all__ = ["Model", "TextStream", "__version__", "SwizzleRLClient", "GRPORolloutWorker"]
except ImportError:
    __version__ = "0.2.1"
    __all__ = ["__version__", "SwizzleRLClient", "GRPORolloutWorker"]

from .rl import GRPORolloutWorker, SwizzleRLClient
