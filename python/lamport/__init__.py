"""Lamport: planning, sizing and orchestration for LLM inference.

The heavy lifting is in the Rust core (``lamport._core``); this package is the Python API and CLI.
``lamport.reference`` is an independent NumPy reference model used as the test oracle.
"""

from lamport._core import __version__

__all__ = ["__version__"]
