"""Pure-Python reference implementation of FGN sampler v2.

This package is the independent oracle used by the test suite and the
benchmarks. It is intentionally slow and simple, is not installed with the
wheel, and mirrors the arithmetic of the original research reference
implementation (without the historical v1 sampler).
"""

from . import octonion, philox, quaternion, scalar

__all__ = ["octonion", "philox", "quaternion", "scalar"]
