"""Factorized Gradient Noise (FGN): lattice gradient noise in any dimension.

Three architectures share one Rust core and one numerical contract:

* :class:`ScalarNoise` - unit complex phase factors, rank ``1..65536``;
* :class:`QuaternionNoise` - unit quaternion factors, rank ``1..65536``;
* :class:`OctonionNoise` - the rank-one Octonion Tree.

>>> from factorized_noise import ScalarNoise
>>> noise = ScalarNoise(seed=42, rank=4)
>>> value = noise.sample([0.137, 0.271, 0.419])
>>> value, gradient = noise.value_gradient([0.137, 0.271, 0.419])

Contract (see the documentation for details): seeds are integers in
``[0, 2**64 - 1]``; points have 1 to 65536 float coordinates in
``[-2**40, 2**40]``; ranks are in ``[1, 65536]``. Invalid input raises
``ValueError`` (``IndexError`` for an out-of-range cache axis, ``TypeError``
for unsupported types or dtypes). Arrays are float64; narrower floats and
integer dtypes are converted exactly.

Helpers for textures, terrain and volumes live in
:mod:`factorized_noise.procedural`.
"""

from factorized_noise._native import (
    COORDINATE_LIMIT,
    MAX_DIMENSION,
    MAX_RANK,
    OctonionCache,
    OctonionNoise,
    QuaternionCache,
    QuaternionNoise,
    ScalarCache,
    ScalarNoise,
    __version__,
)

__all__ = [
    "COORDINATE_LIMIT",
    "MAX_DIMENSION",
    "MAX_RANK",
    "OctonionCache",
    "OctonionNoise",
    "QuaternionCache",
    "QuaternionNoise",
    "ScalarCache",
    "ScalarNoise",
    "__version__",
]
