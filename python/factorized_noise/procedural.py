"""Procedural-generation helpers built on the public FGN API.

Everything here is a thin NumPy layer over ``noise.sample_batch``: the base field
and its normalization are never modified. Grids are evaluated in bounded-memory
blocks, so a large volume never materializes a coordinate array for all of its
points at once.

.. important::

   Octave sums, ridge transforms, ``abs`` (turbulence) and any other nonlinear
   composition are *not* FGN fields. The moment, covariance, continuity-class and
   limit properties established for the base fields are **not** inherited by
   ``fbm``, ``ridged`` or ``turbulence`` outputs (for example, ``ridged`` and
   ``turbulence`` are only Lipschitz-continuous, not differentiable where the
   base field changes sign). Per-octave amplitudes follow ``gain ** octave`` and
   frequencies ``lacunarity ** octave``; no hidden rescaling is applied unless
   you request ``normalization=`` or ``normalize=`` explicitly.

Array conventions
-----------------
* ``fbm``/``ridged``/``turbulence``: ``points`` has shape ``(count, dimension)``;
  the result has shape ``(count,)``.
* ``heightmap``/``texture2d``: shape ``(height, width)``; ``result[j, i]`` is the
  field at ``origin[0] + i * scale`` along ``axes[0]`` and ``origin[1] + j * scale``
  along ``axes[1]`` (rows are the second axis, columns the first, as in images).
* ``volume3d``: shape ``(depth, height, width)``; ``result[k, j, i]`` with ``i``
  along ``axes[0]`` (fastest), ``j`` along ``axes[1]``, ``k`` along ``axes[2]``.
* ``sample_slice``: ``numpy.meshgrid(..., indexing="ij")`` order - array
  dimension ``a`` runs along ``axes[a]``.
* ``frames``/``loop_animation``: frames are stacked on a leading axis.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

__all__ = [
    "circle_path",
    "fbm",
    "frames",
    "heightmap",
    "linear_path",
    "loop_animation",
    "ridged",
    "sample_slice",
    "texture2d",
    "turbulence",
    "volume3d",
]

Mode = Literal["fbm", "ridged", "turbulence"]
Normalization = Literal["sum", "rms"] | None

#: Golden-ratio increment used to derive per-octave seeds (as in the FGN showcase).
SEED_STEP = 0x9E3779B97F4A7C15
_MASK64 = (1 << 64) - 1
#: Default budget (bytes) for the coordinate block of one native call.
DEFAULT_BLOCK_BYTES = 32 * 1024 * 1024
#: Default value of unspecified fixed coordinates (a cell centre).
DEFAULT_FIXED_VALUE = 0.5


class NoiseLike(Protocol):
    """The part of a noise object used by this module."""

    @property
    def seed(self) -> int: ...

    def with_seed(self, seed: int) -> Any: ...

    def sample_batch(
        self, points: ArrayLike, *, threads: int | None = None
    ) -> NDArray[np.float64]: ...


# ------------------------------------------------------------- validation ---


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_octaves(octaves: int, lacunarity: float, gain: float) -> tuple[int, float, float]:
    octaves = _positive_int("octaves", octaves)
    if octaves > 64:
        raise ValueError("octaves must be at most 64")
    lacunarity = _finite("lacunarity", lacunarity)
    gain = _finite("gain", gain)
    if lacunarity <= 0:
        raise ValueError("lacunarity must be positive")
    if gain < 0:
        raise ValueError("gain must be non-negative")
    return octaves, lacunarity, gain


def _as_points(points: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(points)
    if arr.dtype.kind not in "fiu" or (arr.dtype.kind == "f" and arr.dtype.itemsize > 8):
        raise TypeError(f"unsupported dtype {arr.dtype} for coordinates")
    if arr.ndim != 2:
        raise ValueError(f"points must have shape (count, dimension), got {arr.shape}")
    return arr.astype(np.float64, copy=False)


# ---------------------------------------------------------------- octaves ---


def _octave_noises(noise: NoiseLike, octaves: int, independent: bool) -> list[Any]:
    """Octave 0 uses ``noise``; later octaves use derived seeds if ``independent``."""
    if not independent:
        return [noise] * octaves
    base = int(noise.seed)
    return [
        noise if o == 0 else noise.with_seed((base + SEED_STEP * o) & _MASK64)
        for o in range(octaves)
    ]


def _transform(
    kind: Mode, values: NDArray[np.float64], offset: float, sharpness: float, power: float
) -> NDArray[np.float64]:
    if kind == "fbm":
        return values
    if kind == "turbulence":
        return np.abs(values)
    return np.maximum(offset - sharpness * np.abs(values), 0.0) ** power


def _amplitudes(octaves: int, gain: float) -> list[float]:
    return [gain**o for o in range(octaves)]


def _normalizer(normalization: Normalization, amplitudes: Sequence[float]) -> float:
    if normalization is None:
        return 1.0
    if normalization == "sum":
        total = math.fsum(amplitudes)
    elif normalization == "rms":
        total = math.sqrt(math.fsum(a * a for a in amplitudes))
    else:
        raise ValueError("normalization must be None, 'sum' or 'rms'")
    if total == 0.0:
        raise ValueError("amplitudes are all zero; cannot normalize")
    return 1.0 / total


def _octave_sum(
    noise: NoiseLike,
    points: NDArray[np.float64],
    kind: Mode,
    *,
    octaves: int,
    lacunarity: float,
    gain: float,
    frequency_axes: Sequence[int] | None,
    independent_octaves: bool,
    normalization: Normalization,
    threads: int | None,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
) -> NDArray[np.float64]:
    octaves, lacunarity, gain = _check_octaves(octaves, lacunarity, gain)
    noises = _octave_noises(noise, octaves, independent_octaves)
    amplitudes = _amplitudes(octaves, gain)
    factor = _normalizer(normalization, amplitudes)
    axes = None if frequency_axes is None else list(frequency_axes)
    if axes is not None:
        for a in axes:
            if not 0 <= a < points.shape[1]:
                raise IndexError(
                    f"frequency axis {a} is out of bounds for dimension {points.shape[1]}"
                )
    total = np.zeros(points.shape[0], dtype=np.float64)
    frequency = 1.0
    for amplitude, octave_noise in zip(amplitudes, noises, strict=True):
        if frequency == 1.0:
            q = points
        else:
            q = points.copy()
            if axes is None:
                q *= frequency
            else:
                q[:, axes] *= frequency
        values = octave_noise.sample_batch(q, threads=threads)
        total += amplitude * _transform(kind, values, ridge_offset, ridge_sharpness, ridge_power)
        frequency *= lacunarity
    if factor != 1.0:
        total *= factor
    return total


def fbm(
    noise: NoiseLike,
    points: ArrayLike,
    *,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    frequency_axes: Sequence[int] | None = None,
    independent_octaves: bool = True,
    normalization: Normalization = None,
    threads: int | None = None,
) -> NDArray[np.float64]:
    """Fractional Brownian motion: ``sum_o gain**o * noise_o(lacunarity**o * p)``.

    ``points`` has shape ``(count, dimension)``. ``frequency_axes`` restricts the
    frequency scaling to those coordinate axes (default: all). With
    ``independent_octaves=True`` octave ``o > 0`` uses
    ``noise.with_seed(seed + SEED_STEP * o)``; otherwise every octave reuses
    ``noise``. ``normalization`` is ``None`` (raw sum), ``"sum"`` (divide by the sum
    of amplitudes, a magnitude bound heuristic) or ``"rms"`` (divide by the root of
    the sum of squared amplitudes, which equals unit variance only if the octaves
    were independent with unit variance - no such claim is made).

    The result is a nonlinear/linear *composition*, not an FGN field.
    """
    return _octave_sum(
        noise,
        _as_points(points),
        "fbm",
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        frequency_axes=frequency_axes,
        independent_octaves=independent_octaves,
        normalization=normalization,
        threads=threads,
    )


def ridged(
    noise: NoiseLike,
    points: ArrayLike,
    *,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
    frequency_axes: Sequence[int] | None = None,
    independent_octaves: bool = True,
    normalization: Normalization = None,
    threads: int | None = None,
) -> NDArray[np.float64]:
    """Ridged octave sum: each octave contributes ``max(offset - sharpness*|v|, 0)**power``.

    The defaults (``1``, ``1.75``, ``2``) reproduce the ridge transform of the
    project's mountain showcase. The transform is not differentiable where the base
    field changes sign and is bounded in ``[0, offset**power]`` per octave.
    """
    return _octave_sum(
        noise,
        _as_points(points),
        "ridged",
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        frequency_axes=frequency_axes,
        independent_octaves=independent_octaves,
        normalization=normalization,
        threads=threads,
        ridge_offset=_finite("ridge_offset", ridge_offset),
        ridge_sharpness=_finite("ridge_sharpness", ridge_sharpness),
        ridge_power=_finite("ridge_power", ridge_power),
    )


def turbulence(
    noise: NoiseLike,
    points: ArrayLike,
    *,
    octaves: int = 4,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    frequency_axes: Sequence[int] | None = None,
    independent_octaves: bool = True,
    normalization: Normalization = None,
    threads: int | None = None,
) -> NDArray[np.float64]:
    """Turbulence: ``sum_o gain**o * |noise_o(lacunarity**o * p)|`` (non-negative)."""
    return _octave_sum(
        noise,
        _as_points(points),
        "turbulence",
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        frequency_axes=frequency_axes,
        independent_octaves=independent_octaves,
        normalization=normalization,
        threads=threads,
    )


# ------------------------------------------------------------------- grids ---


def _as_per_axis(name: str, value: float | Sequence[float], count: int) -> list[float]:
    if np.ndim(value) == 0:
        return [_finite(name, value)] * count  # type: ignore[arg-type]
    values = [_finite(name, v) for v in value]  # type: ignore[union-attr]
    if len(values) != count:
        raise ValueError(f"{name} must be a scalar or have {count} entries, got {len(values)}")
    return values


def _base_vector(
    dimension: int,
    varying: Sequence[int],
    fixed: Mapping[int, float] | Sequence[float] | None,
) -> NDArray[np.float64]:
    base = np.full(dimension, DEFAULT_FIXED_VALUE, dtype=np.float64)
    if fixed is None:
        return base
    if isinstance(fixed, Mapping):
        for axis, value in fixed.items():
            if not 0 <= axis < dimension:
                raise IndexError(f"fixed axis {axis} is out of bounds for dimension {dimension}")
            if axis in varying:
                raise ValueError(f"axis {axis} cannot be both varying and fixed")
            base[axis] = _finite(f"fixed[{axis}]", value)
        return base
    vector = np.asarray(fixed, dtype=np.float64)
    if vector.shape != (dimension,):
        raise ValueError(
            f"fixed must be a mapping or a vector of length {dimension}, got shape {vector.shape}"
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("fixed contains non-finite values")
    result: NDArray[np.float64] = vector.copy()
    return result


def _evaluate_grid(
    *,
    sizes: Sequence[int],
    axes: Sequence[int],
    spacing: Sequence[float],
    origin: Sequence[float],
    base: NDArray[np.float64],
    field: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    block_bytes: int,
    dtype: DTypeLike,
) -> NDArray[Any]:
    """Evaluate ``field`` over a regular grid in bounded-memory blocks (C order)."""
    total = math.prod(sizes)
    out = np.empty(total, dtype=dtype)
    dimension = base.shape[0]
    # Per block: the coordinate matrix plus one octave copy and small temporaries.
    per_point = 8 * dimension * 3 + 64
    block = max(1, min(total, int(block_bytes) // per_point))
    axes_arr = list(axes)
    for start in range(0, total, block):
        stop = min(start + block, total)
        flat = np.arange(start, stop, dtype=np.int64)
        index = np.unravel_index(flat, tuple(sizes))
        pts = np.empty((stop - start, dimension), dtype=np.float64)
        pts[:] = base
        for a, axis in enumerate(axes_arr):
            pts[:, axis] = origin[a] + index[a] * spacing[a]
        out[start:stop] = field(pts)
    return out.reshape(tuple(sizes))


def _resolve_dimension(dimension: int | None, used_axes: Sequence[int], fixed: Any) -> int:
    needed = max(used_axes) + 1
    fixed_needed = 0
    if isinstance(fixed, Mapping) and fixed:
        fixed_needed = max(fixed) + 1
    elif fixed is not None and not isinstance(fixed, Mapping):
        fixed_needed = len(fixed)
    if dimension is None:
        return max(needed, fixed_needed)
    dimension = _positive_int("dimension", dimension)
    if isinstance(fixed, Mapping) and fixed_needed > dimension:
        raise IndexError(
            f"fixed axis {fixed_needed - 1} is out of bounds for dimension {dimension}"
        )
    if dimension < needed:
        raise ValueError(f"dimension {dimension} is too small for the varying axes (need {needed})")
    return dimension


def _check_axes(axes: Sequence[int], count: int) -> list[int]:
    axes = [int(a) for a in axes]
    if len(axes) != count:
        raise ValueError(f"expected {count} varying axes, got {len(axes)}")
    if len(set(axes)) != count or any(a < 0 for a in axes):
        raise ValueError("axes must be distinct non-negative integers")
    return axes


def _make_field(
    noise: NoiseLike,
    mode: Mode | None,
    options: dict[str, Any],
    varying: Sequence[int],
    threads: int | None,
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    if mode is None:
        return lambda pts: noise.sample_batch(pts, threads=threads)
    if mode not in ("fbm", "ridged", "turbulence"):
        raise ValueError("mode must be 'fbm', 'ridged' or 'turbulence'")
    frequency_axes = options.pop("frequency_axes", None)
    if frequency_axes is None:
        frequency_axes = list(varying)
    # Fail fast on invalid octave parameters, before any grid work.
    _check_octaves(
        options.get("octaves", 4), options.get("lacunarity", 2.0), options.get("gain", 0.5)
    )
    _normalizer(
        options.get("normalization"),
        _amplitudes(options.get("octaves", 4), options.get("gain", 0.5)),
    )
    ridge: dict[str, Any] = {
        k: _finite(k, options[k])
        for k in ("ridge_offset", "ridge_sharpness", "ridge_power")
        if k in options
    }
    common: dict[str, Any] = {
        k: options[k]
        for k in ("octaves", "lacunarity", "gain", "independent_octaves", "normalization")
        if k in options
    }
    common.setdefault("independent_octaves", True)
    common.setdefault("normalization", None)
    common.setdefault("octaves", 4)
    common.setdefault("lacunarity", 2.0)
    common.setdefault("gain", 0.5)

    def field(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        return _octave_sum(
            noise,
            pts,
            mode,
            frequency_axes=frequency_axes,
            threads=threads,
            **common,
            **ridge,
        )

    return field


def sample_slice(
    noise: NoiseLike,
    sizes: Sequence[int],
    *,
    axes: Sequence[int] | None = None,
    spacing: float | Sequence[float] = 1.0,
    origin: float | Sequence[float] = 0.0,
    fixed: Mapping[int, float] | Sequence[float] | None = None,
    dimension: int | None = None,
    mode: Mode | None = None,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    frequency_axes: Sequence[int] | None = None,
    independent_octaves: bool = True,
    normalization: Normalization = None,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
    threads: int | None = None,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    dtype: DTypeLike = np.float64,
) -> NDArray[Any]:
    """Sample a regular grid on an axis-aligned slice of a high-dimensional field.

    ``sizes[a]`` points are taken along coordinate axis ``axes[a]`` at positions
    ``origin[a] + i * spacing[a]``; all other coordinates stay at the values given
    by ``fixed`` (a ``{axis: value}`` mapping or a full vector; unspecified
    coordinates default to ``0.5``). ``dimension`` is the dimension of the field
    being sliced (default: just large enough). ``mode=None`` samples the base
    field directly (``octaves`` is then ignored); otherwise octave composition is
    applied exactly as in :func:`fbm`/:func:`ridged`/:func:`turbulence`.

    The result has ``numpy.meshgrid(..., indexing="ij")`` order: array dimension
    ``a`` runs along ``axes[a]``. Memory use is bounded by ``block_bytes`` per
    block plus the output array.

    Raises ``ValueError``/``IndexError`` for inconsistent axes, fixed values or
    dimensions; coordinates that leave the supported domain are rejected by the
    native library with ``ValueError``.
    """
    sizes = [_positive_int("size", s) for s in sizes]
    if not sizes:
        raise ValueError("sizes must not be empty")
    axes = _check_axes(list(range(len(sizes))) if axes is None else axes, len(sizes))
    dim = _resolve_dimension(dimension, axes, fixed)
    base = _base_vector(dim, axes, fixed)
    options = {
        "octaves": octaves,
        "lacunarity": lacunarity,
        "gain": gain,
        "normalization": normalization,
        "independent_octaves": independent_octaves,
        "frequency_axes": frequency_axes,
        "ridge_offset": ridge_offset,
        "ridge_sharpness": ridge_sharpness,
        "ridge_power": ridge_power,
    }
    field = _make_field(noise, mode, options, axes, threads)
    return _evaluate_grid(
        sizes=sizes,
        axes=axes,
        spacing=_as_per_axis("spacing", spacing, len(sizes)),
        origin=_as_per_axis("origin", origin, len(sizes)),
        base=base,
        field=field,
        block_bytes=block_bytes,
        dtype=dtype,
    )


def _grid_options(
    mode: Mode,
    octaves: int,
    lacunarity: float,
    gain: float,
    independent_octaves: bool,
    normalization: Normalization,
    ridge_offset: float,
    ridge_sharpness: float,
    ridge_power: float,
) -> dict[str, Any]:
    return {
        "octaves": octaves,
        "lacunarity": lacunarity,
        "gain": gain,
        "independent_octaves": independent_octaves,
        "normalization": normalization,
        "ridge_offset": ridge_offset,
        "ridge_sharpness": ridge_sharpness,
        "ridge_power": ridge_power,
    }


def _image_grid(
    noise: NoiseLike,
    sizes_array_order: Sequence[int],
    axes: Sequence[int],
    scale: float,
    origin: Sequence[float],
    fixed: Mapping[int, float] | Sequence[float] | None,
    dimension: int | None,
    mode: Mode,
    options: dict[str, Any],
    threads: int | None,
    block_bytes: int,
    dtype: DTypeLike,
) -> NDArray[Any]:
    scale = _finite("scale", scale)
    if scale <= 0:
        raise ValueError("scale must be positive")
    # Array dimension 0 is the slowest (last coordinate axis), as in images.
    array_axes = list(reversed(axes))
    array_origin = list(reversed(list(origin)))
    dim = _resolve_dimension(dimension, axes, fixed)
    base = _base_vector(dim, axes, fixed)
    field = _make_field(noise, mode, dict(options), axes, threads)
    return _evaluate_grid(
        sizes=sizes_array_order,
        axes=array_axes,
        spacing=[scale] * len(array_axes),
        origin=array_origin,
        base=base,
        field=field,
        block_bytes=block_bytes,
        dtype=dtype,
    )


def heightmap(
    noise: NoiseLike,
    width: int,
    height: int,
    *,
    scale: float = 0.02,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    mode: Mode = "fbm",
    axes: Sequence[int] = (0, 1),
    fixed: Mapping[int, float] | Sequence[float] | None = None,
    dimension: int | None = None,
    origin: Sequence[float] = (0.0, 0.0),
    independent_octaves: bool = True,
    normalization: Normalization = None,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
    threads: int | None = None,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    dtype: DTypeLike = np.float64,
) -> NDArray[Any]:
    """A ``(height, width)`` heightmap: a 2-D slice of an ``n``-dimensional field.

    ``result[j, i]`` is the (octave-composed) field at coordinate
    ``origin[0] + i * scale`` on ``axes[0]`` and ``origin[1] + j * scale`` on
    ``axes[1]``; ``scale`` is the lattice distance between adjacent samples, so
    features are about ``1 / scale`` samples wide. Remaining coordinates are held
    at ``fixed`` (default ``0.5``); use ``dimension`` and ``fixed`` to slice a
    higher-dimensional field. ``mode`` is ``"fbm"``, ``"ridged"`` or
    ``"turbulence"`` (nonlinear compositions, see the module notes). Values are not
    rescaled unless ``normalization`` is given.
    """
    width, height = _positive_int("width", width), _positive_int("height", height)
    axes_l = _check_axes(axes, 2)
    origin_l = _as_per_axis("origin", origin, 2)
    options = _grid_options(
        mode,
        octaves,
        lacunarity,
        gain,
        independent_octaves,
        normalization,
        ridge_offset,
        ridge_sharpness,
        ridge_power,
    )
    return _image_grid(
        noise,
        (height, width),
        axes_l,
        scale,
        origin_l,
        fixed,
        dimension,
        mode,
        options,
        threads,
        block_bytes,
        dtype,
    )


def texture2d(
    noise: NoiseLike,
    width: int,
    height: int,
    *,
    scale: float = 0.05,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    mode: Mode = "fbm",
    axes: Sequence[int] = (0, 1),
    fixed: Mapping[int, float] | Sequence[float] | None = None,
    dimension: int | None = None,
    origin: Sequence[float] = (0.0, 0.0),
    normalize: Literal["minmax", "none"] = "minmax",
    output: Literal["float", "uint8"] = "float",
    independent_octaves: bool = True,
    normalization: Normalization = None,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
    threads: int | None = None,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
) -> NDArray[Any]:
    """A display-ready ``(height, width)`` grayscale texture.

    Same sampling as :func:`heightmap`, then an *explicit* per-array affine map:
    ``normalize="minmax"`` (default) rescales the array to ``[0, 1]`` using its own
    minimum and maximum (constant arrays become zeros); ``"none"`` keeps raw values.
    ``output="uint8"`` additionally quantizes ``[0, 1]`` to ``0..255`` (requires
    ``normalize="minmax"``). The min-max map depends on the rendered region, so
    two textures of different regions are not comparable.
    """
    if normalize not in ("minmax", "none"):
        raise ValueError("normalize must be 'minmax' or 'none'")
    if output not in ("float", "uint8"):
        raise ValueError("output must be 'float' or 'uint8'")
    if output == "uint8" and normalize != "minmax":
        raise ValueError("output='uint8' requires normalize='minmax'")
    values = heightmap(
        noise,
        width,
        height,
        scale=scale,
        octaves=octaves,
        lacunarity=lacunarity,
        gain=gain,
        mode=mode,
        axes=axes,
        fixed=fixed,
        dimension=dimension,
        origin=origin,
        independent_octaves=independent_octaves,
        normalization=normalization,
        ridge_offset=ridge_offset,
        ridge_sharpness=ridge_sharpness,
        ridge_power=ridge_power,
        threads=threads,
        block_bytes=block_bytes,
    )
    if normalize == "minmax":
        lo, hi = float(values.min()), float(values.max())
        values = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
    if output == "uint8":
        return np.rint(values * 255.0).astype(np.uint8)
    return values


def volume3d(
    noise: NoiseLike,
    width: int,
    height: int,
    depth: int,
    *,
    scale: float = 0.05,
    octaves: int = 1,
    lacunarity: float = 2.0,
    gain: float = 0.5,
    mode: Mode = "fbm",
    axes: Sequence[int] = (0, 1, 2),
    fixed: Mapping[int, float] | Sequence[float] | None = None,
    dimension: int | None = None,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    independent_octaves: bool = True,
    normalization: Normalization = None,
    ridge_offset: float = 1.0,
    ridge_sharpness: float = 1.75,
    ridge_power: float = 2.0,
    threads: int | None = None,
    block_bytes: int = DEFAULT_BLOCK_BYTES,
    dtype: DTypeLike = np.float64,
) -> NDArray[Any]:
    """A ``(depth, height, width)`` density volume sliced from an ``n``-dimensional field.

    ``result[k, j, i]`` is evaluated at ``i`` along ``axes[0]``, ``j`` along
    ``axes[1]`` and ``k`` along ``axes[2]`` (``x`` varies fastest in memory).
    Evaluated in bounded-memory blocks; the output array itself is
    ``width * height * depth * itemsize`` bytes (use ``dtype=np.float32`` to halve it).
    """
    width, height, depth = (
        _positive_int("width", width),
        _positive_int("height", height),
        _positive_int("depth", depth),
    )
    axes_l = _check_axes(axes, 3)
    origin_l = _as_per_axis("origin", origin, 3)
    options = _grid_options(
        mode,
        octaves,
        lacunarity,
        gain,
        independent_octaves,
        normalization,
        ridge_offset,
        ridge_sharpness,
        ridge_power,
    )
    return _image_grid(
        noise,
        (depth, height, width),
        axes_l,
        scale,
        origin_l,
        fixed,
        dimension,
        mode,
        options,
        threads,
        block_bytes,
        dtype,
    )


# ---------------------------------------------------------------- animation ---


def linear_path(
    start: float | Sequence[float] = 0.0, step: float | Sequence[float] = 0.05
) -> Callable[[int], list[float]]:
    """Path ``frame -> start + frame * step`` (scalars broadcast over the time axes)."""

    def path(frame: int) -> list[float]:
        s = np.atleast_1d(np.asarray(start, dtype=np.float64))
        d = np.atleast_1d(np.asarray(step, dtype=np.float64))
        return [float(v) for v in s + frame * d]

    return path


def circle_path(
    count: int,
    radius: float = 0.33,
    center: Sequence[float] = (0.0, 0.0),
    phase: float = 0.0,
) -> Callable[[int], list[float]]:
    """Closed path ``frame -> center + radius * (cos, sin)(phase + 2*pi*frame/count)``.

    Used with two time axes to loop an animation: ``path(frame + count)`` equals
    ``path(frame)`` up to floating-point rounding of the angle, and consecutive
    frames are always the same distance apart on the circle.
    """
    count = _positive_int("count", count)
    radius = _finite("radius", radius)
    cx, cy = _as_per_axis("center", center, 2)
    phase = _finite("phase", phase)

    def path(frame: int) -> list[float]:
        angle = phase + 2.0 * math.pi * frame / count
        return [cx + radius * math.cos(angle), cy + radius * math.sin(angle)]

    return path


def frames(
    noise: NoiseLike,
    width: int,
    height: int,
    count: int,
    *,
    time_axes: Sequence[int] = (2, 3),
    path: Callable[[int], Sequence[float]] | None = None,
    **kwargs: Any,
) -> Iterator[NDArray[Any]]:
    """Yield ``count`` heightmap frames while the ``time_axes`` coordinates follow ``path``.

    ``path(frame)`` returns one value per entry of ``time_axes`` (default:
    :func:`linear_path` with step 0.05 on every time axis). The spatial axes, scale,
    octaves, mode and every other keyword are forwarded to :func:`heightmap`
    (``fixed`` supplies the remaining coordinates and is overridden on the time
    axes). Frames are generated lazily, so memory use is one frame.
    """
    count = _positive_int("count", count)
    time_axes = [int(a) for a in time_axes]
    axes = kwargs.get("axes", (0, 1))
    if set(time_axes) & {int(a) for a in axes}:
        raise ValueError("time_axes must be disjoint from the spatial axes")
    if len(set(time_axes)) != len(time_axes):
        raise ValueError("time_axes must be distinct")
    path = path or linear_path([0.0] * len(time_axes), [0.05] * len(time_axes))
    fixed = kwargs.pop("fixed", None)
    dimension = kwargs.pop("dimension", None)
    if dimension is None:
        needed = max(list(axes) + time_axes) + 1
        if isinstance(fixed, Mapping) and fixed:
            needed = max(needed, max(fixed) + 1)
        elif fixed is not None and not isinstance(fixed, Mapping):
            needed = max(needed, len(fixed))
        dimension = needed
    for frame in range(count):
        values = list(path(frame))
        if len(values) != len(time_axes):
            raise ValueError(f"path returned {len(values)} values for {len(time_axes)} time axes")
        if isinstance(fixed, Mapping) or fixed is None:
            frame_fixed: Any = dict(fixed or {})
            frame_fixed.update(dict(zip(time_axes, values, strict=True)))
        else:
            vector = np.array(fixed, dtype=np.float64)
            vector[time_axes] = values
            frame_fixed = vector
        yield heightmap(noise, width, height, fixed=frame_fixed, dimension=dimension, **kwargs)


def loop_animation(
    noise: NoiseLike,
    width: int,
    height: int,
    frame_count: int,
    *,
    time_axes: Sequence[int] = (2, 3),
    radius: float = 0.33,
    center: Sequence[float] = (0.0, 0.0),
    dtype: DTypeLike = np.float64,
    **kwargs: Any,
) -> NDArray[Any]:
    """A seamless loop: ``(frame_count, height, width)`` frames on a circle in two extra axes.

    The two ``time_axes`` coordinates trace a circle of the given ``radius`` around
    ``center`` (absolute coordinates on those two axes; ``fixed`` does not apply to
    them). After the last frame the animation returns to frame 0, so repeated
    playback has no seam: the step from the last frame to the first equals every
    other step. All frames are held in memory (``8 * frame_count * height * width``
    bytes for the default ``float64``); use :func:`frames` with :func:`circle_path`
    to stream them. Other keywords are forwarded to :func:`heightmap`.
    """
    frame_count = _positive_int("frame_count", frame_count)
    if len(list(time_axes)) != 2:
        raise ValueError("a seamless loop needs exactly two time axes")
    out = np.empty(
        (frame_count, _positive_int("height", height), _positive_int("width", width)), dtype=dtype
    )
    path = circle_path(frame_count, radius, center)
    for index, frame in enumerate(
        frames(noise, width, height, frame_count, time_axes=time_axes, path=path, **kwargs)
    ):
        out[index] = frame
    return out
