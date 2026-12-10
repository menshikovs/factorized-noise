# Procedural Generation

`factorized_noise.procedural` is a thin NumPy layer over `noise.sample_batch`. It builds
coordinate blocks, calls the native batch API (no per-element Python callbacks) and
assembles the result. It never changes the base field or its normalization.

> **Important — what is and is not an FGN field.** A single call of `noise.sample` is the
> verified Factorized Gradient Noise. Octave sums, ridge transforms, `abs` (turbulence), min-max
> image normalization and any other nonlinear or multi-field composition are **not** FGN
> fields: the moment, covariance, continuity-class and limit properties proved for the base
> fields are *not* inherited by `fbm`, `ridged` or `turbulence`. For example `ridged` and
> `turbulence` are only Lipschitz-continuous, not differentiable where the base field
> changes sign. The helpers are conveniences, not mathematical claims.

## Functions

| Function | Result |
| --- | --- |
| `fbm(noise, points, octaves=4, lacunarity=2.0, gain=0.5, ...)` | values `(count,)` at explicit points |
| `ridged(noise, points, ..., ridge_offset=1.0, ridge_sharpness=1.75, ridge_power=2.0)` | ridged multifractal values |
| `turbulence(noise, points, ...)` | sum of absolute values |
| `heightmap(noise, width, height, scale=0.02, octaves=1, mode="fbm", ...)` | `(height, width)` |
| `texture2d(noise, width, height, normalize="minmax", output="float", ...)` | image in `[0, 1]` (or `uint8`) |
| `volume3d(noise, width, height, depth, ...)` | `(depth, height, width)` |
| `sample_slice(noise, shape, axes=None, spacing=1.0, origin=0.0, ...)` | N-D grid in `meshgrid("ij")` order |
| `linear_path`, `circle_path` | path helpers for animation |
| `frames(noise, width, height, count, time_axes=(2, 3), path=None, ...)` | lazy iterator of frames |
| `loop_animation(noise, width, height, frame_count, radius=0.33, center=(0, 0), ...)` | seamless loop `(frames, height, width)` |

### Octave composition

Octave `k` samples at `x * lacunarity**k` with weight `gain**k`. By default each octave uses an
independent seed derived from the sampler's seed (`seed + k * 0x9E3779B97F4A7C15 mod 2**64`),
as in the project showcase; pass `independent_octaves=False` to reuse the same field. The sum
is **not rescaled** unless you pass `normalization="sum"` (divide by the sum of weights) or
`"rms"` (divide by the root of the sum of squared weights). `ridged` computes
`weight * (offset - sharpness * |v|)**power` per octave; `turbulence` sums `weight * |v|`.
`frequency_axes` restricts the scaling to a subset of axes.

### Grids and axes

* `scale` is the lattice distance between adjacent samples (features are about `1/scale`
  samples wide). `origin` shifts the grid.
* `dimension` and `fixed` slice a higher-dimensional field; unspecified fixed coordinates
  default to `0.5`.
* Image arrays are indexed `[row, column] = [y, x]`; volumes `[z, y, x]`; `sample_slice` follows
  `numpy.meshgrid(..., indexing="ij")` for the axes you list.
* Memory is bounded: points are evaluated in blocks of at most `block_bytes` (default 32 MiB)
  of coordinates, so a `512³` volume does not allocate a `512³ × n` coordinate array.
* `dtype=` selects the output dtype (computation is always float64).
* `threads=` is forwarded to `sample_batch`.

### Textures

`texture2d` defaults to `normalize="minmax"`, which stretches the *result* to `[0, 1]` for
display — an image-processing step that depends on the data it sees, so two textures
normalized separately are not comparable. Use `normalize="none"` to keep raw values;
`output="uint8"` quantizes to 8 bits.

### Animation

`frames` moves chosen *extra* coordinates frame by frame while the image axes stay on the grid:

```python
from factorized_noise import ScalarNoise
from factorized_noise.procedural import frames, linear_path, loop_animation

noise = ScalarNoise(42, rank=4)
for frame in frames(
    noise,
    256,
    256,
    24,
    time_axes=(4, 5),
    path=linear_path([0.2, 0.4], [0.03, -0.02]),
    scale=0.03,
    octaves=3,
    dimension=6,
):
    ...  # one frame in memory at a time

loop = loop_animation(noise, 256, 256, 60, scale=0.03, octaves=3, radius=0.4)
```

`loop_animation` drives two extra axes around a circle, so playback after the last frame
returns to frame 0 with the same step as every other frame — no seam. This works because the
field is a smooth function of those two coordinates and the circle is closed. The two extra
axes are *absolute* coordinates and `fixed` does not apply to them.

### Performance note

Procedural helpers do the heavy work natively, but constructing coordinate blocks in NumPy
costs time too. The benchmark suites separate the two; see the
[performance guide](performance-guide.md).

### Optional graphics dependencies

The package depends only on NumPy. Plotting and image export are extras
(`pip install "factorized-noise[viz]"` pulls in matplotlib and Pillow) used by the
`examples/showcase/` scripts only.
