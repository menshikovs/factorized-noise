# High-Dimensional Sampling

FGN is defined for every dimension from 1 to 65 536 with the same sampler object; the
dimension of a call is the length of its point. Classical Perlin noise contracts `2^n`
corner gradients per evaluation and is rarely used above 4–5 dimensions. For a fixed rank,
FGN evaluation and the exact analytical gradient cost time linear in `n`.

```python
import numpy as np
from factorized_noise import ScalarNoise

noise = ScalarNoise(seed=7, rank=4)
point = np.random.default_rng(1).random(4096) * 10
value, gradient = noise.value_gradient(point)  # gradient.shape == (4096,)
```

## Slicing a high-dimensional field

A 2-D image is a slice of an `n`-dimensional field: two coordinates vary on a grid and the
rest are held fixed. Different fixed values give different, statistically similar images;
moving the fixed coordinates continuously animates the image.

```python
from factorized_noise.procedural import sample_slice, texture2d

# Image: axes 0 and 1 vary in a 6-D field; axes 2..5 are fixed.
img = texture2d(
    noise, 512, 512, scale=0.03, dimension=6, fixed={2: 0.31, 3: 0.77, 4: 0.13, 5: 0.59}
)

# Any number of varying axes: array dimension a runs along axes[a] ("ij" order).
cube = sample_slice(noise, (64, 64, 64), axes=(0, 5, 17), dimension=32, spacing=0.05)
```

Unspecified fixed coordinates default to `0.5` (a cell centre). Note that the field is
exactly zero at integer lattice nodes (points whose coordinates are *all* integers), so a grid
with `spacing=1.0` whose fixed coordinates are also integers samples only zeros.

## Things worth knowing

* **Per-point cost** grows linearly with `n` (and rank); the
  [performance guide](performance-guide.md) has measured figures for one machine.
* **Coordinates must stay within ±2^40**, and precision decreases with magnitude:
  near `2^40` adjacent `float64` values are `2^-12` apart. Keep working coordinates modest
  and use offsets in the fixed axes instead of huge ones.
* **Value statistics** depend on dimension and rank only through the fixed normalizations
  of the specification; the library never rescales outputs behind your back.
* **Octonion Tree** is a rank-one model whose tree shape depends on the dimension, which is
  taken from the length of each point.
* **Batches** share one dimension. Use `sample_batch` for many points and `threads=` to
  control parallelism.
* **Memory** of a cache grows with the dimension (and, for the quaternion and scalar
  samplers, the rank); `cache.nbytes` reports the retained size.
