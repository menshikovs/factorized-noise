# API Reference

Both languages expose the same three samplers, each with a cache type. The Rust crate
documentation (`cargo doc --open`, or docs.rs after release) is the authoritative Rust
reference; the Python signatures are in `python/factorized_noise/_native.pyi` and in the
docstrings (`help(factorized_noise.ScalarNoise)`).

## Python

### Constants

| Name | Value |
| --- | --- |
| `__version__` | package version, from the Rust crate (`"0.1.0"`) |
| `COORDINATE_LIMIT` | `2.0**40` — largest admitted absolute coordinate |
| `MAX_DIMENSION` | `65536` |
| `MAX_RANK` | `65536` |

### Samplers

`ScalarNoise(seed, rank=1)`, `QuaternionNoise(seed, rank=1)`, `OctonionNoise(seed, rank=1)`
(`rank` must be `1`; the Octonion Tree is rank-one).

* `seed`: integer in `[0, 2**64 - 1]`; `rank`: integer in `[1, 65536]`.
* Properties `seed`, `rank`. Instances are immutable, hashable, comparable (`==`) and
  picklable. `with_seed(seed)` returns a sampler of the same type and rank with another seed.

| Method | Input | Output |
| --- | --- | --- |
| `sample(point)` | point, length `n` in `1..=65536` | Python `float` |
| `gradient(point)` | point | `float64` array `(n,)` |
| `value_gradient(point)` | point | `(float, float64 array (n,))` |
| `sample_batch(points, *, threads=None)` | array-like `(count, n)` | `float64` array `(count,)` |
| `value_gradient_batch(points, *, threads=None)` | array-like `(count, n)` | `(values (count,), gradients (count, n))` |
| `create_cache(point)` | point | the matching cache |

*Points* are lists, tuples or 1-D arrays of real numbers. Accepted array dtypes: floating
point up to 64 bits and signed/unsigned integers (converted with `astype(float64)`). Rejected with `TypeError`: complex,
boolean, string, object and extended-precision (`longdouble` wider than 64 bits). Fortran,
strided, negative-stride and read-only arrays are accepted and give the same results as
their C-contiguous copies.

`threads`: `None` runs batches of at least 128 points on the global rayon pool and smaller
ones sequentially; `1` is sequential; `k > 1` uses a dedicated `k`-thread pool (cached per
`k`); `0` raises `ValueError`. Results do not depend on `threads`. The GIL is released during
the native computation; inputs are copied into an owned buffer first, so the GIL release is
memory-safe even if another thread mutates the original array. Zero-copy is **not** promised.

### Caches

`ScalarCache`, `QuaternionCache`, `OctonionCache` (created with `noise.create_cache(point)`).

| Member | Description |
| --- | --- |
| `value` | current field value at the stored point |
| `dimension`, `seed`, `rank` | properties |
| `point` | copy of the stored point (`float64` array) |
| `nbytes` | approximate bytes retained |
| `update(axis, value)` | set one coordinate; `IndexError` for a bad axis, `ValueError` for a bad value; cache unchanged on error |
| `update_many(axes, values)` | apply edits in order; all validated first, nothing applied on error |
| `reset(point)` | replace the point (same dimension) and rebuild |
| `rebuild()` | recompute all state from the stored coordinates |

### Errors

| Condition | Exception |
| --- | --- |
| empty point, NaN/∞, `|x| > 2**40`, dimension > 65 536, bad seed/rank, ragged or wrong-shape input, mismatched `axes`/`values` lengths | `ValueError` |
| axis out of bounds | `IndexError` |
| unsupported dtype or non-numeric input | `TypeError` |

### `factorized_noise.procedural`

See [procedural-generation.md](procedural-generation.md).

## Rust

```text
ScalarNoise::new(seed: u64, rank: usize) -> Result<Self>
QuaternionNoise::new(seed: u64, rank: usize) -> Result<Self>
OctonionNoise::new(seed: u64) -> Self                       // infallible, rank() == 1

sampler.seed(), sampler.rank(), sampler.with_seed(seed)
sampler.sample(&[f64]) -> Result<f64>
sampler.gradient(&[f64]) -> Result<Vec<f64>>
sampler.value_gradient(&[f64]) -> Result<(f64, Vec<f64>)>
sampler.value_gradient_into(&[f64], &mut [f64]) -> Result<f64>   // no allocation
sampler.sample_batch(&[f64], dimension) -> Result<Vec<f64>>
sampler.sample_batch_into(&[f64], dimension, &mut [f64]) -> Result<()>
sampler.value_gradient_batch(&[f64], dimension) -> Result<(Vec<f64>, Vec<f64>)>
sampler.value_gradient_batch_into(&[f64], dimension, &mut [f64], &mut [f64]) -> Result<()>
sampler.par_sample_batch_into(...)              // feature "parallel"
sampler.par_value_gradient_batch_into(...)      // feature "parallel"
sampler.create_cache(&[f64]) -> Result<Cache>

cache.value(), cache.dimension(), cache.point(), cache.noise(), cache.retained_bytes()
cache.update(axis, value) -> Result<()>
cache.update_many(&[(axis, value)]) -> Result<()>
cache.reset(&[f64]) -> Result<()>
cache.rebuild()
```

Batches are flat row-major buffers (`points.len() == count * dimension`). All points are
validated before any output is written. `Error` is `#[non_exhaustive]`; variants cover empty
points, zero or oversized rank/dimension, non-finite or out-of-range coordinates (with the
axis and value), shape mismatches, axis out of bounds, and `AtPoint` (the index of the first
invalid point of a batch, wrapping the cause). The crate forbids `unsafe` code. Batch results
from `par_*` methods are bit-identical to sequential ones.

The low-level `philox` module exposes the Philox4x32-10 block function used for addressing
(`philox::block`), so independent implementations can verify the counter layout.
