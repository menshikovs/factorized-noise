# factorized-noise

**Factorized Gradient Noise (FGN)** — lattice gradient noise for **any dimension** (1 to 65 536),
with exact analytical gradients and incremental coordinate updates, as one Rust core shared by a
Rust crate and a Python package.

![Gallery of FGN fields generated with this package](https://raw.githubusercontent.com/menshikovs/factorized-noise/main/docs/assets/gallery.png)

<sup>2-D slices of 6-D and 4-D fields (extra coordinates held fixed) rendered by
[`examples/showcase/make_gallery.py`](https://github.com/menshikovs/factorized-noise/blob/main/examples/showcase/make_gallery.py). The last three panels use
octave composition, which is a procedural convenience, not a base FGN field.</sup>

Classical Perlin-style noise needs `2^n` corner contractions per evaluation, so it is rarely
used above four or five dimensions. FGN synthesizes every lattice gradient from per-axis factors
addressed by a counter-based generator (Philox4x32-10). For a fixed rank, one evaluation and the exact
gradient cost time linear in the dimension, and one cached coordinate edit costs amortized `O(rank)`
(scalar) or time logarithmic in the dimension (tree models). The algorithms are those of the
article *Factorized Gradient Noise: Algorithms, Applications and Mathematical Foundations*; this
package implements them and does not re-derive them.

| Package | Install | Import |
| --- | --- | --- |
| Python (≥ 3.10, NumPy) | `pip install factorized-noise` | `import factorized_noise` |
| Rust (edition 2021) | `cargo add factorized-noise` | `use factorized_noise::...` |

> **Status:** version 0.1.0 is built and tested locally but **not yet published**. Until it is,
> install from a source checkout (`pip install .` needs a Rust toolchain). See
> [RELEASE_READINESS.md](https://github.com/menshikovs/factorized-noise/blob/main/RELEASE_READINESS.md) for exactly what has been verified.

## Installation

```bash
pip install factorized-noise          # once released; wheels are abi3 (one wheel per platform)
pip install "factorized-noise[viz]"   # + matplotlib and Pillow for the showcase examples

# from a checkout (builds the Rust extension with maturin):
pip install .
```

```toml
# Cargo.toml
[dependencies]
factorized-noise = "0.1"                                         # once released
# factorized-noise = { version = "0.1", features = ["parallel"] }  # rayon batch methods
```

## Python quick start

```python
import numpy as np
from factorized_noise import ScalarNoise, QuaternionNoise, OctonionNoise

noise = ScalarNoise(seed=42, rank=4)

noise.sample([0.137, 0.271, 0.419])  # float
value, gradient = noise.value_gradient([0.137, 0.271, 0.419])  # exact analytical gradient

points = np.random.default_rng(0).random((1_000_000, 3)) * 10
values = noise.sample_batch(points)  # shape (1_000_000,), runs on all cores

cache = noise.create_cache(points[0])  # incremental evaluation
cache.update(axis=1, value=2.5)  # cheap single-coordinate edit
cache.value
```

Everything is `float64`. Points are lists, tuples or NumPy arrays of any layout; batches are
`(count, dimension)`; invalid input raises `ValueError`.

## Rust quick start

```rust
use factorized_noise::ScalarNoise;

fn main() -> Result<(), factorized_noise::Error> {
    let noise = ScalarNoise::new(42, 4)?;
    let point = [0.137, 0.271, 0.419];

    let (value, gradient) = noise.value_gradient(&point)?;

    let mut cache = noise.create_cache(&point)?;
    cache.update(2, 1.419)?;
    println!("{value} {gradient:?} {}", cache.value());
    Ok(())
}
```

The crate has no Python or NumPy dependency, forbids `unsafe`, and never panics on invalid input
(it returns a typed `Error`).

## Choosing an architecture and a rank

| | `ScalarNoise` | `QuaternionNoise` | `OctonionNoise` |
| --- | --- | --- | --- |
| Factors | unit complex phases | unit quaternions (Hopf `S³`) | octonion tree |
| Rank | 1–65 536 | 1–65 536 | rank-one only |
| Value / gradient | `Θ(R·n)` | `Θ(R·n)` | `Θ(n)` |
| Edit of one coordinate | `O(R)` amortized | `O(R log n)` | `O(log n)` |

`R` is the rank and `n` the dimension. Rank is the number of independent factor products summed per
lattice gradient and multiplies the cost; low ranks are a reasonable start for graphics. The
[Getting Started](https://github.com/menshikovs/factorized-noise/blob/main/docs/getting-started.md) guide and the article discuss the choice; the gallery above
shows all three architectures side by side.

## Analytical gradients

`gradient`, `value_gradient`, and the batch versions return exact derivatives of the implemented field
(not finite differences), for all coordinates at a cost linear in the dimension (a finite-difference gradient would need a separate evaluation per coordinate).
They are checked against central finite differences in the test suite.

## Batches and parallelism

`sample_batch(points)` and `value_gradient_batch(points)` evaluate a whole `(count, dimension)` array in
native code without per-element Python callbacks; the GIL is released while computing. `threads=None`
uses all cores for large batches, `threads=1` is sequential, `threads=k` a dedicated pool.
Results are identical for every thread count. In Rust, enable the `parallel` feature for `par_*` methods.

## Incremental evaluation

```python
cache = noise.create_cache(point)  # one full evaluation
cache.update(axis=12, value=0.75)  # one coordinate
cache.update_many(axes=[0, 1], values=[2.5, -1.5])
cache.value  # current field value
```

Tree caches (quaternion, octonion) reproduce a fresh evaluation bit for bit; the scalar cache is
maintained with compensated sums and rebuilt automatically after every `n` coordinate changes to bound
rounding drift. A failed update leaves the cache unchanged. See
[Incremental evaluation](https://github.com/menshikovs/factorized-noise/blob/main/docs/incremental-evaluation.md).

## Procedural generation

```python
from factorized_noise import ScalarNoise
from factorized_noise.procedural import heightmap, volume3d, loop_animation

noise = ScalarNoise(seed=42, rank=4)
terrain = heightmap(noise, 1024, 1024, scale=0.02, octaves=6, mode="ridged")  # (1024, 1024)
density = volume3d(noise, 128, 128, 128, scale=0.05, octaves=4)  # bounded-memory blocks
loop = loop_animation(noise, 256, 256, 60, scale=0.03, octaves=3)  # seamless loop
```

Also `texture2d`, `fbm`, `ridged`, `turbulence`, `sample_slice` (any axes of a high-dimensional field) and
`frames`. Ready-to-run scripts are in [`examples/`](https://github.com/menshikovs/factorized-noise/tree/main/examples). **Octave sums, ridge transforms,
turbulence and image normalization are nonlinear compositions: they are not FGN fields and do not inherit
the properties proved for the base fields.** See [Procedural generation](https://github.com/menshikovs/factorized-noise/blob/main/docs/procedural-generation.md).

Real renders from the research showcase (generated with the research code and kept unchanged; licensed
CC BY 4.0, see [Licensing](#license)):

| Ridged mountain | Lit cave | Volumetric cloud |
| --- | --- | --- |
| ![mountain](https://raw.githubusercontent.com/menshikovs/factorized-noise/main/docs/assets/mountain.jpg) | ![cave](https://raw.githubusercontent.com/menshikovs/factorized-noise/main/docs/assets/cave.jpg) | ![cloud](https://raw.githubusercontent.com/menshikovs/factorized-noise/main/docs/assets/cloud.jpg) |

## Performance

Measured with the checked-in benchmark suites on one machine (Windows 11, 20 logical CPUs, rustc 1.99,
Python 3.14, release build; run-to-run variation up to ~2×, see the [performance guide](https://github.com/menshikovs/factorized-noise/blob/main/docs/performance-guide.md)):

| Measurement (rank 4) | Result |
| --- | --- |
| Scalar sample, Rust, single thread, `n = 128` / `n = 1024` | ≈ 23 µs / ≈ 248 µs |
| Cached edit of one coordinate, scalar, `n = 128` → `n = 65 536` | ≈ 0.9 µs → ≈ 0.9 µs (full re-evaluation: 24 µs → 12.9 ms) |
| Python call overhead per `sample` (list or `float64` array) | ≈ 0.4–0.5 µs |
| All-cores batch vs one thread (scalar, 16-D) | ≈ 12× (Rust), ≈ 8× (Python) on 20 logical CPUs |

These are timings of this library only. No comparison with, or claim of superiority over, other noise
libraries is made. Reproduce with `cargo bench` and `python benchmarks/bench_python.py`
([protocol](https://github.com/menshikovs/factorized-noise/blob/main/benchmarks/README.md)).

## Mathematical properties

For the base fields (a single call of `sample`): the field is exactly zero at every integer lattice
node; it is `C²` across cell boundaries (quintic fade); the gradient is exact; randomness is a pure
function of `(seed, domain, rank, axis, knot)` through Philox4x32-10. Statistical results (moments,
covariance, spectra, Gaussian limits) are proved in the article, not in this package; the test suite
checks the implementation against a verified reference and golden vectors rather than re-proving them.

## Limitations

* Coordinates must be finite and within ±2⁴⁰; the dimension and rank are at most 65 536; the Octonion
  Tree is rank-one.
* The quaternion model uses the platform's `sin`/`cos`; bit-for-bit equality across platforms is **not**
  claimed (see [Numerical guarantees](https://github.com/menshikovs/factorized-noise/blob/main/docs/numerical-guarantees.md)).
* The field is a lattice noise: it is exactly zero at integer nodes, so grids aligned to the integer lattice
  in every coordinate sample only zeros.
* Python batch calls copy their input once (no zero-copy promise); the native part is fast, NumPy array
  creation is not included in native timings.
* No claim is made that FGN is faster or better than other noise libraries.

## Reproducibility

Seeds fully determine results. The package ships (in the source repository) a pure-Python reference,
golden vectors generated from the historical verified v2 implementation, property-based tests and
benchmark scripts. On Windows x86-64 the Rust core reproduces those golden vectors bit for bit; on other
platforms numerical equivalence within a tolerance is what is tested. Details:
[Numerical guarantees](https://github.com/menshikovs/factorized-noise/blob/main/docs/numerical-guarantees.md).

## Documentation

[Getting Started](https://github.com/menshikovs/factorized-noise/blob/main/docs/getting-started.md) · [API reference](https://github.com/menshikovs/factorized-noise/blob/main/docs/api-reference.md) ·
[Procedural generation](https://github.com/menshikovs/factorized-noise/blob/main/docs/procedural-generation.md) · [High-dimensional sampling](https://github.com/menshikovs/factorized-noise/blob/main/docs/high-dimensional-sampling.md) ·
[Incremental evaluation](https://github.com/menshikovs/factorized-noise/blob/main/docs/incremental-evaluation.md) · [Numerical guarantees](https://github.com/menshikovs/factorized-noise/blob/main/docs/numerical-guarantees.md) ·
[Performance guide](https://github.com/menshikovs/factorized-noise/blob/main/docs/performance-guide.md) · [Reproducibility and citation](https://github.com/menshikovs/factorized-noise/blob/main/docs/reproducibility.md) · [Benchmarks](https://github.com/menshikovs/factorized-noise/blob/main/benchmarks/README.md)

## Citation

Cite the article for the mathematics, experiments and figures, and cite the software separately if you use this package.
Both records are in [`CITATION.cff`](https://github.com/menshikovs/factorized-noise/blob/main/CITATION.cff).

**The article's Zenodo DOI, [10.5281/zenodo.25058208](https://doi.org/10.5281/zenodo.25058208), is reserved and the record is not yet published, so the link does not resolve yet.**
Software version 0.1.0 is prepared in this repository and has not been tagged, released or uploaded to any package index.

<!-- Activate the badge below only after the Zenodo record is published:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25058208.svg)](https://doi.org/10.5281/zenodo.25058208)
-->

```bibtex
% The article DOI is reserved and not yet published.
@techreport{mensikovs2026fgn,
  author      = {Me{\c{n}}{\v{s}}ikovs, Akims},
  title       = {Factorized Gradient Noise: Algorithms, Applications and Mathematical Foundations},
  institution = {Zenodo},
  year        = {2026},
  number      = {Version 1.0},
  doi         = {10.5281/zenodo.25058208},
  note        = {Zenodo DOI reserved, not yet published}
}

@software{mensikovs2026fgnsoftware,
  author  = {Me{\c{n}}{\v{s}}ikovs, Akims},
  title   = {factorized-noise: Factorized Gradient Noise for Python and Rust},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/menshikovs/factorized-noise},
  note    = {Not yet tagged or released}
}
```

## License

The code is released under the [MIT License](https://github.com/menshikovs/factorized-noise/blob/main/LICENSE); third-party notices are in
[THIRD_PARTY_NOTICES.md](https://github.com/menshikovs/factorized-noise/blob/main/THIRD_PARTY_NOTICES.md) and the dependency inventory in [LICENSE_AUDIT.md](https://github.com/menshikovs/factorized-noise/blob/main/LICENSE_AUDIT.md). The article, research data and the showcase images in
`docs/assets` (except `gallery.png`, which is produced by this package's code) are separately licensed under
CC BY 4.0 and are **not** part of the published packages.
