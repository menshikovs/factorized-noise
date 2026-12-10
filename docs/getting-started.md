# Getting Started

Factorized Gradient Noise (FGN) is lattice gradient noise that works in any dimension
from 1 to 65 536. Instead of storing or contracting `2^n` corner gradients, each lattice
gradient is synthesized from per-axis factors addressed by a counter-based generator
(Philox4x32-10), so the cost of one evaluation, one analytical gradient and one cached
coordinate update does not grow exponentially with the dimension.

The same Rust core is used by both packages:

| You write | Install | Import |
| --- | --- | --- |
| Python | `pip install factorized-noise` | `import factorized_noise` |
| Rust | `cargo add factorized-noise` | `use factorized_noise::...` |

> **Release status.** Version 0.1.0 has been built and tested locally but is not yet
> published to PyPI or crates.io (see `RELEASE_READINESS.md`). Until it is, install from a
> source checkout: `pip install .` (needs a Rust toolchain) or a path/git dependency in
> Cargo.

## Python in five minutes

```python
import numpy as np
from factorized_noise import ScalarNoise, QuaternionNoise, OctonionNoise

noise = ScalarNoise(seed=42, rank=4)
noise.sample([0.137, 0.271, 0.419])  # one point, any length 1..65536
noise.value_gradient(np.full(64, 0.3))  # value and exact analytical gradient

points = np.random.default_rng(0).random((100_000, 3)) * 10
values = noise.sample_batch(points)  # shape (100000,), no Python callbacks
cache = noise.create_cache(points[0])  # incremental evaluation
cache.update(axis=1, value=2.5)
cache.value
```

* Points are lists, tuples or one-dimensional arrays; batches are `(count, dimension)`.
* The dimension is simply the length of the point. All points of a sampler may have any
  length, but a batch has one dimension.
* Everything is computed in `float64`; `float32` and integer arrays are converted exactly,
  complex, boolean, string and object arrays are rejected with `TypeError`.
* Invalid input raises `ValueError` (or `IndexError` for an axis out of range).

Procedural helpers (heightmaps, textures, volumes, octaves, animation) live in
`factorized_noise.procedural`; see [procedural-generation.md](procedural-generation.md).

## Rust in five minutes

```rust
use factorized_noise::ScalarNoise;

fn main() -> Result<(), factorized_noise::Error> {
    let noise = ScalarNoise::new(42, 4)?;
    let point = [0.137, 0.271, 0.419];

    let value = noise.sample(&point)?;
    let (_value, gradient) = noise.value_gradient(&point)?;

    let mut cache = noise.create_cache(&point)?;
    cache.update(2, 1.419)?;

    // Batches take a flat row-major buffer and the dimension.
    let flat = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let values = noise.sample_batch(&flat, 3)?;
    println!("{value} {gradient:?} {} {values:?}", cache.value());
    Ok(())
}
```

Enable the `parallel` feature for `par_*` batch methods on the rayon pool.
Every public function returns a typed `Error`; none panics on invalid input.

## Choosing an architecture

| | `ScalarNoise` | `QuaternionNoise` | `OctonionNoise` |
| --- | --- | --- | --- |
| Rank | 1–65 536 | 1–65 536 | one (no rank) |
| Evaluation | `O(n·rank)` | `O(n·rank)` | `O(n)` |
| Cache update | amortized `O(rank)` | `O(rank·log n)` | `O(log n)` |
| Pick it when | you want the cheapest sampler and the cheapest edits at low rank | you want the Hopf `S^3` construction | you want rank-one noise with logarithmic edits in very high dimension |

These are the algorithmic costs of the implementation; see the
[performance guide](performance-guide.md) for measured timings on one machine. Which
architecture *looks* best is a matter of taste: the gallery in the README shows all of
them.

### Choosing a rank

Rank is the number of independent factor products summed per lattice gradient; cost grows
linearly with it. The statistical effect of rank is analysed in the accompanying article;
low ranks (for example 1–4) are a reasonable starting point for graphics, and the
rank-comparison example prints sample statistics for several ranks. The normalization
(`sqrt(2/(n·rank))` for scalar, `2/sqrt(n·rank)` for quaternion, `sqrt(8/n)` for octonion)
is fixed by the specification and is part of the numerical contract.

## Where to go next

* [API reference](api-reference.md)
* [High-dimensional sampling](high-dimensional-sampling.md)
* [Incremental evaluation](incremental-evaluation.md)
* [Procedural generation](procedural-generation.md)
* [Numerical guarantees](numerical-guarantees.md)
* [Performance guide](performance-guide.md)
