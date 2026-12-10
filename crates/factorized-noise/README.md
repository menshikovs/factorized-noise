# factorized-noise

**Factorized Gradient Noise (FGN)** in Rust: lattice gradient noise for any dimension from 1 to 65 536,
with exact analytical gradients, batch evaluation and incremental coordinate updates.

* Three architectures with one numerical contract: `ScalarNoise`, `QuaternionNoise`, `OctonionNoise`
  (rank-one Octonion Tree).
* One evaluation and the exact gradient cost time linear in the dimension for a fixed rank; a cached
  coordinate edit costs amortized `O(rank)` (scalar) or time logarithmic in the dimension (trees).
* Randomness is a pure function of `(seed, domain, rank, axis, knot)` via Philox4x32-10: reproducible from
  the seed, independent of evaluation order and thread count.
* `#![forbid(unsafe_code)]`, no panics on invalid input (a typed `Error`), no required dependencies;
  optional `parallel` feature (rayon) for multi-threaded batches.
* The same core powers the Python package `factorized-noise` (`pip install factorized-noise`).

```toml
[dependencies]
factorized-noise = "0.1"
```

```rust
use factorized_noise::ScalarNoise;

fn main() -> Result<(), factorized_noise::Error> {
    let noise = ScalarNoise::new(42, 4)?;          // seed, rank
    let point = [0.137, 0.271, 0.419];

    let value = noise.sample(&point)?;
    let (_, gradient) = noise.value_gradient(&point)?;

    let mut cache = noise.create_cache(&point)?;
    cache.update(2, 1.419)?;                        // edit one coordinate

    let batch = noise.sample_batch(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], 3)?; // flat buffer, dimension 3
    println!("{value} {gradient:?} {} {batch:?}", cache.value());
    Ok(())
}
```

## Numerical contract (summary)

Seeds: any `u64`. Dimension and rank: `1..=65536` (octonion: rank one). Coordinates: finite `f64` in
`[-2^40, 2^40]`. The field is zero at integer lattice nodes and `C²` across cell boundaries. Results are
deterministic for a given build, platform and input; batch and parallel evaluation are bit-identical to
pointwise evaluation. Bit-for-bit equality across platforms is **not** claimed (the quaternion model uses the
platform's `sin`/`cos`). See the crate documentation for the full contract.

## Features

* `parallel` — `par_*` batch methods on the current rayon thread pool (requires Rust 1.80 or newer because of rayon).

Minimum supported Rust version: **1.74** for the library with default features (verified by building with
1.74.1; examples and tests need a current stable toolchain because of their dev-dependencies).

## License

MIT. The mathematics is described in *Factorized Gradient Noise: Algorithms, Applications and
Mathematical Foundations* by A. Meņšikovs.
