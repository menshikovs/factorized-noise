# Performance Guide

All numbers below were measured by the checked-in suites (`benchmarks/`) on **one** machine and are
reproduced in `benchmarks/results/`. They illustrate scaling behaviour; they are not guarantees, and they
are **not comparisons with other noise libraries**.

| | |
| --- | --- |
| Machine | Intel64 Family 6 Model 183 (20 logical CPUs, hybrid P/E cores), Windows 11 |
| Toolchain | rustc 1.99.0, Python 3.14.4, NumPy 2.5.5, release profile (`lto = "fat"`, `codegen-units = 1`) |
| Build | `maturin develop --release`; Rust bench via `cargo bench --features parallel` |

**Run-to-run variation is large on this machine.** Two runs of the same Python batch configuration
(scalar, 16-D, rank 4, 100 000 points, one thread) gave 3.1 µs and 1.7 µs per point, because hybrid-core
scheduling and power management change the effective clock. Treat differences below ~2× as noise and always
re-measure on your own hardware. The CSV files contain min/median/max where recorded.

## What costs what

* **Evaluation and gradient** are `Θ(rank · n)` for scalar and quaternion noise and `Θ(n)` for the octonion
  tree. Single-thread Rust, rank 4, scalar: ≈ 23 µs at `n = 128`, ≈ 248 µs at `n = 1024`
  (≈ 50 ns per axis per rank). Quaternion noise is roughly an order of magnitude more expensive per
  evaluation than scalar noise (it uses trigonometric functions and four-component products).
* **Cached coordinate edits** do not grow with the dimension for the scalar cache and only logarithmically for
  the trees. Rust, rank 4, one edit: scalar ≈ 0.9 µs at `n = 128` and at `n = 65 536` (a full re-evaluation
  takes ≈ 24 µs and ≈ 12.9 ms respectively); octonion ≈ 0.7 µs → 1.6 µs; quaternion ≈ 2.3 µs → 2.9 µs.
  Creating a cache costs about one full evaluation.
* **Memory of a cache** (`cache.nbytes`, bytes): scalar `n = 1024`, rank 4: ≈ 50 kB; quaternion ≈ 533 kB;
  octonion ≈ 270 kB. At `n = 65 536`: ≈ 3.1 MB, 34 MB, 17 MB.
* **Rank** multiplies the cost: see `rank_scaling` rows (these small-sample timings are noisy).

## Python

* **Call overhead.** A Python call into the native core costs ≈ 0.4–0.5 µs for a list or a `float64` array
  (a no-op Python call is ≈ 0.09 µs). For a 3-D scalar sample that is as large as the computation itself, so
  use `sample_batch` for many points.
* **Batches.** `sample_batch(points)` evaluates in native code without per-point Python work and releases the
  GIL. With `threads=None`, batches of at least 128 points use all cores; in the measured configuration the
  all-cores batch was ≈ 12× faster than one thread in Rust (20 logical CPUs) and ≈ 8× in Python. Pass
  `threads=1` for deterministic single-thread timing; results do not depend on `threads`.
* **Inputs are copied once** into a native buffer (no zero-copy). Pass `float64` C-contiguous arrays to avoid an
  extra conversion; other dtypes and layouts are converted correctly but cost a copy. NumPy array
  creation is **not** included in the native timings — it is reported separately
  (`numpy_input_creation`, ≈ 70–90 ns per 16-D point here).
* **Reference vs Rust-backed.** The pure-Python reference (used only for testing) takes ≈ 34 ms for one
  scalar `n = 128`, rank-4 sample versus ≈ 25 µs through the Rust-backed package on the same machine.
* **Incremental edits from Python** cost ≈ 1–3 µs per `update`, dominated by binding overhead; batch edits with
  `update_many` to amortize it.

## Procedural helpers

`heightmap`, `texture2d` and `volume3d` call `sample_batch` on bounded blocks (default 32 MiB of
coordinates). Their total time is native evaluation plus NumPy coordinate construction; the latter is a
non-trivial fraction for cheap low-dimensional samplers. Reduce cost by lowering `octaves` (each octave is one
full evaluation), choosing the scalar sampler at low rank, evaluating in `float32` (`dtype=`) when memory-bound,
and using all cores (`threads=None`). Example 03 prints the measured time of a 1024 × 1024, six-octave heightmap
on your machine.

## Reproducing the measurements

```bash
cargo bench -p factorized-noise --features parallel -- "$PWD/benchmarks/results/rust_bench.csv"
python benchmarks/bench_python.py --out benchmarks/results/python_bench.csv
```

Use an idle, plugged-in machine; see [benchmarks/README.md](../benchmarks/README.md).
