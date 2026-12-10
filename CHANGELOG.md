# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/). The Rust crate and the Python package share one
version number.

## [Unreleased]

## [0.1.0] - unreleased

First packaged release of the verified Factorized Gradient Noise (FGN) v2 implementation.

### Added

- Rust crate `factorized-noise`: `ScalarNoise`, `QuaternionNoise`, `OctonionNoise` (rank-one)
  with sampling, analytical gradients, batches (optional `parallel` feature), incremental
  caches (single and multiple updates, reset, rebuild) and typed errors.
- Python package `factorized-noise` (import `factorized_noise`): the same classes backed by the
  same Rust core through PyO3 (abi3, Python 3.10+), NumPy batches, type stubs, `py.typed`.
- `factorized_noise.procedural`: `fbm`, `ridged`, `turbulence`, `heightmap`, `texture2d`,
  `volume3d`, `sample_slice`, `frames`, `loop_animation`.
- Pure-Python reference implementation (`reference/`, not installed) used as a test oracle.
- Golden vectors generated from the historical verified v2 implementation.
- Rust and Python benchmark suites, documentation, examples and CI/release workflows.

### Not included (by design)

- v1/legacy hash conventions, Real/Complex modes of the research code and any research
  experiment drivers.
