//! # Factorized Gradient Noise
//!
//! Lattice gradient noise in **any dimension** whose lattice gradients are
//! synthesized from per-axis factors. For a fixed rank, one evaluation and the
//! exact analytical gradient cost time linear in the dimension, and one
//! coordinate edit of a cache costs amortized `O(rank)` (scalar) or time
//! logarithmic in the dimension (quaternion and octonion trees) — instead of
//! the `2^n` corner contractions of classical Perlin noise.
//!
//! Three architectures share one numerical contract:
//!
//! | Type | Factors | Rank | Cache update |
//! | --- | --- | --- | --- |
//! | [`ScalarNoise`] | unit complex phases | `1..=65536` | amortized `O(rank)` |
//! | [`QuaternionNoise`] | unit quaternions | `1..=65536` | `O(rank log n)` |
//! | [`OctonionNoise`] | octonion tree | 1 (rank-one) | `O(log n)` |
//!
//! ```
//! use factorized_noise::ScalarNoise;
//!
//! # fn main() -> Result<(), factorized_noise::Error> {
//! let noise = ScalarNoise::new(42, 4)?;
//! let point = [0.137, 0.271, 0.419];
//!
//! let value = noise.sample(&point)?;
//! let (value2, gradient) = noise.value_gradient(&point)?;
//! assert!((value - value2).abs() < 1e-14);
//!
//! let mut cache = noise.create_cache(&point)?;
//! cache.update(2, 1.419)?;
//! assert!((cache.value() - noise.sample(&[0.137, 0.271, 1.419])?).abs() < 1e-12);
//! # let _ = gradient;
//! # Ok(())
//! # }
//! ```
//!
//! ## Numerical contract
//!
//! * Seeds: any `u64`.
//! * Dimension: `1..=`[`MAX_DIMENSION`] (65 536); the dimension of a call is
//!   the length of its point.
//! * Rank: `1..=`[`MAX_RANK`] (65 536) for scalar and quaternion noise.
//! * Coordinates: finite `f64` in the closed interval
//!   `[-`[`COORDINATE_LIMIT`]`, `[`COORDINATE_LIMIT`]`]` (±2^40). Near 2^40
//!   adjacent `f64` values are 2^-12 apart, so smaller edits can round away.
//! * The field is exactly zero at every lattice node (integer point) and is
//!   `C^2` across cell boundaries (quintic fade). Cell location uses
//!   `floor`; a coordinate exactly on an integer belongs to the cell above.
//! * Randomness is addressed with Philox4x32-10 by
//!   `(seed, domain, rank, axis, knot)`, so every lattice draw is a pure
//!   function of its address (see [`philox`]).
//! * Results are `f64`. For a fixed build, platform and input they are
//!   deterministic, and batch/parallel evaluation is bit-identical to
//!   pointwise evaluation. Bit-for-bit equality across operating systems or
//!   CPU architectures is **not** claimed: the quaternion model uses the
//!   platform's `sin`/`cos`, and compilers may contract arithmetic. The
//!   cross-language check of the reference tests observed a maximum absolute
//!   difference of about `4e-16` on its fixtures; this is a measurement, not
//!   a bound.
//! * Invalid input returns an [`Error`]; no public function panics on
//!   invalid user input, and a failed cache update leaves the cache
//!   unchanged.
//!
//! ## Caches
//!
//! The scalar cache keeps a unit product and a Kahan-compensated sum per rank
//! and rebuilds itself from the stored coordinates after every `n` edits that
//! change a coordinate, bounding drift. The quaternion and octonion caches
//! are segment trees that recompute the edited leaf-to-root path in the same
//! order and bracketing as a full evaluation.
//!
//! ## Features
//!
//! * `parallel` — adds `par_*` batch methods that use the current rayon pool.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

mod batch;
mod cell;
mod error;
mod macros;
pub mod octonion;
pub mod philox;
pub mod quaternion;
pub mod scalar;

pub use error::{Error, Result};
pub use octonion::{OctonionCache, OctonionNoise};
pub use quaternion::{QuaternionCache, QuaternionNoise};
pub use scalar::{ScalarCache, ScalarNoise};

/// Largest admitted absolute coordinate value, `2^40`.
pub const COORDINATE_LIMIT: f64 = (1u64 << 40) as f64;

/// Largest admitted dimension.
pub const MAX_DIMENSION: usize = 65_536;

/// Largest admitted rank.
pub const MAX_RANK: usize = 65_536;

// Compile (and run) the Rust examples of the crate README as doctests, so they cannot rot.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
