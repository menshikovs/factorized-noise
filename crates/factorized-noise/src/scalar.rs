//! Scalar FGN: complex unit-phase factors with a compensated incremental cache.

use std::ops::{Add, Mul, Sub};

use crate::batch::Kernel;
use crate::cell::{validate_coordinate, validate_point, Cell};
use crate::error::{Error, Result};
use crate::macros::impl_common_api;
use crate::philox::{sign, Stream};
use crate::MAX_RANK;

#[derive(Clone, Copy, Default)]
struct Complex(f64, f64);

impl Complex {
    const ONE: Self = Self(1., 0.);
    const ZERO: Self = Self(0., 0.);
    const PHASES: [Self; 4] = [Self(1., 0.), Self(0., 1.), Self(-1., 0.), Self(0., -1.)];

    #[inline]
    fn conjugate(self) -> Self {
        Self(self.0, -self.1)
    }

    #[inline]
    fn unit(self) -> Self {
        self * (1. / (self.0 * self.0 + self.1 * self.1).sqrt())
    }
}

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0, self.1 + rhs.1)
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0, self.1 - rhs.1)
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(
            self.0 * rhs.0 - self.1 * rhs.1,
            self.0 * rhs.1 + self.1 * rhs.0,
        )
    }
}

impl Mul<f64> for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self(self.0 * rhs, self.1 * rhs)
    }
}

/// The marked-phase and unmarked-sign streams of one rank component.
#[derive(Clone, Copy)]
struct RankStreams {
    mark: Stream,
    sign: Stream,
}

#[derive(Clone, Copy)]
struct Factors {
    a: Complex,
    b: Complex,
    da: Complex,
    db: Complex,
}

impl RankStreams {
    fn new(seed: u64, rank: usize) -> Self {
        Self {
            mark: Stream::new(seed, 1, rank),
            sign: Stream::new(seed, 2, rank),
        }
    }

    #[inline]
    fn endpoints(self, axis: usize, knot: i64) -> (Complex, Complex) {
        let a = self.mark.word(axis, knot);
        let b = sign(self.sign.word(axis, knot));
        (
            Complex::PHASES[(a & 3) as usize],
            Complex::PHASES[(knot & 3) as usize] * b,
        )
    }

    /// Normalized local factors at one coordinate; derivatives when `DERIV`.
    #[inline]
    fn factors<const DERIV: bool>(self, c: Cell, axis: usize) -> Factors {
        let (a0, b0) = self.endpoints(axis, c.k);
        let (a1, b1) = self.endpoints(axis, c.k + 1);
        let mut a = a0 * (c.low * c.t) - a1 * (c.high * c.u);
        let mut b = b0 * c.low + b1 * c.high;
        let mut da = Complex::ZERO;
        let mut db = Complex::ZERO;
        let dh = if DERIV { c.fade_derivative() } else { 0. };
        if DERIV {
            da = a0 * (c.low - dh * c.t) + a1 * (c.high - dh * c.u);
            db = (b1 - b0) * dh;
        }
        let norm2 = c.low * c.low + c.high * c.high;
        let inv = 1. / norm2.sqrt();
        a = a * inv;
        b = b * inv;
        if DERIV {
            let log_d = dh * (c.high - c.low) / norm2;
            da = da * inv - a * log_d;
            db = db * inv - b * log_d;
        }
        Factors { a, b, da, db }
    }
}

#[inline]
fn scale(dimension: usize, rank: usize) -> f64 {
    (2. / (dimension as f64 * rank as f64)).sqrt()
}

/// Reusable buffers for repeated evaluation.
#[derive(Default)]
pub(crate) struct Scratch {
    cells: Vec<Cell>,
    tape: Vec<(Complex, Complex, Factors)>,
}

/// Scalar Factorized Gradient Noise.
///
/// A lattice gradient noise on `Z^n` whose gradients are synthesized from
/// per-axis factors. At fixed [`rank`](Self::rank) one evaluation, one
/// analytical gradient and one coordinate update cost `O(n * rank)`
/// (amortized `O(rank)` for an update through a [`ScalarCache`]).
///
/// The field is zero at every lattice node. The dimension is the length of
/// the point passed to each call; it may differ between calls. Larger ranks
/// average more independent components, which reduces axis-aligned structure.
///
/// # Example
///
/// ```
/// use factorized_noise::ScalarNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = ScalarNoise::new(42, 4)?;
/// let point = [0.137, 0.271, 0.419];
///
/// let value = noise.sample(&point)?;
/// let (same_value, gradient) = noise.value_gradient(&point)?;
/// assert!((value - same_value).abs() < 1e-14);
/// assert_eq!(gradient.len(), 3);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarNoise {
    seed: u64,
    rank: usize,
}

impl ScalarNoise {
    /// Creates a sampler.
    ///
    /// `seed` may be any `u64`. `rank` must be in `1..=65536`.
    ///
    /// # Errors
    ///
    /// [`Error::ZeroRank`] or [`Error::RankTooLarge`].
    pub fn new(seed: u64, rank: usize) -> Result<Self> {
        validate_rank(rank)?;
        Ok(Self { seed, rank })
    }

    /// The seed this sampler was created with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// The number of independent rank components.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// A sampler with the same rank and a different seed.
    pub fn with_seed(&self, seed: u64) -> Self {
        Self { seed, ..*self }
    }

    /// Evaluates the noise at `point`.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] for an empty point, more than
    /// [`MAX_DIMENSION`](crate::MAX_DIMENSION) coordinates, or a coordinate that is not finite or
    /// lies outside `[-2^40, 2^40]`.
    pub fn sample(&self, point: &[f64]) -> Result<f64> {
        validate_point(point)?;
        Ok(self.value(point, &mut Scratch::default()))
    }

    /// Computes the value and writes the analytical gradient into `gradient`.
    ///
    /// # Errors
    ///
    /// As for [`sample`](Self::sample), plus
    /// [`Error::OutputLengthMismatch`] if `gradient.len() != point.len()`.
    pub fn value_gradient_into(&self, point: &[f64], gradient: &mut [f64]) -> Result<f64> {
        validate_point(point)?;
        if gradient.len() != point.len() {
            return Err(Error::OutputLengthMismatch {
                expected: point.len(),
                actual: gradient.len(),
            });
        }
        Ok(self.value_gradient_kernel(point, gradient, &mut Scratch::default()))
    }

    /// Builds an incremental cache holding `point`.
    ///
    /// # Errors
    ///
    /// As for [`sample`](Self::sample).
    pub fn create_cache(&self, point: &[f64]) -> Result<ScalarCache> {
        ScalarCache::new(*self, point)
    }

    fn value(&self, point: &[f64], scratch: &mut Scratch) -> f64 {
        scratch.cells.clear();
        scratch.cells.extend(point.iter().map(|&x| Cell::new(x)));
        let mut total = 0.;
        for r in 0..self.rank {
            let streams = RankStreams::new(self.seed, r);
            let (mut p, mut s) = (Complex::ONE, Complex::ZERO);
            for (axis, &c) in scratch.cells.iter().enumerate() {
                let f = streams.factors::<false>(c, axis);
                s = s * f.b + p * f.a;
                p = p * f.b;
            }
            total += s.0;
        }
        total * scale(point.len(), self.rank)
    }

    /// Reverse differentiation of the division-free recurrence.
    fn value_gradient_kernel(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        scratch: &mut Scratch,
    ) -> f64 {
        scratch.cells.clear();
        scratch.cells.extend(point.iter().map(|&x| Cell::new(x)));
        gradient.fill(0.);
        let mut total = 0.;
        for r in 0..self.rank {
            scratch.tape.clear();
            let streams = RankStreams::new(self.seed, r);
            let (mut p, mut s) = (Complex::ONE, Complex::ZERO);
            for (axis, &c) in scratch.cells.iter().enumerate() {
                let f = streams.factors::<true>(c, axis);
                scratch.tape.push((p, s, f));
                s = s * f.b + p * f.a;
                p = p * f.b;
            }
            total += s.0;
            let (mut ds, mut dp) = (Complex::ONE, Complex::ZERO);
            for ((p, s, f), out) in scratch.tape.iter().zip(gradient.iter_mut()).rev() {
                *out += (ds * (*s * f.db + *p * f.da) + dp * *p * f.db).0;
                dp = ds * f.a + dp * f.b;
                ds = ds * f.b;
            }
        }
        let factor = scale(point.len(), self.rank);
        gradient.iter_mut().for_each(|g| *g *= factor);
        factor * total
    }
}

fn validate_rank(rank: usize) -> Result<()> {
    if rank == 0 {
        return Err(Error::ZeroRank);
    }
    if rank > MAX_RANK {
        return Err(Error::RankTooLarge { rank });
    }
    Ok(())
}

impl Kernel for ScalarNoise {
    type Scratch = Scratch;

    fn value(&self, point: &[f64], scratch: &mut Scratch) -> f64 {
        ScalarNoise::value(self, point, scratch)
    }

    fn value_gradient(&self, point: &[f64], gradient: &mut [f64], scratch: &mut Scratch) -> f64 {
        self.value_gradient_kernel(point, gradient, scratch)
    }
}

impl_common_api!(ScalarNoise);

#[derive(Clone)]
struct RankState {
    streams: RankStreams,
    p: Complex,
    t: Complex,
    compensation: Complex,
}

/// Incremental evaluation state for [`ScalarNoise`].
///
/// Holds one point. [`update`](Self::update) replaces one coordinate and
/// refreshes [`value`](Self::value) in amortized `O(rank)` time, independent
/// of the dimension. The unit-modulus product is renormalized after each
/// edit, the running sum is Kahan-compensated, and the whole state is rebuilt
/// from the stored coordinates after every `n` edits that actually change a
/// coordinate (`n` is the dimension), which bounds drift. Setting a
/// coordinate to its current value is a no-op and does not count as an edit.
///
/// A failed update (invalid axis or coordinate) leaves the cache unchanged.
///
/// ```
/// use factorized_noise::ScalarNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = ScalarNoise::new(42, 4)?;
/// let point = [0.137, 0.271, 0.419];
/// let mut cache = noise.create_cache(&point)?;
/// cache.update(2, 1.419)?;
/// let fresh = noise.sample(&[0.137, 0.271, 1.419])?;
/// assert!((cache.value() - fresh).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ScalarCache {
    noise: ScalarNoise,
    coordinates: Vec<f64>,
    cells: Vec<Cell>,
    states: Vec<RankState>,
    cached: f64,
    edits_since_rebase: usize,
}

impl ScalarCache {
    fn new(noise: ScalarNoise, point: &[f64]) -> Result<Self> {
        validate_point(point)?;
        let mut cache = Self {
            noise,
            coordinates: point.to_vec(),
            cells: point.iter().map(|&x| Cell::new(x)).collect(),
            states: (0..noise.rank)
                .map(|r| RankState {
                    streams: RankStreams::new(noise.seed, r),
                    p: Complex::ONE,
                    t: Complex::ZERO,
                    compensation: Complex::ZERO,
                })
                .collect(),
            cached: 0.,
            edits_since_rebase: 0,
        };
        cache.rebuild();
        Ok(cache)
    }

    /// The current value of the field at the stored point.
    #[inline]
    pub fn value(&self) -> f64 {
        self.cached
    }

    /// The dimension of the stored point.
    pub fn dimension(&self) -> usize {
        self.cells.len()
    }

    /// The stored point.
    pub fn point(&self) -> &[f64] {
        &self.coordinates
    }

    /// The sampler this cache was created from.
    pub fn noise(&self) -> &ScalarNoise {
        &self.noise
    }

    /// Approximate heap and inline bytes retained by the cache.
    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.coordinates.capacity() * std::mem::size_of::<f64>()
            + self.cells.capacity() * std::mem::size_of::<Cell>()
            + self.states.capacity() * std::mem::size_of::<RankState>()
    }

    fn refresh(&mut self) {
        self.cached = self.states.iter().map(|s| (s.p * s.t).0).sum::<f64>()
            * scale(self.cells.len(), self.states.len());
    }

    /// Recomputes the whole state from the stored coordinates, discarding
    /// accumulated rounding drift.
    pub fn rebuild(&mut self) {
        self.edits_since_rebase = 0;
        for state in &mut self.states {
            state.p = Complex::ONE;
            state.t = Complex::ZERO;
            state.compensation = Complex::ZERO;
            for (axis, &cell) in self.cells.iter().enumerate() {
                let f = state.streams.factors::<false>(cell, axis);
                state.p = state.p * f.b;
                state.t = state.t + f.a * f.b.conjugate();
            }
            state.p = state.p.unit();
        }
        self.refresh();
    }

    /// Replaces the stored point by `point` of the same dimension and
    /// rebuilds. On error the cache is unchanged.
    ///
    /// # Errors
    ///
    /// [`Error::DimensionMismatch`] or any point validation error.
    pub fn reset(&mut self, point: &[f64]) -> Result<()> {
        validate_point(point)?;
        if point.len() != self.cells.len() {
            return Err(Error::DimensionMismatch {
                expected: self.cells.len(),
                actual: point.len(),
            });
        }
        self.coordinates.copy_from_slice(point);
        self.cells.clear();
        self.cells.extend(point.iter().map(|&x| Cell::new(x)));
        self.rebuild();
        Ok(())
    }

    fn apply(&mut self, axis: usize, value: f64) {
        let old = self.cells[axis];
        let new = Cell::new(value);
        if (old.k, old.t, old.u) == (new.k, new.t, new.u) {
            return;
        }
        for state in &mut self.states {
            let a = state.streams.factors::<false>(old, axis);
            let b = state.streams.factors::<false>(new, axis);
            state.p = (state.p * a.b.conjugate() * b.b).unit();
            for delta in [Complex::ZERO - a.a * a.b.conjugate(), b.a * b.b.conjugate()] {
                let y = delta - state.compensation;
                let next = state.t + y;
                state.compensation = (next - state.t) - y;
                state.t = next;
            }
        }
        self.cells[axis] = new;
        self.coordinates[axis] = value;
        self.edits_since_rebase += 1;
        if self.edits_since_rebase == self.cells.len() {
            self.rebuild();
        }
    }

    fn check_edit(&self, axis: usize, value: f64) -> Result<()> {
        if axis >= self.cells.len() {
            return Err(Error::AxisOutOfBounds {
                axis,
                dimension: self.cells.len(),
            });
        }
        validate_coordinate(axis, value)
    }

    /// Sets coordinate `axis` to `value`.
    ///
    /// # Errors
    ///
    /// [`Error::AxisOutOfBounds`] or a coordinate error; the cache is
    /// unchanged on error.
    pub fn update(&mut self, axis: usize, value: f64) -> Result<()> {
        self.check_edit(axis, value)?;
        self.apply(axis, value);
        self.refresh();
        Ok(())
    }

    /// Applies several `(axis, value)` edits in order.
    ///
    /// The whole batch is validated first; if any edit is invalid nothing is
    /// applied. Repeated axes are applied in input order.
    ///
    /// # Errors
    ///
    /// As for [`update`](Self::update).
    pub fn update_many(&mut self, updates: &[(usize, f64)]) -> Result<()> {
        for &(axis, value) in updates {
            self.check_edit(axis, value)?;
        }
        if updates.is_empty() {
            return Ok(());
        }
        for &(axis, value) in updates {
            self.apply(axis, value);
        }
        self.refresh();
        Ok(())
    }
}

impl std::fmt::Debug for ScalarCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScalarCache")
            .field("seed", &self.noise.seed)
            .field("rank", &self.noise.rank)
            .field("dimension", &self.cells.len())
            .field("value", &self.cached)
            .finish()
    }
}
