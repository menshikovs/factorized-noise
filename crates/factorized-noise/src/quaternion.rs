//! Quaternion FGN: non-commutative `S^3` factors with a segment-tree cache.

use std::f64::consts::TAU;

use crate::batch::Kernel;
use crate::cell::{validate_coordinate, validate_point, Cell};
use crate::error::{Error, Result};
use crate::macros::impl_common_api;
use crate::philox::{unit, Stream};
use crate::MAX_RANK;

#[derive(Clone, Copy, Default)]
struct Quat([f64; 4]);

impl Quat {
    const ONE: Self = Self([1.0, 0.0, 0.0, 0.0]);
    const ZERO: Self = Self([0.0, 0.0, 0.0, 0.0]);

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let [a0, a1, a2, a3] = self.0;
        let [b0, b1, b2, b3] = rhs.0;
        Self([
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ])
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }

    #[inline]
    fn conj(self) -> Self {
        Self([self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    #[inline]
    fn dot(self, rhs: Self) -> f64 {
        self.0[0] * rhs.0[0] + self.0[1] * rhs.0[1] + self.0[2] * rhs.0[2] + self.0[3] * rhs.0[3]
    }
}

/// Maps three 64-bit words to a unit vector of `S^3` in Hopf coordinates.
#[inline]
fn hopf_s3(w0: u64, w1: u64, w2: u64) -> [f64; 4] {
    let u0 = unit(w0);
    let r1 = u0.sqrt();
    let r2 = (1.0 - u0).sqrt();
    let (s1, c1) = (TAU * unit(w1)).sin_cos();
    let (s2, c2) = (TAU * unit(w2)).sin_cos();
    [r1 * c1, r1 * s1, r2 * c2, r2 * s2]
}

/// Fade weights shared by the quaternion factors at one coordinate.
struct NormCell {
    k: i64,
    t: f64,
    u: f64,
    lo: f64,
    hi: f64,
    dh: f64,
    norm2: f64,
    inv_d: f64,
}

#[inline]
fn norm_cell(x: f64) -> NormCell {
    let c = Cell::new(x);
    let dh = c.fade_derivative();
    let norm2 = c.low * c.low + c.high * c.high;
    let inv_d = 1.0 / norm2.sqrt();
    NormCell {
        k: c.k,
        t: c.t,
        u: c.u,
        lo: c.low,
        hi: c.high,
        dh,
        norm2,
        inv_d,
    }
}

#[derive(Clone, Copy)]
struct Factors {
    a: Quat,
    b: Quat,
    da: Quat,
    db: Quat,
}

#[derive(Clone, Copy)]
struct Streams {
    mark: Stream,
    phase: Stream,
    mixer: Stream,
}

impl Streams {
    fn new(seed: u64, rank: usize) -> Self {
        Self {
            mark: Stream::new(seed, 21, rank),
            phase: Stream::new(seed, 22, rank),
            mixer: Stream::new(seed, 23, rank),
        }
    }
}

#[inline]
fn local_factors<const DERIV: bool>(xi: f64, axis: usize, streams: Streams) -> Factors {
    let nc = norm_cell(xi);
    let a_end = |knot: i64| {
        let [a, b, c] = streams.mark.hopf_words(axis, knot);
        hopf_s3(a, b, c)
    };
    let b_end = |knot: i64| {
        let (s, c) = (TAU * unit(streams.phase.word(axis, knot))).sin_cos();
        if (knot & 1) == 0 {
            [c, s, 0.0, 0.0]
        } else {
            [0.0, 0.0, c, s]
        }
    };
    let a0 = a_end(nc.k);
    let a1 = a_end(nc.k + 1);
    let b0 = b_end(nc.k);
    let b1 = b_end(nc.k + 1);
    let [a, b, c] = streams.mixer.hopf_words(axis, 0);
    let mixer = Quat(hopf_s3(a, b, c));

    let wt0 = nc.lo * nc.t * nc.inv_d;
    let wt1 = -nc.hi * nc.u * nc.inv_d;
    let wb0 = nc.lo * nc.inv_d;
    let wb1 = nc.hi * nc.inv_d;

    let aq = Quat([
        wt0 * a0[0] + wt1 * a1[0],
        wt0 * a0[1] + wt1 * a1[1],
        wt0 * a0[2] + wt1 * a1[2],
        wt0 * a0[3] + wt1 * a1[3],
    ]);
    let bq = Quat([
        wb0 * b0[0] + wb1 * b1[0],
        wb0 * b0[1] + wb1 * b1[1],
        wb0 * b0[2] + wb1 * b1[2],
        wb0 * b0[3] + wb1 * b1[3],
    ]);
    let a_out = aq.mul(mixer);
    let b_out = bq.mul(mixer);
    if !DERIV {
        return Factors {
            a: a_out,
            b: b_out,
            da: Quat::ZERO,
            db: Quat::ZERO,
        };
    }
    let log_d = nc.dh * (nc.hi - nc.lo) / nc.norm2;
    let mut da_raw = [0.0; 4];
    let mut db_raw = [0.0; 4];
    for c in 0..4 {
        da_raw[c] = ((nc.lo - nc.dh * nc.t) * a0[c] + (nc.hi - nc.dh * nc.u) * a1[c]) * nc.inv_d
            - aq.0[c] * log_d;
        db_raw[c] = nc.dh * (b1[c] - b0[c]) * nc.inv_d - bq.0[c] * log_d;
    }
    Factors {
        a: a_out,
        b: b_out,
        da: Quat(da_raw).mul(mixer),
        db: Quat(db_raw).mul(mixer),
    }
}

/// Associative, non-commutative pair composition
/// `(P1, S1) * (P2, S2) = (P1 P2, S1 P2 + P1 S2)`.
#[inline]
fn combine(left: (Quat, Quat), right: (Quat, Quat)) -> (Quat, Quat) {
    (
        left.0.mul(right.0),
        left.1.mul(right.0).add(left.0.mul(right.1)),
    )
}

#[inline]
fn scale(dimension: usize, rank: usize) -> f64 {
    2.0 / (dimension as f64 * rank as f64).sqrt()
}

#[derive(Default)]
pub(crate) struct Scratch {
    tape: Vec<(Quat, Quat, Factors)>,
}

/// Quaternion Factorized Gradient Noise (QFGN).
///
/// Replaces the scalar phases of [`ScalarNoise`](crate::ScalarNoise) by unit
/// quaternions. Cost per evaluation, gradient and tree update is the same
/// order as the scalar model (`O(n * rank)` for evaluation, `O(rank * log n)`
/// for an incremental update).
///
/// # Example
///
/// ```
/// use factorized_noise::QuaternionNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = QuaternionNoise::new(42, 2)?;
/// let (value, gradient) = noise.value_gradient(&[0.137, 0.271, 0.419])?;
/// assert!((value - noise.sample(&[0.137, 0.271, 0.419])?).abs() < 1e-14);
/// assert_eq!(gradient.len(), 3);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuaternionNoise {
    seed: u64,
    rank: usize,
}

impl QuaternionNoise {
    /// Creates a sampler. `rank` must be in `1..=65536`.
    ///
    /// # Errors
    ///
    /// [`Error::ZeroRank`] or [`Error::RankTooLarge`].
    pub fn new(seed: u64, rank: usize) -> Result<Self> {
        if rank == 0 {
            return Err(Error::ZeroRank);
        }
        if rank > MAX_RANK {
            return Err(Error::RankTooLarge { rank });
        }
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
    /// Returns an [`Error`] if the point violates the numerical contract.
    pub fn sample(&self, point: &[f64]) -> Result<f64> {
        validate_point(point)?;
        Ok(self.value(point))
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

    /// Builds an incremental segment-tree cache holding `point`.
    ///
    /// # Errors
    ///
    /// As for [`sample`](Self::sample).
    pub fn create_cache(&self, point: &[f64]) -> Result<QuaternionCache> {
        QuaternionCache::new(*self, point)
    }

    fn value(&self, point: &[f64]) -> f64 {
        let mut total = 0.0;
        for r in 0..self.rank {
            let streams = Streams::new(self.seed, r);
            let mut state = (Quat::ONE, Quat::ZERO);
            for (axis, &xi) in point.iter().enumerate() {
                let f = local_factors::<false>(xi, axis, streams);
                state = combine(state, (f.b, f.a));
            }
            total += state.1 .0[0];
        }
        total * scale(point.len(), self.rank)
    }

    fn value_gradient_kernel(&self, point: &[f64], grad: &mut [f64], scratch: &mut Scratch) -> f64 {
        grad.fill(0.0);
        let mut total = 0.0;
        for r in 0..self.rank {
            scratch.tape.clear();
            let streams = Streams::new(self.seed, r);
            let (mut p, mut s) = (Quat::ONE, Quat::ZERO);
            for (axis, &xi) in point.iter().enumerate() {
                let f = local_factors::<true>(xi, axis, streams);
                scratch.tape.push((p, s, f));
                s = s.mul(f.b).add(p.mul(f.a));
                p = p.mul(f.b);
            }
            total += s.0[0];
            let (mut adj_s, mut adj_p) = (Quat::ONE, Quat::ZERO);
            for ((p_i, s_i, f), out) in scratch.tape.iter().zip(grad.iter_mut()).rev() {
                let ds_loc = s_i.mul(f.db).add(p_i.mul(f.da));
                let dp_loc = p_i.mul(f.db);
                *out += adj_s.dot(ds_loc) + adj_p.dot(dp_loc);
                let cb = f.b.conj();
                let ca = f.a.conj();
                let next_s = adj_s.mul(cb);
                let next_p = adj_s.mul(ca).add(adj_p.mul(cb));
                adj_s = next_s;
                adj_p = next_p;
            }
        }
        let factor = scale(point.len(), self.rank);
        for g in grad.iter_mut() {
            *g *= factor;
        }
        total * factor
    }
}

impl Kernel for QuaternionNoise {
    type Scratch = Scratch;

    fn value(&self, point: &[f64], _scratch: &mut Scratch) -> f64 {
        QuaternionNoise::value(self, point)
    }

    fn value_gradient(&self, point: &[f64], gradient: &mut [f64], scratch: &mut Scratch) -> f64 {
        self.value_gradient_kernel(point, gradient, scratch)
    }
}

impl_common_api!(QuaternionNoise);

/// Incremental evaluation state for [`QuaternionNoise`].
///
/// One segment tree per rank component stores the composed
/// `(product, marked-sum)` pair of every node. [`update`](Self::update)
/// recomputes only the path from the changed leaf to the root, in stored
/// order and bracketing, so the result after any edit sequence is
/// bit-identical to a cache built from scratch at the same point. A failed
/// update leaves the cache unchanged.
///
/// ```
/// use factorized_noise::QuaternionNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = QuaternionNoise::new(7, 1)?;
/// let mut cache = noise.create_cache(&[0.137, 0.271, 0.419])?;
/// cache.update(2, 1.419)?;
/// assert_eq!(cache.value(), noise.create_cache(&[0.137, 0.271, 1.419])?.value());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct QuaternionCache {
    noise: QuaternionNoise,
    x: Vec<f64>,
    size: usize,
    streams: Vec<Streams>,
    trees: Vec<Vec<(Quat, Quat)>>,
    cached: f64,
}

impl QuaternionCache {
    fn new(noise: QuaternionNoise, point: &[f64]) -> Result<Self> {
        validate_point(point)?;
        let size = point.len().next_power_of_two();
        let mut cache = Self {
            noise,
            x: point.to_vec(),
            size,
            streams: (0..noise.rank)
                .map(|r| Streams::new(noise.seed, r))
                .collect(),
            trees: Vec::new(),
            cached: 0.0,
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
        self.x.len()
    }

    /// The stored point.
    pub fn point(&self) -> &[f64] {
        &self.x
    }

    /// The sampler this cache was created from.
    pub fn noise(&self) -> &QuaternionNoise {
        &self.noise
    }

    /// Approximate heap and inline bytes retained by the cache.
    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.x.capacity() * std::mem::size_of::<f64>()
            + self.streams.capacity() * std::mem::size_of::<Streams>()
            + self.trees.capacity() * std::mem::size_of::<Vec<(Quat, Quat)>>()
            + self
                .trees
                .iter()
                .map(|t| t.capacity() * std::mem::size_of::<(Quat, Quat)>())
                .sum::<usize>()
    }

    fn refresh(&mut self) {
        let sum: f64 = self.trees.iter().map(|tr| tr[1].1 .0[0]).sum();
        self.cached = sum * scale(self.x.len(), self.trees.len());
    }

    /// Recomputes every tree node from the stored coordinates.
    pub fn rebuild(&mut self) {
        let size = self.size;
        let mut trees = vec![vec![(Quat::ONE, Quat::ZERO); 2 * size]; self.streams.len()];
        for (tr, &streams) in trees.iter_mut().zip(&self.streams) {
            for (axis, &xi) in self.x.iter().enumerate() {
                let f = local_factors::<false>(xi, axis, streams);
                tr[size + axis] = (f.b, f.a);
            }
            for node in (1..size).rev() {
                tr[node] = combine(tr[2 * node], tr[2 * node + 1]);
            }
        }
        self.trees = trees;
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
        if point.len() != self.x.len() {
            return Err(Error::DimensionMismatch {
                expected: self.x.len(),
                actual: point.len(),
            });
        }
        self.x.copy_from_slice(point);
        self.rebuild();
        Ok(())
    }

    fn check_edit(&self, axis: usize, value: f64) -> Result<()> {
        if axis >= self.x.len() {
            return Err(Error::AxisOutOfBounds {
                axis,
                dimension: self.x.len(),
            });
        }
        validate_coordinate(axis, value)
    }

    fn apply(&mut self, axis: usize, value: f64) {
        if self.x[axis] == value {
            return;
        }
        self.x[axis] = value;
        for (tr, &streams) in self.trees.iter_mut().zip(&self.streams) {
            let f = local_factors::<false>(value, axis, streams);
            let mut node = self.size + axis;
            tr[node] = (f.b, f.a);
            node >>= 1;
            while node > 0 {
                tr[node] = combine(tr[2 * node], tr[2 * node + 1]);
                node >>= 1;
            }
        }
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

    /// Applies several `(axis, value)` edits in order, after validating all.
    ///
    /// # Errors
    ///
    /// As for [`update`](Self::update); nothing is applied on error.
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

impl std::fmt::Debug for QuaternionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QuaternionCache")
            .field("seed", &self.noise.seed)
            .field("rank", &self.noise.rank)
            .field("dimension", &self.x.len())
            .field("value", &self.cached)
            .finish()
    }
}
