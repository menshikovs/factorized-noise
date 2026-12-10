//! Octonion Tree FGN: rank-one field with a fixed midpoint-split tree and
//! eight-real node states.

use crate::batch::Kernel;
use crate::cell::{validate_coordinate, validate_point, Cell};
use crate::error::{Error, Result};
use crate::macros::impl_common_api;
use crate::philox::Stream;

type Octonion = [f64; 8];
type Pair = (Octonion, Octonion);
const ZERO: Octonion = [0.0; 8];
const REAL: Octonion = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const EMPTY: Pair = (ZERO, ZERO);

/// Oriented basis triples of the octonion multiplication table.
const TRIPLES: [(usize, usize, usize); 7] = [
    (1, 2, 3),
    (1, 4, 5),
    (2, 4, 6),
    (3, 4, 7),
    (1, 7, 6),
    (2, 5, 7),
    (3, 6, 5),
];

/// Octonion product in the basis `(1, i, j, k, l, il, jl, kl)`.
#[inline]
fn combine(x: Octonion, y: Octonion) -> Octonion {
    let mut out = [0.0; 8];
    out[0] = x[0] * y[0];
    for a in 1..8 {
        out[0] -= x[a] * y[a];
        out[a] = x[0] * y[a] + x[a] * y[0];
    }
    for (a, b, c) in TRIPLES {
        for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
            out[k] += x[i] * y[j] - x[j] * y[i];
        }
    }
    out
}

fn linear(a: f64, x: Octonion, b: f64, y: Octonion) -> Octonion {
    std::array::from_fn(|i| a * x[i] + b * y[i])
}

fn add(x: Octonion, y: Octonion) -> Octonion {
    std::array::from_fn(|i| x[i] + y[i])
}

fn conjugate(mut x: Octonion) -> Octonion {
    for a in &mut x[1..] {
        *a = -*a;
    }
    x
}

fn join((p, s): Pair, (q, t): Pair) -> Pair {
    (combine(p, q), add(combine(s, q), combine(p, t)))
}

fn pullback((p, s): Pair, (q, t): Pair, (u, v): Pair) -> (Pair, Pair) {
    let (p, s, q, t) = (conjugate(p), conjugate(s), conjugate(q), conjugate(t));
    (
        (add(combine(u, q), combine(v, t)), combine(v, q)),
        (add(combine(p, u), combine(s, v)), combine(p, v)),
    )
}

/// The fixed tree topology and streams for one `(seed, dimension)`.
#[derive(Clone, Copy)]
struct Tree {
    n: usize,
    signs_key: Stream,
    mark_key: Stream,
    scale: f64,
}

impl Tree {
    fn new(seed: u64, n: usize) -> Self {
        Self {
            n,
            signs_key: Stream::new(seed, 40, 0),
            mark_key: Stream::new(seed, 41, 0),
            scale: (8.0 / n as f64).sqrt(),
        }
    }

    fn node(self, axis: usize, k: i64) -> Pair {
        let signs = self.signs_key.word(axis, k);
        let mark = self.mark_key.word(axis, k);
        let mut p = ZERO;
        let mut s = ZERO;
        let off = 4 * (k & 1) as usize;
        for a in 0..4 {
            p[off + a] = if signs & (1 << a) == 0 { -0.5 } else { 0.5 };
        }
        s[(mark & 7) as usize] = if mark & 8 == 0 { -1.0 } else { 1.0 };
        (p, s)
    }

    fn leaf(self, axis: usize, x: f64) -> (Pair, Pair) {
        let Cell {
            k,
            t,
            u,
            low: l,
            high: h,
        } = Cell::new(x);
        let dh = 30.0 * t * t * u * u;
        let (b0, a0) = self.node(axis, k);
        let (b1, a1) = self.node(axis, k + 1);
        let norm_sq = l * l + h * h;
        let inv = 1.0 / norm_sq.sqrt();
        let log_derivative = dh * (h - l) / norm_sq;
        let p = linear(l * inv, b0, h * inv, b1);
        let s = linear(l * t * inv, a0, -h * u * inv, a1);
        let dp = linear(1.0, linear(-dh * inv, b0, dh * inv, b1), -log_derivative, p);
        let ds = linear(
            1.0,
            linear((l - dh * t) * inv, a0, (h - dh * u) * inv, a1),
            -log_derivative,
            s,
        );
        ((p, s), (dp, ds))
    }

    fn build(
        self,
        x: &[f64],
        lo: usize,
        hi: usize,
        slot: usize,
        states: &mut [Pair],
        derivatives: &mut [Pair],
    ) -> Pair {
        let state = if hi - lo == 1 {
            let (state, derivative) = self.leaf(lo, x[lo]);
            if !derivatives.is_empty() {
                derivatives[lo] = derivative;
            }
            state
        } else {
            let mid = lo + (hi - lo) / 2;
            let left = self.build(x, lo, mid, 2 * slot, states, derivatives);
            let right = self.build(x, mid, hi, 2 * slot + 1, states, derivatives);
            join(left, right)
        };
        if !states.is_empty() {
            states[slot] = state;
        }
        state
    }

    #[inline]
    fn read(self, state: Pair) -> f64 {
        self.scale * state.1[0]
    }

    fn value(self, x: &[f64]) -> f64 {
        self.read(self.build(x, 0, self.n, 1, &mut [], &mut []))
    }

    fn value_gradient(self, x: &[f64], gradient: &mut [f64], scratch: &mut Scratch) -> f64 {
        let slots = 2 * self.n.next_power_of_two();
        scratch.states.clear();
        scratch.states.resize(slots, EMPTY);
        scratch.derivatives.clear();
        scratch.derivatives.resize(self.n, EMPTY);
        let root = self.build(
            x,
            0,
            self.n,
            1,
            &mut scratch.states,
            &mut scratch.derivatives,
        );
        reverse(
            &scratch.states,
            &scratch.derivatives,
            gradient,
            0,
            self.n,
            1,
            (ZERO, REAL),
        );
        for g in gradient.iter_mut() {
            *g *= self.scale;
        }
        self.read(root)
    }
}

fn reverse(
    states: &[Pair],
    derivatives: &[Pair],
    gradient: &mut [f64],
    lo: usize,
    hi: usize,
    slot: usize,
    upstream: Pair,
) {
    if hi - lo == 1 {
        let (dp, ds) = derivatives[lo];
        let (u, v) = upstream;
        gradient[lo] = dp
            .into_iter()
            .zip(u)
            .chain(ds.into_iter().zip(v))
            .map(|(a, b)| a * b)
            .sum();
        return;
    }
    let mid = lo + (hi - lo) / 2;
    let (left, right) = pullback(states[2 * slot], states[2 * slot + 1], upstream);
    reverse(states, derivatives, gradient, lo, mid, 2 * slot, left);
    reverse(states, derivatives, gradient, mid, hi, 2 * slot + 1, right);
}

#[derive(Default)]
pub(crate) struct Scratch {
    states: Vec<Pair>,
    derivatives: Vec<Pair>,
}

/// Octonion Tree Factorized Gradient Noise.
///
/// A **rank-one** field: eight-real states are multiplied in the fixed
/// midpoint-split binary tree over the axes, which uses the non-associative
/// octonion product. There is no rank parameter; the multi-rank extension is
/// not part of this release. The dimension is the length of the point passed
/// to each call (the tree shape and the output scale `sqrt(8/n)` depend on it).
///
/// Evaluation and the analytical gradient cost `O(n)`; an incremental update
/// costs `O(log n)`.
///
/// # Example
///
/// ```
/// use factorized_noise::OctonionNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = OctonionNoise::new(42);
/// let point = [0.137, 0.271, 0.419, 0.523];
/// let (value, gradient) = noise.value_gradient(&point)?;
/// assert_eq!(value, noise.sample(&point)?);
/// assert_eq!(gradient.len(), 4);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OctonionNoise {
    seed: u64,
}

impl OctonionNoise {
    /// Creates a sampler. The Octonion Tree has rank one.
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// The seed this sampler was created with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Always `1`: the Octonion Tree is a rank-one model.
    pub fn rank(&self) -> usize {
        1
    }

    /// A sampler with a different seed.
    pub fn with_seed(&self, seed: u64) -> Self {
        Self { seed }
    }

    /// Evaluates the noise at `point`.
    ///
    /// # Errors
    ///
    /// Returns an [`Error`] if the point violates the numerical contract.
    pub fn sample(&self, point: &[f64]) -> Result<f64> {
        validate_point(point)?;
        Ok(Tree::new(self.seed, point.len()).value(point))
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
        Ok(Tree::new(self.seed, point.len()).value_gradient(
            point,
            gradient,
            &mut Scratch::default(),
        ))
    }

    /// Builds an incremental tree cache holding `point`.
    ///
    /// # Errors
    ///
    /// As for [`sample`](Self::sample).
    pub fn create_cache(&self, point: &[f64]) -> Result<OctonionCache> {
        OctonionCache::new(*self, point)
    }
}

impl Kernel for OctonionNoise {
    type Scratch = Scratch;

    fn value(&self, point: &[f64], _scratch: &mut Scratch) -> f64 {
        Tree::new(self.seed, point.len()).value(point)
    }

    fn value_gradient(&self, point: &[f64], gradient: &mut [f64], scratch: &mut Scratch) -> f64 {
        Tree::new(self.seed, point.len()).value_gradient(point, gradient, scratch)
    }
}

impl_common_api!(OctonionNoise);

/// Incremental evaluation state for [`OctonionNoise`].
///
/// Stores every tree node; [`update`](Self::update) recomputes only the path
/// from the edited leaf to the root in `O(log n)` using the same bracketing
/// as a full evaluation, so [`value`](Self::value) is bit-identical to
/// [`OctonionNoise::sample`] at the stored point. A failed update leaves the
/// cache unchanged.
///
/// ```
/// use factorized_noise::OctonionNoise;
///
/// # fn main() -> Result<(), factorized_noise::Error> {
/// let noise = OctonionNoise::new(7);
/// let mut cache = noise.create_cache(&[0.137, 0.271, 0.419])?;
/// cache.update(2, 1.419)?;
/// assert_eq!(cache.value(), noise.sample(&[0.137, 0.271, 1.419])?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct OctonionCache {
    noise: OctonionNoise,
    tree: Tree,
    x: Vec<f64>,
    states: Vec<Pair>,
}

impl OctonionCache {
    fn new(noise: OctonionNoise, point: &[f64]) -> Result<Self> {
        validate_point(point)?;
        let tree = Tree::new(noise.seed, point.len());
        let mut cache = Self {
            noise,
            tree,
            x: point.to_vec(),
            states: Vec::new(),
        };
        cache.rebuild();
        Ok(cache)
    }

    /// The current value of the field at the stored point.
    #[inline]
    pub fn value(&self) -> f64 {
        self.tree.read(self.states[1])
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
    pub fn noise(&self) -> &OctonionNoise {
        &self.noise
    }

    /// Squared norm of the unmarked root state, which is `1` up to rounding.
    pub fn unmarked_norm_squared(&self) -> f64 {
        self.states[1].0.iter().map(|a| a * a).sum()
    }

    /// Approximate heap and inline bytes retained by the cache.
    pub fn retained_bytes(&self) -> usize {
        std::mem::size_of_val(self)
            + self.x.capacity() * std::mem::size_of::<f64>()
            + self.states.capacity() * std::mem::size_of::<Pair>()
    }

    /// Recomputes every tree node from the stored coordinates.
    pub fn rebuild(&mut self) {
        let mut states = vec![EMPTY; 2 * self.tree.n.next_power_of_two()];
        self.tree
            .build(&self.x, 0, self.tree.n, 1, &mut states, &mut []);
        self.states = states;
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
        let (state, _) = self.tree.leaf(axis, value);
        let (mut lo, mut hi, mut slot) = (0, self.tree.n, 1);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if axis < mid {
                hi = mid;
                slot *= 2;
            } else {
                lo = mid;
                slot = 2 * slot + 1;
            }
        }
        self.states[slot] = state;
        while slot > 1 {
            slot /= 2;
            self.states[slot] = join(self.states[2 * slot], self.states[2 * slot + 1]);
        }
        self.x[axis] = value;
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
        for &(axis, value) in updates {
            self.apply(axis, value);
        }
        Ok(())
    }
}

impl std::fmt::Debug for OctonionCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OctonionCache")
            .field("seed", &self.noise.seed)
            .field("dimension", &self.x.len())
            .field("value", &self.value())
            .finish()
    }
}
