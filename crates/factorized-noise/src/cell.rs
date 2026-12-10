//! Lattice cell decomposition with the quintic fade and complementary weights.

use crate::error::{Error, Result};
use crate::{COORDINATE_LIMIT, MAX_DIMENSION};

/// One coordinate decomposed into its integer knot and fade weights.
///
/// `low` and `high` are evaluated from whichever endpoint is nearer so that
/// no cancellation occurs close to either lattice node.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cell {
    pub(crate) k: i64,
    pub(crate) t: f64,
    pub(crate) u: f64,
    pub(crate) low: f64,
    pub(crate) high: f64,
}

impl Cell {
    /// `x` must already satisfy the coordinate contract.
    #[inline]
    pub(crate) fn new(x: f64) -> Self {
        debug_assert!((-COORDINATE_LIMIT..=COORDINATE_LIMIT).contains(&x));
        let k = x.floor();
        let t = x - k;
        let u = (k + 1.) - x;
        let fade = |s: f64| s * s * s * (10. + s * (-15. + 6. * s));
        let (low, high) = if t <= 0.5 {
            let high = fade(t);
            (1. - high, high)
        } else {
            let low = fade(u);
            (low, 1. - low)
        };
        Self {
            k: k as i64,
            t,
            u,
            low,
            high,
        }
    }

    /// Derivative of the fade function: `30 t^2 u^2`.
    #[inline]
    pub(crate) fn fade_derivative(&self) -> f64 {
        30. * self.t * self.t * self.u * self.u
    }
}

/// Checks one coordinate against the contract.
#[inline]
pub(crate) fn validate_coordinate(axis: usize, value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::NonFiniteCoordinate { axis, value });
    }
    if !(-COORDINATE_LIMIT..=COORDINATE_LIMIT).contains(&value) {
        return Err(Error::CoordinateOutOfRange { axis, value });
    }
    Ok(())
}

/// Checks the dimension and every coordinate of a point.
pub(crate) fn validate_point(point: &[f64]) -> Result<()> {
    if point.is_empty() {
        return Err(Error::EmptyPoint);
    }
    if point.len() > MAX_DIMENSION {
        return Err(Error::DimensionTooLarge {
            dimension: point.len(),
        });
    }
    for (axis, &value) in point.iter().enumerate() {
        validate_coordinate(axis, value)?;
    }
    Ok(())
}
