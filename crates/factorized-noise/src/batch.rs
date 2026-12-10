//! Shared batch drivers for the three noise families.
//!
//! A batch is a flat, row-major buffer of `count * dimension` coordinates.
//! All points are validated before any output is written, so an invalid
//! point never leaves a partially filled output.

use crate::cell::validate_coordinate;
use crate::error::{Error, Result};
use crate::MAX_DIMENSION;

/// Pointwise kernel evaluated by the batch drivers. Inputs are pre-validated.
pub(crate) trait Kernel: Sync {
    type Scratch: Default + Send;

    fn value(&self, point: &[f64], scratch: &mut Self::Scratch) -> f64;

    /// Writes the gradient into `gradient` (length = `point.len()`).
    fn value_gradient(
        &self,
        point: &[f64],
        gradient: &mut [f64],
        scratch: &mut Self::Scratch,
    ) -> f64;
}

/// Number of points, for sizing an output before the full validation.
pub(crate) fn batch_count(points: &[f64], dimension: usize) -> Result<usize> {
    if dimension == 0 {
        return Err(Error::EmptyPoint);
    }
    Ok(points.len() / dimension)
}

/// Validates the batch layout and every coordinate; returns the point count.
pub(crate) fn check_batch(points: &[f64], dimension: usize) -> Result<usize> {
    if dimension == 0 {
        return Err(Error::EmptyPoint);
    }
    if dimension > MAX_DIMENSION {
        return Err(Error::DimensionTooLarge { dimension });
    }
    if points.len() % dimension != 0 {
        return Err(Error::InvalidBatchLength {
            len: points.len(),
            dimension,
        });
    }
    for (index, point) in points.chunks_exact(dimension).enumerate() {
        for (axis, &value) in point.iter().enumerate() {
            validate_coordinate(axis, value).map_err(|source| Error::AtPoint {
                point: index,
                source: Box::new(source),
            })?;
        }
    }
    Ok(points.len() / dimension)
}

fn check_len(expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(Error::OutputLengthMismatch { expected, actual })
    }
}

pub(crate) fn values_into<K: Kernel>(
    kernel: &K,
    points: &[f64],
    dimension: usize,
    out: &mut [f64],
) -> Result<()> {
    let count = check_batch(points, dimension)?;
    check_len(count, out.len())?;
    let mut scratch = K::Scratch::default();
    for (point, slot) in points.chunks_exact(dimension).zip(out.iter_mut()) {
        *slot = kernel.value(point, &mut scratch);
    }
    Ok(())
}

pub(crate) fn value_gradients_into<K: Kernel>(
    kernel: &K,
    points: &[f64],
    dimension: usize,
    values: &mut [f64],
    gradients: &mut [f64],
) -> Result<()> {
    let count = check_batch(points, dimension)?;
    check_len(count, values.len())?;
    check_len(points.len(), gradients.len())?;
    let mut scratch = K::Scratch::default();
    for ((point, value), gradient) in points
        .chunks_exact(dimension)
        .zip(values.iter_mut())
        .zip(gradients.chunks_exact_mut(dimension))
    {
        *value = kernel.value_gradient(point, gradient, &mut scratch);
    }
    Ok(())
}

#[cfg(feature = "parallel")]
pub(crate) fn par_values_into<K: Kernel>(
    kernel: &K,
    points: &[f64],
    dimension: usize,
    out: &mut [f64],
) -> Result<()> {
    use rayon::prelude::*;
    let count = check_batch(points, dimension)?;
    check_len(count, out.len())?;
    points
        .par_chunks_exact(dimension)
        .zip(out.par_iter_mut())
        .with_min_len(8)
        .for_each_init(K::Scratch::default, |scratch, (point, slot)| {
            *slot = kernel.value(point, scratch);
        });
    Ok(())
}

#[cfg(feature = "parallel")]
pub(crate) fn par_value_gradients_into<K: Kernel>(
    kernel: &K,
    points: &[f64],
    dimension: usize,
    values: &mut [f64],
    gradients: &mut [f64],
) -> Result<()> {
    use rayon::prelude::*;
    let count = check_batch(points, dimension)?;
    check_len(count, values.len())?;
    check_len(points.len(), gradients.len())?;
    points
        .par_chunks_exact(dimension)
        .zip(values.par_iter_mut())
        .zip(gradients.par_chunks_exact_mut(dimension))
        .with_min_len(8)
        .for_each_init(
            K::Scratch::default,
            |scratch, ((point, value), gradient)| {
                *value = kernel.value_gradient(point, gradient, scratch);
            },
        );
    Ok(())
}
