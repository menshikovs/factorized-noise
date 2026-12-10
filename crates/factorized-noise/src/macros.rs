//! Methods that are identical for all three noise families.
//!
//! Each family provides `Kernel` (pointwise value and value+gradient on a
//! validated point) and the inherent `sample` / `value_gradient_into`; this
//! macro derives the allocating, batch and parallel conveniences from them.

macro_rules! impl_common_api {
    ($ty:ty) => {
        impl $ty {
            /// Computes the analytical gradient at `point`.
            ///
            /// Equivalent to [`value_gradient`](Self::value_gradient) without
            /// the value.
            ///
            /// # Errors
            ///
            /// Returns an [`Error`](crate::Error) if the point violates the
            /// numerical contract.
            pub fn gradient(&self, point: &[f64]) -> $crate::Result<Vec<f64>> {
                self.value_gradient(point).map(|(_, gradient)| gradient)
            }

            /// Computes the value and the analytical gradient at `point`.
            ///
            /// The gradient is the exact derivative of the interpolated
            /// field, computed by reverse differentiation in linear time.
            ///
            /// # Errors
            ///
            /// Returns an [`Error`](crate::Error) if the point violates the
            /// numerical contract.
            pub fn value_gradient(&self, point: &[f64]) -> $crate::Result<(f64, Vec<f64>)> {
                let mut gradient = vec![0.; point.len()];
                let value = self.value_gradient_into(point, &mut gradient)?;
                Ok((value, gradient))
            }

            /// Evaluates a flat row-major batch of `points.len() / dimension`
            /// points and returns one value per point.
            ///
            /// All points are validated before any work is done. Results are
            /// identical to calling [`sample`](Self::sample) per point.
            ///
            /// # Errors
            ///
            /// Returns [`Error::InvalidBatchLength`](crate::Error::InvalidBatchLength) if the
            /// buffer is not a whole number of points, or
            /// [`Error::AtPoint`](crate::Error::AtPoint) for the first invalid point.
            pub fn sample_batch(
                &self,
                points: &[f64],
                dimension: usize,
            ) -> $crate::Result<Vec<f64>> {
                let mut out = vec![0.; $crate::batch::batch_count(points, dimension)?];
                $crate::batch::values_into(self, points, dimension, &mut out)?;
                Ok(out)
            }

            /// Like [`sample_batch`](Self::sample_batch), writing into `out`.
            ///
            /// # Errors
            ///
            /// As for [`sample_batch`](Self::sample_batch), plus
            /// [`Error::OutputLengthMismatch`](crate::Error::OutputLengthMismatch) if `out` does not
            /// hold exactly one value per point.
            pub fn sample_batch_into(
                &self,
                points: &[f64],
                dimension: usize,
                out: &mut [f64],
            ) -> $crate::Result<()> {
                $crate::batch::values_into(self, points, dimension, out)
            }

            /// Evaluates values and gradients for a flat row-major batch.
            ///
            /// Returns `(values, gradients)` where `gradients` is a flat
            /// row-major buffer with the same layout as `points`.
            ///
            /// # Errors
            ///
            /// As for [`sample_batch`](Self::sample_batch).
            pub fn value_gradient_batch(
                &self,
                points: &[f64],
                dimension: usize,
            ) -> $crate::Result<(Vec<f64>, Vec<f64>)> {
                let count = $crate::batch::batch_count(points, dimension)?;
                let mut values = vec![0.; count];
                let mut gradients = vec![0.; points.len()];
                $crate::batch::value_gradients_into(
                    self,
                    points,
                    dimension,
                    &mut values,
                    &mut gradients,
                )?;
                Ok((values, gradients))
            }

            /// Like [`value_gradient_batch`](Self::value_gradient_batch),
            /// writing into caller-provided buffers.
            ///
            /// # Errors
            ///
            /// As for [`sample_batch_into`](Self::sample_batch_into); the
            /// gradient buffer must have the same length as `points`.
            pub fn value_gradient_batch_into(
                &self,
                points: &[f64],
                dimension: usize,
                values: &mut [f64],
                gradients: &mut [f64],
            ) -> $crate::Result<()> {
                $crate::batch::value_gradients_into(self, points, dimension, values, gradients)
            }

            /// Multi-threaded [`sample_batch_into`](Self::sample_batch_into).
            ///
            /// Uses the current rayon thread pool. Every point is computed
            /// independently, so the results are bit-identical to the
            /// sequential version.
            #[cfg(feature = "parallel")]
            #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
            pub fn par_sample_batch_into(
                &self,
                points: &[f64],
                dimension: usize,
                out: &mut [f64],
            ) -> $crate::Result<()> {
                $crate::batch::par_values_into(self, points, dimension, out)
            }

            /// Multi-threaded
            /// [`value_gradient_batch_into`](Self::value_gradient_batch_into).
            ///
            /// Bit-identical to the sequential version.
            #[cfg(feature = "parallel")]
            #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
            pub fn par_value_gradient_batch_into(
                &self,
                points: &[f64],
                dimension: usize,
                values: &mut [f64],
                gradients: &mut [f64],
            ) -> $crate::Result<()> {
                $crate::batch::par_value_gradients_into(self, points, dimension, values, gradients)
            }
        }
    };
}

pub(crate) use impl_common_api;
