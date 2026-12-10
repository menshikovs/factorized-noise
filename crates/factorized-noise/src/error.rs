//! Typed errors returned for invalid user input.

use core::fmt;

use crate::{COORDINATE_LIMIT, MAX_DIMENSION, MAX_RANK};

/// Convenient alias for results produced by this crate.
pub type Result<T> = core::result::Result<T, Error>;

/// Error returned when an argument violates the numerical contract.
///
/// No public function in this crate panics on invalid user input; it returns
/// one of these variants instead, and a failed call leaves caches unchanged.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A point or batch has zero dimension.
    EmptyPoint,
    /// The rank is zero.
    ZeroRank,
    /// The rank exceeds [`MAX_RANK`].
    RankTooLarge {
        /// The requested rank.
        rank: usize,
    },
    /// The dimension exceeds [`MAX_DIMENSION`].
    DimensionTooLarge {
        /// The requested dimension.
        dimension: usize,
    },
    /// A coordinate is NaN or infinite.
    NonFiniteCoordinate {
        /// Axis of the offending coordinate.
        axis: usize,
        /// The offending value.
        value: f64,
    },
    /// A finite coordinate lies outside `[-2^40, 2^40]`.
    CoordinateOutOfRange {
        /// Axis of the offending coordinate.
        axis: usize,
        /// The offending value.
        value: f64,
    },
    /// A point does not have the dimension the object was built for.
    DimensionMismatch {
        /// Dimension required by the object.
        expected: usize,
        /// Dimension supplied by the caller.
        actual: usize,
    },
    /// An axis index is not smaller than the dimension.
    AxisOutOfBounds {
        /// The offending axis.
        axis: usize,
        /// The dimension of the object.
        dimension: usize,
    },
    /// A flat batch buffer is not a whole number of points.
    InvalidBatchLength {
        /// Length of the flat coordinate buffer.
        len: usize,
        /// Dimension of one point.
        dimension: usize,
    },
    /// An output buffer has the wrong length.
    OutputLengthMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A point of a batch is invalid; `source` describes why.
    AtPoint {
        /// Zero-based index of the offending point in the batch.
        point: usize,
        /// The underlying error.
        source: Box<Error>,
    },
    /// A raw Philox counter field does not fit its bit width.
    CounterOverflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPoint => f.write_str("dimension must be at least 1"),
            Self::ZeroRank => f.write_str("rank must be at least 1"),
            Self::RankTooLarge { rank } => {
                write!(f, "rank {rank} exceeds the maximum of {MAX_RANK}")
            }
            Self::DimensionTooLarge { dimension } => {
                write!(f, "dimension {dimension} exceeds the maximum of {MAX_DIMENSION}")
            }
            Self::NonFiniteCoordinate { axis, value } => {
                write!(f, "coordinate {axis} is not finite ({value})")
            }
            Self::CoordinateOutOfRange { axis, value } => write!(
                f,
                "coordinate {axis} = {value} is outside [-{COORDINATE_LIMIT}, {COORDINATE_LIMIT}] (±2^40)"
            ),
            Self::DimensionMismatch { expected, actual } => {
                write!(f, "expected a point of dimension {expected}, got {actual}")
            }
            Self::AxisOutOfBounds { axis, dimension } => {
                write!(f, "axis {axis} is out of bounds for dimension {dimension}")
            }
            Self::InvalidBatchLength { len, dimension } => write!(
                f,
                "batch buffer of length {len} is not a multiple of dimension {dimension}"
            ),
            Self::OutputLengthMismatch { expected, actual } => {
                write!(f, "output buffer has length {actual}, expected {expected}")
            }
            Self::AtPoint { point, source } => write!(f, "point {point}: {source}"),
            Self::CounterOverflow => f.write_str("Philox counter field exceeds its bit width"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AtPoint { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}
