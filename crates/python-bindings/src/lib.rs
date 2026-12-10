//! Python bindings for the `factorized-noise` core crate.
//!
//! All numerics live in the core crate; this module only converts arguments,
//! maps errors to Python exceptions and releases the GIL around long native
//! computations. Inputs are always copied into owned `f64` buffers before the
//! GIL is released, so Python code can never mutate memory that native code is
//! reading. No zero-copy guarantee is made.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use factorized_noise as fgn;
use numpy::{PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

/// Batches smaller than this are evaluated sequentially when `threads=None`.
const PARALLEL_THRESHOLD: usize = 128;

// ---------------------------------------------------------------- errors ---

fn to_py_err(error: fgn::Error) -> PyErr {
    let mut root = &error;
    while let fgn::Error::AtPoint { source, .. } = root {
        root = source;
    }
    match root {
        fgn::Error::AxisOutOfBounds { .. } => PyIndexError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

// ------------------------------------------------------------ conversion ---

/// Validates the dtype and returns a float64 ndarray (copying only if needed).
fn float_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    // Fast path: a native-endian float64 ndarray needs no conversion at all.
    if let Ok(arr) = obj.cast::<PyArrayDyn<f64>>() {
        return Ok(arr.clone());
    }
    let py = obj.py();
    let np = py.import("numpy")?;
    let arr = np.call_method1("asarray", (obj,))?;
    let dtype = arr.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
    let ok = match kind.as_str() {
        "f" => itemsize <= 8,
        "i" | "u" => true,
        _ => false,
    };
    if !ok {
        let name: String = dtype.str()?.extract()?;
        return Err(PyTypeError::new_err(format!(
            "unsupported dtype '{name}': coordinates must have a real floating-point dtype of at most 64 bits or an integer dtype"
        )));
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item("copy", false)?;
    let arr = arr.call_method("astype", ("float64",), Some(&kwargs))?;
    Ok(arr.cast_into::<PyArrayDyn<f64>>()?)
}

fn copy_out(arr: &Bound<'_, PyArrayDyn<f64>>) -> Vec<f64> {
    let ro = arr.readonly();
    // `as_slice` also succeeds for Fortran-contiguous arrays, in *memory* order,
    // so the fast path is restricted to C-contiguous arrays.
    match ro.as_slice() {
        Ok(slice) if arr.is_c_contiguous() => slice.to_vec(),
        _ => ro.as_array().iter().copied().collect(),
    }
}

fn map_overflow(e: PyErr, py: Python<'_>) -> PyErr {
    if e.is_instance_of::<PyOverflowError>(py) {
        PyValueError::new_err("value is too large to be represented as float64")
    } else {
        e
    }
}

/// A point: list, tuple, or one-dimensional array-like of real numbers.
fn extract_point(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let py = obj.py();
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        return obj.extract::<Vec<f64>>().map_err(|e| map_overflow(e, py));
    }
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "a point must be a sequence of numbers, not a string",
        ));
    }
    let arr = float_array(obj)?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "a point must be one-dimensional, got an array with {} dimension(s)",
            arr.ndim()
        )));
    }
    Ok(copy_out(&arr))
}

/// A batch: array-like of shape `(count, dimension)`.
fn extract_points(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize, usize)> {
    let arr = float_array(obj)?;
    if arr.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "points must be two-dimensional with shape (count, dimension), got {} dimension(s)",
            arr.ndim()
        )));
    }
    let shape = arr.shape();
    let (count, dimension) = (shape[0], shape[1]);
    Ok((copy_out(&arr), count, dimension))
}

fn negative_axis(axis: i64) -> PyErr {
    PyIndexError::new_err(format!(
        "axis {axis} is negative; negative axes are not supported"
    ))
}

fn extract_axis(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    let axis = obj.extract::<i64>().map_err(|e: PyErr| {
        if e.is_instance_of::<PyOverflowError>(obj.py()) {
            PyIndexError::new_err("axis is out of bounds")
        } else {
            e
        }
    })?;
    usize::try_from(axis).map_err(|_| negative_axis(axis))
}

fn extract_axes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let py = obj.py();
    let arr = py.import("numpy")?.call_method1("asarray", (obj,))?;
    let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
    let size: usize = arr.getattr("size")?.extract()?;
    if size != 0 && kind != "i" && kind != "u" {
        return Err(PyTypeError::new_err("axes must be integers"));
    }
    let arr = arr.call_method1("astype", ("int64",))?;
    let arr = arr.cast_into::<PyArrayDyn<i64>>()?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err("axes must be one-dimensional"));
    }
    arr.readonly()
        .as_array()
        .iter()
        .map(|&a| usize::try_from(a).map_err(|_| negative_axis(a)))
        .collect()
}

fn extract_seed(obj: &Bound<'_, PyAny>) -> PyResult<u64> {
    obj.extract::<u64>().map_err(|e| {
        if e.is_instance_of::<PyOverflowError>(obj.py()) {
            PyValueError::new_err("seed must be an integer in [0, 2**64 - 1]")
        } else {
            e
        }
    })
}

fn rank_from(rank: i64) -> PyResult<usize> {
    usize::try_from(rank)
        .map_err(|_| PyValueError::new_err("rank must be an integer in [1, 65536]"))
}

// --------------------------------------------------------------- threads ---

type PoolMap = Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>;

fn pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<PoolMap> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .map_err(|_| PyValueError::new_err("thread-pool registry is poisoned"))?;
    if let Some(p) = pools.get(&threads) {
        return Ok(p.clone());
    }
    let p = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(format!("could not create a thread pool: {e}")))?,
    );
    pools.insert(threads, p.clone());
    Ok(p)
}

/// How a batch is executed.
enum Plan {
    Sequential,
    Global,
    Dedicated(Arc<rayon::ThreadPool>),
}

fn plan(threads: Option<usize>, count: usize) -> PyResult<Plan> {
    Ok(match threads {
        None if count < PARALLEL_THRESHOLD => Plan::Sequential,
        None => Plan::Global,
        Some(0) => return Err(PyValueError::new_err("threads must be at least 1")),
        Some(1) => Plan::Sequential,
        Some(n) => Plan::Dedicated(pool(n)?),
    })
}

fn run<R: Send>(plan: &Plan, job: impl FnOnce(bool) -> R + Send) -> R {
    match plan {
        Plan::Sequential => job(false),
        Plan::Global => job(true),
        Plan::Dedicated(pool) => pool.install(|| job(true)),
    }
}

// ----------------------------------------------------------------- model ---

trait Model: Copy + Send + Sync + 'static {
    fn sample(&self, point: &[f64]) -> fgn::Result<f64>;
    fn value_gradient_into(&self, point: &[f64], gradient: &mut [f64]) -> fgn::Result<f64>;
    fn batch(&self, points: &[f64], dim: usize, out: &mut [f64], parallel: bool)
        -> fgn::Result<()>;
    fn batch_vg(
        &self,
        points: &[f64],
        dim: usize,
        values: &mut [f64],
        gradients: &mut [f64],
        parallel: bool,
    ) -> fgn::Result<()>;
}

macro_rules! impl_model {
    ($ty:ty) => {
        impl Model for $ty {
            fn sample(&self, point: &[f64]) -> fgn::Result<f64> {
                <$ty>::sample(self, point)
            }
            fn value_gradient_into(&self, point: &[f64], gradient: &mut [f64]) -> fgn::Result<f64> {
                <$ty>::value_gradient_into(self, point, gradient)
            }
            fn batch(
                &self,
                points: &[f64],
                dim: usize,
                out: &mut [f64],
                parallel: bool,
            ) -> fgn::Result<()> {
                if parallel {
                    self.par_sample_batch_into(points, dim, out)
                } else {
                    self.sample_batch_into(points, dim, out)
                }
            }
            fn batch_vg(
                &self,
                points: &[f64],
                dim: usize,
                values: &mut [f64],
                gradients: &mut [f64],
                parallel: bool,
            ) -> fgn::Result<()> {
                if parallel {
                    self.par_value_gradient_batch_into(points, dim, values, gradients)
                } else {
                    self.value_gradient_batch_into(points, dim, values, gradients)
                }
            }
        }
    };
}
impl_model!(fgn::ScalarNoise);
impl_model!(fgn::QuaternionNoise);
impl_model!(fgn::OctonionNoise);

fn do_sample<M: Model>(model: &M, point: &Bound<'_, PyAny>) -> PyResult<f64> {
    let point = extract_point(point)?;
    model.sample(&point).map_err(to_py_err)
}

fn do_value_gradient<'py, M: Model>(
    model: &M,
    point: &Bound<'py, PyAny>,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let py = point.py();
    let point = extract_point(point)?;
    let mut gradient = vec![0.0; point.len()];
    let value = model
        .value_gradient_into(&point, &mut gradient)
        .map_err(to_py_err)?;
    Ok((value, PyArray1::from_vec(py, gradient)))
}

fn do_sample_batch<'py, M: Model>(
    model: &M,
    points: &Bound<'py, PyAny>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let py = points.py();
    let (data, count, dim) = extract_points(points)?;
    let plan = plan(threads, count)?;
    let model = *model;
    let result = py.detach(move || {
        let mut out = vec![0.0; count];
        run(&plan, |parallel| {
            model.batch(&data, dim, &mut out, parallel)
        })
        .map(|()| out)
    });
    Ok(PyArray1::from_vec(py, result.map_err(to_py_err)?))
}

type ValueGradientBatch<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

fn do_value_gradient_batch<'py, M: Model>(
    model: &M,
    points: &Bound<'py, PyAny>,
    threads: Option<usize>,
) -> PyResult<ValueGradientBatch<'py>> {
    let py = points.py();
    let (data, count, dim) = extract_points(points)?;
    let plan = plan(threads, count)?;
    let model = *model;
    let result = py.detach(move || {
        let mut values = vec![0.0; count];
        let mut gradients = vec![0.0; data.len()];
        run(&plan, |parallel| {
            model.batch_vg(&data, dim, &mut values, &mut gradients, parallel)
        })
        .map(|()| (values, gradients))
    });
    let (values, gradients) = result.map_err(to_py_err)?;
    let gradients = PyArray1::from_vec(py, gradients).reshape((count, dim))?;
    Ok((PyArray1::from_vec(py, values), gradients))
}

// ---------------------------------------------------------------- classes ---

macro_rules! noise_class {
    (
        $(#[$meta:meta])*
        $py_name:ident, $name:literal, $inner:ty, $cache_py:ident, $cache_name:literal, $cache_inner:ty,
        { $($extra:tt)* }
    ) => {
        $(#[$meta])*
        #[pyclass(module = "factorized_noise", name = $name, frozen)]
        pub struct $py_name {
            inner: $inner,
        }

        #[pymethods]
        impl $py_name {
            $($extra)*

            /// The seed (an integer in ``[0, 2**64 - 1]``).
            #[getter]
            fn seed(&self) -> u64 {
                self.inner.seed()
            }

            /// Evaluate the noise at one point.
            ///
            /// ``point`` is a list, tuple or one-dimensional NumPy array of real numbers
            /// (float64 is used as is; float32 and integer dtypes are converted exactly).
            /// Returns a Python ``float``.
            ///
            /// Raises ``ValueError`` for an empty point, NaN/infinite coordinates,
            /// coordinates outside ``[-2**40, 2**40]`` or more than 65536 coordinates.
            fn sample(&self, point: &Bound<'_, PyAny>) -> PyResult<f64> {
                do_sample(&self.inner, point)
            }

            /// Return the analytical gradient at ``point`` as a float64 array.
            fn gradient<'py>(&self, point: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArray1<f64>>> {
                Ok(do_value_gradient(&self.inner, point)?.1)
            }

            /// Return ``(value, gradient)`` at ``point``; the gradient is a float64 array
            /// with one entry per coordinate.
            fn value_gradient<'py>(
                &self,
                point: &Bound<'py, PyAny>,
            ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
                do_value_gradient(&self.inner, point)
            }

            /// Evaluate a batch of points.
            ///
            /// ``points`` is an array-like of shape ``(count, dimension)``. Returns a float64
            /// array of shape ``(count,)``. The input is copied once (no zero-copy
            /// guarantee) and the GIL is released during the computation.
            ///
            /// ``threads=None`` runs large batches on all cores, ``threads=1`` is
            /// sequential and ``threads=k`` uses a dedicated pool of ``k`` threads.
            /// The result does not depend on ``threads``.
            #[pyo3(signature = (points, *, threads=None))]
            fn sample_batch<'py>(
                &self,
                points: &Bound<'py, PyAny>,
                threads: Option<usize>,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                do_sample_batch(&self.inner, points, threads)
            }

            /// Evaluate values and analytical gradients for a batch.
            ///
            /// Returns ``(values, gradients)`` of shapes ``(count,)`` and
            /// ``(count, dimension)``. See ``sample_batch`` for ``threads``.
            #[pyo3(signature = (points, *, threads=None))]
            fn value_gradient_batch<'py>(
                &self,
                points: &Bound<'py, PyAny>,
                threads: Option<usize>,
            ) -> PyResult<ValueGradientBatch<'py>> {
                do_value_gradient_batch(&self.inner, points, threads)
            }

            /// Create an incremental cache holding ``point``.
            fn create_cache(&self, point: &Bound<'_, PyAny>) -> PyResult<$cache_py> {
                let point = extract_point(point)?;
                let inner = self.inner.create_cache(&point).map_err(to_py_err)?;
                Ok($cache_py { inner })
            }
        }

        #[pyclass(module = "factorized_noise", name = $cache_name)]
        pub struct $cache_py {
            inner: $cache_inner,
        }
    };
}

macro_rules! cache_methods {
    ($cache_py:ident) => {
        #[pymethods]
        impl $cache_py {
            /// The current value of the field at the stored point.
            #[getter]
            fn value(&self) -> f64 {
                self.inner.value()
            }

            /// Number of coordinates of the stored point.
            #[getter]
            fn dimension(&self) -> usize {
                self.inner.dimension()
            }

            /// The seed of the sampler this cache was created from.
            #[getter]
            fn seed(&self) -> u64 {
                self.inner.noise().seed()
            }

            /// The rank of the sampler this cache was created from.
            #[getter]
            fn rank(&self) -> usize {
                self.inner.noise().rank()
            }

            /// A copy of the stored point as a float64 array.
            #[getter]
            fn point<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
                PyArray1::from_slice(py, self.inner.point())
            }

            /// Approximate number of bytes retained by the cache.
            #[getter]
            fn nbytes(&self) -> usize {
                self.inner.retained_bytes()
            }

            /// Set coordinate ``axis`` to ``value``.
            ///
            /// Raises ``IndexError`` for an invalid axis and ``ValueError`` for an invalid
            /// coordinate; the cache is unchanged on error.
            fn update(&mut self, axis: &Bound<'_, PyAny>, value: f64) -> PyResult<()> {
                let axis = extract_axis(axis)?;
                self.inner.update(axis, value).map_err(to_py_err)
            }

            /// Apply several edits in order: ``axes[i]`` is set to ``values[i]``.
            ///
            /// All edits are validated first; if any is invalid nothing is applied.
            /// Repeated axes are applied in input order.
            fn update_many(
                &mut self,
                axes: &Bound<'_, PyAny>,
                values: &Bound<'_, PyAny>,
            ) -> PyResult<()> {
                let axes = extract_axes(axes)?;
                let values = extract_values(values)?;
                if axes.len() != values.len() {
                    return Err(PyValueError::new_err(format!(
                        "axes and values must have the same length, got {} and {}",
                        axes.len(),
                        values.len()
                    )));
                }
                let updates: Vec<(usize, f64)> = axes.into_iter().zip(values).collect();
                self.inner.update_many(&updates).map_err(to_py_err)
            }

            /// Replace the stored point by ``point`` (same dimension) and rebuild.
            fn reset(&mut self, point: &Bound<'_, PyAny>) -> PyResult<()> {
                let point = extract_point(point)?;
                self.inner.reset(&point).map_err(to_py_err)
            }

            /// Recompute the whole state from the stored coordinates.
            fn rebuild(&mut self) {
                self.inner.rebuild();
            }

            fn __repr__(&self) -> String {
                format!("{:?}", self.inner)
            }
        }
    };
}

/// Edit values; unlike a point, an empty sequence is allowed.
fn extract_values(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    extract_point(obj)
}

noise_class!(
    /// Scalar Factorized Gradient Noise with unit complex phase factors.
    ///
    /// ``ScalarNoise(seed, rank=1)``: ``seed`` is an integer in ``[0, 2**64 - 1]`` and
    /// ``rank`` an integer in ``[1, 65536]``. The dimension is the length of the point
    /// passed to each call (1 to 65536 coordinates, each a finite float in
    /// ``[-2**40, 2**40]``). The field is zero at every integer lattice point.
    ///
    /// Example::
    ///
    ///     noise = ScalarNoise(seed=42, rank=4)
    ///     value = noise.sample([0.137, 0.271, 0.419])
    PyScalarNoise,
    "ScalarNoise",
    fgn::ScalarNoise,
    PyScalarCache,
    "ScalarCache",
    fgn::ScalarCache,
    {
        #[new]
        #[pyo3(signature = (seed, rank=1))]
        fn new(seed: &Bound<'_, PyAny>, rank: i64) -> PyResult<Self> {
            let inner =
                fgn::ScalarNoise::new(extract_seed(seed)?, rank_from(rank)?).map_err(to_py_err)?;
            Ok(Self { inner })
        }

        /// The number of independent rank components.
        #[getter]
        fn rank(&self) -> usize {
            self.inner.rank()
        }

        /// A sampler with the same rank and a different seed.
        fn with_seed(&self, seed: &Bound<'_, PyAny>) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.with_seed(extract_seed(seed)?),
            })
        }

        fn __repr__(&self) -> String {
            format!(
                "ScalarNoise(seed={}, rank={})",
                self.inner.seed(),
                self.inner.rank()
            )
        }

        fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
            other
                .extract::<PyRef<'_, Self>>()
                .is_ok_and(|o| o.inner == self.inner)
        }

        fn __hash__(&self) -> u64 {
            self.inner.seed() ^ (self.inner.rank() as u64).rotate_left(32)
        }

        fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyAny>, (u64, usize)) {
            let inner = slf.get().inner;
            (slf.get_type().into_any(), (inner.seed(), inner.rank()))
        }
    }
);

noise_class!(
    /// Quaternion Factorized Gradient Noise with unit quaternion factors.
    ///
    /// ``QuaternionNoise(seed, rank=1)``; same argument contract as ``ScalarNoise``.
    PyQuaternionNoise,
    "QuaternionNoise",
    fgn::QuaternionNoise,
    PyQuaternionCache,
    "QuaternionCache",
    fgn::QuaternionCache,
    {
        #[new]
        #[pyo3(signature = (seed, rank=1))]
        fn new(seed: &Bound<'_, PyAny>, rank: i64) -> PyResult<Self> {
            let inner = fgn::QuaternionNoise::new(extract_seed(seed)?, rank_from(rank)?)
                .map_err(to_py_err)?;
            Ok(Self { inner })
        }

        /// The number of independent rank components.
        #[getter]
        fn rank(&self) -> usize {
            self.inner.rank()
        }

        /// A sampler with the same rank and a different seed.
        fn with_seed(&self, seed: &Bound<'_, PyAny>) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.with_seed(extract_seed(seed)?),
            })
        }

        fn __repr__(&self) -> String {
            format!(
                "QuaternionNoise(seed={}, rank={})",
                self.inner.seed(),
                self.inner.rank()
            )
        }

        fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
            other
                .extract::<PyRef<'_, Self>>()
                .is_ok_and(|o| o.inner == self.inner)
        }

        fn __hash__(&self) -> u64 {
            self.inner.seed() ^ (self.inner.rank() as u64).rotate_left(32)
        }

        fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyAny>, (u64, usize)) {
            let inner = slf.get().inner;
            (slf.get_type().into_any(), (inner.seed(), inner.rank()))
        }
    }
);

noise_class!(
    /// Octonion Tree Factorized Gradient Noise (rank one).
    ///
    /// ``OctonionNoise(seed, rank=1)``. The Octonion Tree is a rank-one model; passing
    /// ``rank != 1`` raises ``ValueError``. The tree shape depends on the dimension,
    /// which is taken from the length of each point.
    PyOctonionNoise,
    "OctonionNoise",
    fgn::OctonionNoise,
    PyOctonionCache,
    "OctonionCache",
    fgn::OctonionCache,
    {
        #[new]
        #[pyo3(signature = (seed, rank=1))]
        fn new(seed: &Bound<'_, PyAny>, rank: i64) -> PyResult<Self> {
            let seed = extract_seed(seed)?;
            if rank_from(rank)? != 1 {
                return Err(PyValueError::new_err(
                    "the Octonion Tree is a rank-one model; rank must be 1",
                ));
            }
            Ok(Self {
                inner: fgn::OctonionNoise::new(seed),
            })
        }

        /// Always 1: the Octonion Tree is a rank-one model.
        #[getter]
        fn rank(&self) -> usize {
            1
        }

        /// A sampler with a different seed.
        fn with_seed(&self, seed: &Bound<'_, PyAny>) -> PyResult<Self> {
            Ok(Self {
                inner: self.inner.with_seed(extract_seed(seed)?),
            })
        }

        fn __repr__(&self) -> String {
            format!("OctonionNoise(seed={})", self.inner.seed())
        }

        fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
            other
                .extract::<PyRef<'_, Self>>()
                .is_ok_and(|o| o.inner == self.inner)
        }

        fn __hash__(&self) -> u64 {
            self.inner.seed()
        }

        fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyAny>, (u64,)) {
            (slf.get_type().into_any(), (slf.get().inner.seed(),))
        }
    }
);

cache_methods!(PyScalarCache);
cache_methods!(PyQuaternionCache);
cache_methods!(PyOctonionCache);

/// Raw Philox4x32-10 block, used by the numerical-contract tests.
#[pyfunction]
fn _philox_block(
    seed: &Bound<'_, PyAny>,
    domain: u8,
    rank: u32,
    axis: u32,
    knot: i64,
) -> PyResult<(u32, u32, u32, u32)> {
    let b = fgn::philox::block(extract_seed(seed)?, domain, rank, axis, knot).map_err(to_py_err)?;
    Ok((b[0], b[1], b[2], b[3]))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("COORDINATE_LIMIT", fgn::COORDINATE_LIMIT)?;
    m.add("MAX_DIMENSION", fgn::MAX_DIMENSION)?;
    m.add("MAX_RANK", fgn::MAX_RANK)?;
    m.add_class::<PyScalarNoise>()?;
    m.add_class::<PyQuaternionNoise>()?;
    m.add_class::<PyOctonionNoise>()?;
    m.add_class::<PyScalarCache>()?;
    m.add_class::<PyQuaternionCache>()?;
    m.add_class::<PyOctonionCache>()?;
    m.add_function(wrap_pyfunction!(_philox_block, m)?)?;
    Ok(())
}
