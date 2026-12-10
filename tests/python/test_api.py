"""Public Python API: constructors, input types, dtypes, layouts, errors, pickling."""

import math
import pickle

import factorized_noise as fn
import numpy as np
import pytest
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise

CLASSES = [ScalarNoise, QuaternionNoise, OctonionNoise]
POINT = [0.137, 0.271, 0.419]


def test_version_and_constants():
    assert fn.__version__ == "0.1.0"
    assert fn.COORDINATE_LIMIT == 2.0**40
    assert fn.MAX_DIMENSION == 65536 == fn.MAX_RANK
    assert set(fn.__all__) >= {"ScalarNoise", "QuaternionNoise", "OctonionNoise", "__version__"}


def test_spec_examples():
    noise = ScalarNoise(seed=42, rank=4)
    value = noise.sample([0.137, 0.271, 0.419])
    value2, gradient = noise.value_gradient([0.137, 0.271, 0.419])
    assert value == value2
    assert isinstance(value, float) and gradient.dtype == np.float64 and gradient.shape == (3,)
    points = np.random.default_rng(42).random((10000, 128))
    values = noise.sample_batch(points)
    values2, gradients = noise.value_gradient_batch(points)
    assert values.shape == (10000,) and gradients.shape == (10000, 128)
    np.testing.assert_array_equal(values, values2)
    cache = noise.create_cache(points[0])
    cache.update(axis=12, value=0.75)
    cache.update(axis=34, value=1.25)
    edited = points[0].copy()
    edited[12], edited[34] = 0.75, 1.25
    assert abs(cache.value - noise.sample(edited)) < 1e-12


@pytest.mark.parametrize("cls", CLASSES)
def test_constructor_validation(cls):
    cls(0)
    cls(2**64 - 1)
    for bad_seed in (-1, 2**64, 10**30):
        with pytest.raises(ValueError, match="seed"):
            cls(bad_seed)
    for bad_seed in ("a", 1.5, None):
        with pytest.raises(TypeError):
            cls(bad_seed)


@pytest.mark.parametrize("cls", [ScalarNoise, QuaternionNoise])
def test_rank_validation(cls):
    assert cls(1).rank == 1 and cls(5, rank=7).rank == 7 and cls(5, 65536).rank == 65536
    for bad in (0, -1, 65537):
        with pytest.raises(ValueError, match="rank"):
            cls(1, bad)
    with pytest.raises(TypeError):
        cls(1, 2.5)


def test_octonion_is_rank_one():
    assert OctonionNoise(3).rank == 1
    assert OctonionNoise(3, rank=1).rank == 1
    with pytest.raises(ValueError, match="rank-one"):
        OctonionNoise(3, rank=2)


@pytest.mark.parametrize("cls", CLASSES)
def test_identity_and_pickling(cls):
    a = cls(11) if cls is OctonionNoise else cls(11, 3)
    assert a == pickle.loads(pickle.dumps(a))
    assert pickle.loads(pickle.dumps(a)).sample(POINT) == a.sample(POINT)
    assert a != a.with_seed(12) and a.with_seed(11) == a and a.with_seed(12).seed == 12
    assert hash(a) == hash(a.with_seed(11))
    assert cls.__name__ in repr(a) and "seed=11" in repr(a)
    assert a != "x"
    assert a.__class__.__module__ == "factorized_noise"


def test_input_types_agree():
    noise = ScalarNoise(5, 2)
    want = noise.sample(POINT)
    assert noise.sample(tuple(POINT)) == want
    assert noise.sample(np.array(POINT)) == want
    assert noise.sample(np.array(POINT, dtype=">f8")) == want  # non-native byte order
    assert noise.sample(range(3)) == noise.sample([0, 1, 2]) == 0.0  # lattice node
    # float32 is converted exactly (no hidden loss): equals the float64 of the same numbers
    p32 = np.array(POINT, dtype=np.float32)
    assert noise.sample(p32) == noise.sample(p32.astype(np.float64))
    assert noise.sample(np.array([1, 2, 3], dtype=np.int32)) == 0.0
    assert noise.sample(np.array([3, 1, 2], dtype=np.uint8)) == 0.0
    assert noise.sample([np.float64(0.5), np.float32(0.25), 3]) == noise.sample([0.5, 0.25, 3.0])
    arr = np.arange(12.0).reshape(3, 4) * 0.137
    assert noise.sample(arr[1]) == noise.sample(list(arr[1]))
    assert noise.sample(arr[:, 2]) == noise.sample(list(arr[:, 2]))  # non-contiguous view
    ro = np.array(POINT)
    ro.setflags(write=False)
    assert noise.sample(ro) == want


def test_float64_is_not_silently_downcast():
    noise = ScalarNoise(1, 1)
    base = 0.123456789012345678
    delta = 1e-10  # far below float32 resolution (about 7e-9 near 0.12)
    assert np.float32(base) == np.float32(base + delta)
    a = noise.sample([base, 0.5])
    b = noise.sample([base + delta, 0.5])
    assert a != b and abs(a - b) > 1e-12  # full float64 precision is used


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1 + 2j, 0.5]),
        np.array([0.5, None], dtype=object),
        np.array(["a", "b"]),
        np.array([True, False]),
        pytest.param(
            np.zeros(2, dtype=np.longdouble),
            marks=pytest.mark.skipif(
                np.dtype(np.longdouble).itemsize <= 8,
                reason="longdouble is float64 on this platform",
            ),
        ),
    ],
)
def test_unsupported_dtypes_are_typeerrors(bad):
    with pytest.raises(TypeError):
        ScalarNoise(1, 1).sample(bad)


@pytest.mark.parametrize("cls", CLASSES)
def test_invalid_points(cls):
    noise = cls(3)
    for bad in (
        [],
        [math.nan],
        [0.1, math.inf],
        [-math.inf],
        [2.0**40 + 4096],
        [-(2.0**41)],
        [1e300],
        np.array([]),
        np.array([0.5, np.nan]),
    ):
        with pytest.raises(ValueError):
            noise.sample(bad)
        with pytest.raises(ValueError):
            noise.value_gradient(bad)
    with pytest.raises(ValueError, match="65536"):
        noise.sample([0.5] * 65537)
    for bad in ("abc", b"abc", 1.5, None, [[1.0, 2.0]], [object()], ["a"]):
        with pytest.raises((TypeError, ValueError)):
            noise.sample(bad)
    with pytest.raises(ValueError, match="one-dimensional"):
        noise.sample(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        noise.sample([10**400])
    # the limits themselves are admitted
    assert math.isfinite(noise.sample([2.0**40, -(2.0**40), 0.5]))
    assert math.isfinite(noise.sample([0.5] * 65536))


@pytest.mark.parametrize("cls", CLASSES)
def test_value_gradient_consistency(cls):
    noise = cls(8)
    p = np.linspace(-2, 3, 9)
    value, gradient = noise.value_gradient(p)
    assert value == noise.sample(p)
    np.testing.assert_array_equal(gradient, noise.gradient(p))
    assert gradient.shape == p.shape
    h = 1e-6
    for i in range(len(p)):
        lo, hi = p.copy(), p.copy()
        lo[i] -= h
        hi[i] += h
        assert abs(gradient[i] - (noise.sample(hi) - noise.sample(lo)) / (2 * h)) < 5e-8


@pytest.mark.parametrize("cls", CLASSES)
def test_batch_equals_pointwise_and_is_thread_independent(cls):
    noise = cls(9)
    rng = np.random.default_rng(1)
    pts = rng.random((300, 11)) * 8 - 4
    values = noise.sample_batch(pts, threads=1)
    vals2, grads = noise.value_gradient_batch(pts, threads=1)
    np.testing.assert_array_equal(values, vals2)
    for i in (0, 1, 150, 299):
        v, g = noise.value_gradient(pts[i])
        assert v == values[i]
        np.testing.assert_array_equal(g, grads[i])
    for threads in (None, 2, 3, 8):
        np.testing.assert_array_equal(noise.sample_batch(pts, threads=threads), values)
        v, g = noise.value_gradient_batch(pts, threads=threads)
        np.testing.assert_array_equal(v, values)
        np.testing.assert_array_equal(g, grads)


def test_batch_layout_exactness():
    noise = ScalarNoise(4, 2)
    base = np.random.default_rng(5).random((40, 6)) * 8 - 4
    want = noise.sample_batch(base)
    for view in (
        np.asfortranarray(base),
        np.repeat(base, 2, axis=0)[::2],
        base.T.copy().T,
        np.repeat(base, 3, axis=1)[:, ::3],
        base.tolist(),
    ):
        np.testing.assert_array_equal(noise.sample_batch(view), want)
    a = np.zeros((6, 40))
    a[:] = base.T
    np.testing.assert_array_equal(noise.sample_batch(a.T), want)  # transposed view, F-contiguous
    ints = np.arange(12, dtype=np.int64).reshape(4, 3)
    np.testing.assert_array_equal(noise.sample_batch(ints), noise.sample_batch(ints.astype(float)))
    np.testing.assert_array_equal(noise.sample_batch(base[:5].astype(">f8")), want[:5])
    assert noise.sample_batch(base[:0]).shape == (0,)
    v, g = noise.value_gradient_batch(base[:0])
    assert v.shape == (0,) and g.shape == (0, 6)


def test_batch_errors():
    noise = ScalarNoise(1, 1)
    with pytest.raises(ValueError, match="two-dimensional"):
        noise.sample_batch([0.1, 0.2])
    with pytest.raises(ValueError, match="two-dimensional"):
        noise.sample_batch(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        noise.sample_batch(np.zeros((3, 0)))
    bad = np.full((5, 3), 0.5)
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="point 3"):
        noise.sample_batch(bad)
    with pytest.raises(ValueError, match="point 3"):
        noise.value_gradient_batch(bad)
    with pytest.raises(ValueError, match="threads"):
        noise.sample_batch(np.zeros((2, 2)), threads=0)
    with pytest.raises(TypeError):
        noise.sample_batch(np.zeros((2, 2), dtype=complex))
    with pytest.raises(ValueError):
        noise.sample_batch([[1, 2], [3]])  # ragged
    with pytest.raises(ValueError):
        noise.sample_batch(np.full((2, 2), 2.0**41))
    with pytest.raises(TypeError):
        noise.sample_batch(np.zeros((2, 2)), 4)  # threads is keyword-only


def test_inputs_are_never_mutated():
    noise = ScalarNoise(1, 2)
    pts = np.random.default_rng(0).random((50, 4))
    copy = pts.copy()
    noise.sample_batch(pts)
    noise.value_gradient_batch(pts)
    noise.create_cache(pts[0])
    np.testing.assert_array_equal(pts, copy)


def test_gil_is_released_during_batches():
    import threading
    import time

    noise = ScalarNoise(1, 8)
    pts = np.random.default_rng(0).random((60000, 64))
    ticks = []
    stop = threading.Event()

    def ticker():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.001)

    t = threading.Thread(target=ticker)
    t.start()
    start = time.perf_counter()
    noise.sample_batch(pts, threads=1)
    elapsed = time.perf_counter() - start
    stop.set()
    t.join()
    # A GIL-holding call longer than 50 ms would starve the ticker completely (0-1 ticks). The
    # sleep granularity is OS dependent (about 15.6 ms on Windows, so ~64-97 ticks/s instead of 1000),
    # hence the threshold of 20 ticks per second, which is still far above the starved case.
    assert elapsed > 0.05, "batch too fast to observe"
    assert len(ticks) > elapsed * 20


@pytest.mark.parametrize("cls", CLASSES)
def test_cache_api(cls):
    noise = cls(6)
    x = np.linspace(-1.2, 2.3, 10)
    cache = noise.create_cache(x)
    assert cache.dimension == 10 and cache.seed == 6 and cache.rank == noise.rank
    assert cache.nbytes > 0 and "Cache" in repr(cache)
    np.testing.assert_array_equal(cache.point, x)
    assert cache.value == pytest.approx(noise.sample(x), abs=1e-13)
    cache.update(axis=3, value=4.25)
    x[3] = 4.25
    assert cache.value == pytest.approx(noise.sample(x), abs=1e-12)
    cache.update_many(axes=[0, 9, 0], values=[1.5, -2.5, 2.5])
    x[[0, 9]] = [2.5, -2.5]
    assert cache.value == pytest.approx(noise.sample(x), abs=1e-12)
    cache.update_many(np.array([1, 2]), np.array([0.1, 0.2]))
    x[[1, 2]] = [0.1, 0.2]
    np.testing.assert_array_equal(cache.point, x)
    cache.update_many([], [])
    cache.update(np.int64(4), np.float32(0.5))
    x[4] = 0.5
    p = cache.point
    p[0] = 123.0  # returned point is a copy
    np.testing.assert_array_equal(cache.point, x)
    cache.rebuild()
    assert cache.value == pytest.approx(noise.sample(x), abs=1e-12)
    y = x + 1.5
    cache.reset(y)
    assert cache.value == pytest.approx(noise.sample(y), abs=1e-13)


@pytest.mark.parametrize("cls", CLASSES)
def test_cache_errors_leave_state_unchanged(cls):
    noise = cls(6)
    cache = noise.create_cache([0.25, -0.75, 1.5])
    before = cache.value
    point = cache.point
    with pytest.raises(IndexError):
        cache.update(3, 0.0)
    with pytest.raises(IndexError, match="negative"):
        cache.update(-1, 0.0)
    with pytest.raises(IndexError):
        cache.update(10**30, 0.0)
    with pytest.raises(ValueError):
        cache.update(0, math.nan)
    with pytest.raises(ValueError):
        cache.update(0, 2.0**41)
    with pytest.raises(TypeError):
        cache.update(0.5, 1.0)
    with pytest.raises(TypeError):
        cache.update("a", 1.0)
    with pytest.raises(ValueError, match="same length"):
        cache.update_many([0, 1], [1.0])
    with pytest.raises(ValueError):
        cache.update_many([0, 1], [0.5, math.inf])
    with pytest.raises(IndexError):
        cache.update_many([0, 7], [0.5, 0.5])
    with pytest.raises(TypeError):
        cache.update_many([0.5], [0.5])
    with pytest.raises(ValueError):
        cache.reset([1.0, 2.0])
    with pytest.raises(ValueError):
        cache.reset([1.0, math.nan, 2.0])
    assert cache.value == before
    np.testing.assert_array_equal(cache.point, point)
    for bad in ([], [math.nan]):
        with pytest.raises(ValueError):
            noise.create_cache(bad)


def test_documented_ranks_scale_the_value_spread():
    pts = np.random.default_rng(0).random((4000, 8)) * 8 - 4
    stds = [ScalarNoise(1, r).sample_batch(pts).std() for r in (1, 4, 16)]
    assert all(0.2 < s < 2.0 for s in stds)


def test_typing_marker_and_stubs_present():
    from importlib import resources

    root = resources.files("factorized_noise")
    assert (root / "py.typed").is_file()
    assert (root / "_native.pyi").is_file()
    assert ScalarNoise.__doc__ and "rank" in ScalarNoise.__doc__
    assert ScalarNoise.sample.__doc__
