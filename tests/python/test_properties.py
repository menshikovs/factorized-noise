"""Hypothesis property tests for the Python API."""

import numpy as np
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

coord = st.floats(min_value=-30, max_value=30, allow_nan=False, allow_infinity=False)
points = st.lists(coord, min_size=1, max_size=24)
seeds = st.integers(min_value=0, max_value=2**64 - 1)
settings.register_profile(
    "ci", max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("ci")


@given(seeds, st.integers(1, 6), points)
def test_scalar_reproducible_and_finite(seed, rank, p):
    a = ScalarNoise(seed, rank).sample(p)
    assert a == ScalarNoise(seed, rank).sample(p) and np.isfinite(a)
    assert np.isfinite(QuaternionNoise(seed, rank).sample(p))
    assert np.isfinite(OctonionNoise(seed).sample(p))


@given(seeds, points, st.lists(st.tuples(st.integers(0, 23), coord), min_size=1, max_size=30))
def test_cache_tracks_fresh_sample(seed, p, edits):
    for noise, tol in (
        (ScalarNoise(seed, 2), 1e-10),
        (QuaternionNoise(seed, 2), 1e-10),
        (OctonionNoise(seed), 1e-10),
    ):
        x = list(p)
        cache = noise.create_cache(x)
        for axis, v in edits:
            axis %= len(x)
            x[axis] = v
            cache.update(axis, v)
        assert abs(cache.value - noise.sample(x)) < tol


@given(seeds, st.integers(1, 9), st.lists(coord, min_size=1, max_size=120))
def test_batch_equals_pointwise(seed, dim, flat):
    count = len(flat) // dim
    if count == 0:
        return
    pts = np.array(flat[: count * dim]).reshape(count, dim)
    noise = ScalarNoise(seed, 2)
    got = noise.sample_batch(pts)
    for i in range(count):
        assert got[i] == noise.sample(pts[i])
    v, g = noise.value_gradient_batch(pts)
    assert (v == got).all() and g.shape == pts.shape


@given(seeds, st.lists(st.integers(-1000, 1000), min_size=1, max_size=20))
def test_zero_on_integer_lattice(seed, nodes):
    p = [float(k) for k in nodes]
    assert ScalarNoise(seed, 3).sample(p) == 0.0
    assert QuaternionNoise(seed, 2).sample(p) == 0.0
    assert OctonionNoise(seed).sample(p) == 0.0
