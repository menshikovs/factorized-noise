"""Rust-backed package versus the independent pure-Python reference implementation."""

import math

import numpy as np
import pytest
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise
from fgn_reference import octonion as ref_oct
from fgn_reference import quaternion as ref_q
from fgn_reference import scalar as ref_s

TOL = 2e-12
SEEDS = [0, 7, 0xFE1245DBCADE7801, 2**64 - 1]


def _points(seed, dims=(1, 2, 3, 5, 8, 17, 40)):
    rng = np.random.default_rng(seed)
    for n in dims:
        yield (rng.random(n) * 12 - 6).tolist()
        yield (rng.random(n) * 4000 - 2000).tolist()


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rank", [1, 3])
def test_scalar_matches_reference(seed, rank):
    noise = ScalarNoise(seed, rank)
    for p in _points(seed % 1000):
        value, gradient = noise.value_gradient(p)
        rv, rg = ref_s.value_gradient(p, seed, rank)
        assert abs(value - rv) < TOL
        assert np.max(np.abs(gradient - np.array(rg))) < TOL
        assert abs(noise.sample(p) - ref_s.sample(p, seed, rank)) < TOL


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("rank", [1, 2])
def test_quaternion_matches_reference(seed, rank):
    noise = QuaternionNoise(seed, rank)
    for p in _points(seed % 1000, dims=(1, 3, 8, 17)):
        value, gradient = noise.value_gradient(p)
        rv, rg = ref_q.value_gradient(p, seed, rank)
        assert abs(value - rv) < TOL
        assert np.max(np.abs(gradient - np.array(rg))) < TOL
        assert abs(noise.sample(p) - ref_q.sample(p, seed, rank)) < TOL


@pytest.mark.parametrize("seed", SEEDS)
def test_octonion_matches_reference(seed):
    noise = OctonionNoise(seed)
    for p in _points(seed % 1000):
        value, gradient = noise.value_gradient(p)
        rv, rg = ref_oct.OctonionTree(len(p), seed).value_gradient(p)
        assert abs(value - rv) < TOL
        assert np.max(np.abs(gradient - np.array(rg))) < TOL
        assert abs(noise.sample(p) - ref_oct.OctonionTree(len(p), seed).value(p)) < TOL


def test_lattice_nodes_are_zero_in_both():
    for p in ([0.0, 0.0, 0.0], [1.0, -2.0, 3.0, 4.0]):
        assert ScalarNoise(5, 3).sample(p) == 0.0 == ref_s.sample(p, 5, 3)
        assert QuaternionNoise(5, 2).sample(p) == 0.0
        assert OctonionNoise(5).sample(p) == 0.0


def test_caches_match_reference_caches_over_edit_sequences():
    rng = np.random.default_rng(3)
    for n, rank in [(3, 2), (11, 3), (32, 1)]:
        x = (rng.random(n) * 8 - 4).tolist()
        seed = 99
        s, q, o = (
            ScalarNoise(seed, rank).create_cache(x),
            QuaternionNoise(seed, rank).create_cache(x),
            OctonionNoise(seed).create_cache(x),
        )
        rs, rq = ref_s.ScalarCache(seed, x, rank), ref_q.QuaternionCache(x, seed, rank)
        ro = ref_oct.OctonionTree(n, seed).cache(x)
        for _ in range(300):
            axis = int(rng.integers(n))
            v = float(rng.random() * 20 - 10)
            for c in (s, q, o):
                c.update(axis, v)
            rs.update_coordinate(axis, v)
            rq.update_coordinate(axis, v)
            ro.update(axis, v)
        assert abs(s.value - rs.value()) < 1e-11
        assert abs(q.value - rq.value()) < 1e-11
        assert abs(o.value - ro.value()) < 1e-11


def test_reference_scalar_cache_matches_cache_rebase_rule():
    seed, rank, x = 21, 3, [-1.25, 2.25, -0.5]
    cache = ScalarNoise(seed, rank).create_cache(x)
    ref = ref_s.ScalarCache(seed, x, rank)
    cache.update(1, 2.25)
    ref.update_coordinate(1, 2.25)
    cache.update(0, -1.0625)
    ref.update_coordinate(0, -1.0625)
    cache.update_many([0, 1, 0], [-1.0625, 2.75, -1.375])
    ref.update_coordinates([(0, -1.0625), (1, 2.75), (0, -1.375)])
    fresh = ScalarNoise(seed, rank).create_cache([-1.375, 2.75, -0.5])
    assert cache.value == fresh.value
    assert math.isclose(cache.value, ref.value(), abs_tol=1e-13)


def test_reference_rejects_invalid_input_like_the_package():
    with pytest.raises(ValueError):
        ref_s.sample([math.nan], 0, 1)
    with pytest.raises(ValueError):
        ref_s.sample([2.0**40 + 4096], 0, 1)
    with pytest.raises(ValueError):
        ref_s.sample([0.5], -1, 1)
