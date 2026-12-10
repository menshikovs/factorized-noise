"""Python bindings and the reference versus bit-exact historical v2 outputs."""

import os

import numpy as np
from conftest import bits_to_float, float_to_bits
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise
from fgn_reference import octonion as ref_oct
from fgn_reference import quaternion as ref_q
from fgn_reference import scalar as ref_s

STRICT = os.environ.get("FGN_STRICT_BITS") == "1"
TOL = 1e-12


def _make(model, seed, rank):
    return {
        "scalar": lambda: ScalarNoise(seed, rank),
        "quaternion": lambda: QuaternionNoise(seed, rank),
        "octonion": lambda: OctonionNoise(seed),
    }[model]()


def _same(model, got, want):
    if STRICT and (model != "quaternion" or os.name == "nt"):
        return float_to_bits(got) == float_to_bits(want)
    return abs(got - want) <= TOL


def test_bindings_match_historical_v2(golden):
    for case in golden["cases"]:
        model, seed, rank = case["model"], int(case["seed"], 16), case["rank"]
        point = [bits_to_float(h) for h in case["point"]]
        want_v = bits_to_float(case["value"])
        want_g = [bits_to_float(h) for h in case["gradient"]]
        noise = _make(model, seed, rank)
        value, gradient = noise.value_gradient(point)
        assert _same(model, value, want_v), (model, seed, rank)
        assert _same(model, noise.sample(point), want_v)
        assert all(_same(model, g, w) for g, w in zip(gradient, want_g, strict=True))


def test_batch_matches_historical_v2(golden):
    # group golden scalar cases by (seed, rank, dimension) and evaluate as batches
    groups = {}
    for case in golden["cases"]:
        point = [bits_to_float(h) for h in case["point"]]
        groups.setdefault((case["model"], case["seed"], case["rank"], len(point)), []).append(
            (point, bits_to_float(case["value"]))
        )
    for (model, seed, rank, _dim), items in groups.items():
        noise = _make(model, int(seed, 16), rank)
        pts = np.array([p for p, _ in items])
        got = noise.sample_batch(pts)
        for g, (_, w) in zip(got, items, strict=True):
            assert _same(model, float(g), w)


def test_reference_matches_historical_v2(golden):
    for case in golden["cases"][::7]:  # every 7th case keeps the pure-Python run short
        model, seed, rank = case["model"], int(case["seed"], 16), case["rank"]
        point = [bits_to_float(h) for h in case["point"]]
        if len(point) > 20:
            continue
        want = bits_to_float(case["value"])
        got = {
            "scalar": lambda: ref_s.sample(point, seed, rank),
            "quaternion": lambda: ref_q.sample(point, seed, rank),
            "octonion": lambda: ref_oct.OctonionTree(len(point), seed).value(point),
        }[model]()
        assert abs(got - want) <= 2e-12, (model, seed, rank)


def test_cache_sequences_match_historical_v2(golden):
    for seq in golden["cache_sequences"]:
        model, seed, rank = seq["model"], int(seq["seed"], 16), seq["rank"]
        initial = [bits_to_float(h) for h in seq["initial"]]
        cache = _make(model, seed, rank).create_cache(initial)
        checkpoints = {k: bits_to_float(v) for k, v in seq["checkpoints"]}
        assert _same(model, cache.value, checkpoints[0])
        for step, (axis, h) in enumerate(seq["edits"], start=1):
            cache.update(axis, bits_to_float(h))
            if step in checkpoints:
                assert _same(model, cache.value, checkpoints[step]), (model, step)
