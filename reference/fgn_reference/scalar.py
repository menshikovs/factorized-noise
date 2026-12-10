"""Scalar FGN reference (sampler v2, normalized mode)."""

import math
from operator import index as _index

from . import philox as _p
from .common import cell, sign


def _endpoints(seed, rank):
    phases = (1, 1j, -1, -1j)

    def endpoints(i, k):
        a = _p.sample_word(seed, _p.SCALAR_MARK, rank, i, k)
        b = _p.sample_word(seed, _p.SCALAR_SIGN, rank, i, k)
        return phases[a & 3], phases[k & 3] * sign(b)

    return endpoints


def _checked_cell(x):
    _p.check_coordinate(x)
    return cell(x)


def _factors(c, i, endpoints):
    k, t, l, h, dh, u = c
    a0, b0 = endpoints(i, k)
    a1, b1 = endpoints(i, k + 1)
    a = l * t * a0 - h * u * a1
    b = l * b0 + h * b1
    da = (l - dh * t) * a0 + (h - dh * u) * a1
    db = dh * (b1 - b0)
    d = math.sqrt(l * l + h * h)
    log_d = dh * (h - l) / (d * d)
    a, b = a / d, b / d
    da, db = da / d - a * log_d, db / d - b * log_d
    return a, b, da, db


def _scale(n, rank):
    return math.sqrt(2 / (n * rank))


def _check(x, seed, rank):
    if not len(x) or rank < 1:
        raise ValueError("positive dimension and rank required")
    _p.check_parameters(seed, len(x), rank)


def sample(x, seed, rank):
    _check(x, seed, rank)
    total = 0
    for r in range(rank):
        endpoints = _endpoints(seed, r)
        p, s = 1, 0
        for i, t in enumerate(x):
            a, b, _, _ = _factors(_checked_cell(t), i, endpoints)
            s, p = s * b + p * a, p * b
        total += s
    return _scale(len(x), rank) * total.real


def value_gradient(x, seed, rank):
    _check(x, seed, rank)
    n = len(x)
    cells = [_checked_cell(t) for t in x]
    gradient = [0.0] * n
    total = 0
    for r in range(rank):
        endpoints = _endpoints(seed, r)
        p, s = 1, 0
        tape = []
        for i, c in enumerate(cells):
            a, b, da, db = _factors(c, i, endpoints)
            tape.append((p, s, a, b, da, db))
            s, p = s * b + p * a, p * b
        total += s.real
        ds, dp = 1, 0
        for i in range(n - 1, -1, -1):
            p, s, a, b, da, db = tape[i]
            gradient[i] += (ds * (s * db + p * da) + dp * p * db).real
            ds, dp = ds * b, ds * a + dp * b
    f = _scale(n, rank)
    return total * f, [g * f for g in gradient]


class ScalarCache:
    """Incremental scalar state; rebuilds after every ``n`` actual edits."""

    def __init__(self, seed, coordinates, rank):
        _check(coordinates, seed, rank)
        self.seed, self.rank = seed, rank
        self.coordinates = list(coordinates)
        for t in self.coordinates:
            _p.check_coordinate(t)
        self.rebase()

    def rebase(self):
        cells = [_checked_cell(t) for t in self.coordinates]
        self.ranks = []
        for r in range(self.rank):
            endpoints = _endpoints(self.seed, r)
            p, t = 1, 0
            for i, c in enumerate(cells):
                a, b, _, _ = _factors(c, i, endpoints)
                p, t = p * b, t + a * b.conjugate()
            p /= abs(p)
            self.ranks.append((p, t, 0j))
        self._edits_since_rebase = 0
        self._cache()

    def _cache(self):
        self.cached = _scale(len(self.coordinates), self.rank) * sum(
            (p * t).real for p, t, _ in self.ranks
        )

    def _update(self, i, new, new_cell):
        if new == self.coordinates[i]:
            return
        old = _checked_cell(self.coordinates[i])
        for r, (p, t, comp) in enumerate(self.ranks):
            endpoints = _endpoints(self.seed, r)
            a0, b0, _, _ = _factors(old, i, endpoints)
            a1, b1, _, _ = _factors(new_cell, i, endpoints)
            p = p * b0.conjugate() * b1
            p /= abs(p)
            for diff in (-a0 * b0.conjugate(), a1 * b1.conjugate()):
                y = diff - comp
                nxt = t + y
                comp = (nxt - t) - y
                t = nxt
            self.ranks[r] = p, t, comp
        self.coordinates[i] = new
        self._edits_since_rebase += 1
        if self._edits_since_rebase == len(self.coordinates):
            self.rebase()

    def _validate(self, i, new):
        if not 0 <= i < len(self.coordinates):
            raise IndexError("coordinate index out of bounds")
        return _checked_cell(new)

    def update_coordinate(self, index, new_value):
        index = _index(index)
        self._update(index, new_value, self._validate(index, new_value))
        self._cache()

    def update_coordinates(self, changes):
        changes = [(_index(i), x) for i, x in changes]
        validated = [(i, x, self._validate(i, x)) for i, x in changes]
        for i, x, c in validated:
            self._update(i, x, c)
        self._cache()

    def value(self):
        return self.cached
