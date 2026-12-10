"""Octonion Tree FGN reference (sampler v2, rank one)."""

import math
from operator import index

from . import philox as _p
from .common import cell

_ZERO = (0.0,) * 8
_REAL = (1.0,) + (0.0,) * 7


def _quaternion_product(a, b):
    w, x, y, z = a
    s, u, v, t = b
    return (
        w * s - x * u - y * v - z * t,
        w * u + x * s + y * t - z * v,
        w * v - x * t + y * s + z * u,
        w * t + x * v - y * u + z * s,
    )


def _qconj(q):
    w, x, y, z = q
    return w, -x, -y, -z


def combine(left, right):
    """Cayley-Dickson octonion product in the basis (1, i, j, k, l, il, jl, kl)."""
    a, b = left[:4], left[4:]
    c, d = right[:4], right[4:]
    ac = _quaternion_product(a, c)
    db = _quaternion_product(_qconj(d), b)
    da = _quaternion_product(d, a)
    bc = _quaternion_product(b, _qconj(c))
    return tuple(x - y for x, y in zip(ac, db)) + tuple(x + y for x, y in zip(da, bc))


def _linear(a, x, b, y):
    return tuple(a * u + b * v for u, v in zip(x, y))


def _add(x, y):
    return tuple(a + b for a, b in zip(x, y))


def _conjugate(x):
    return (x[0],) + tuple(-a for a in x[1:])


def _join(left, right):
    p, s = left
    q, t = right
    return combine(p, q), _add(combine(s, q), combine(p, t))


def _pullback(left, right, upstream):
    p, s = map(_conjugate, left)
    q, t = map(_conjugate, right)
    u, v = upstream
    return (
        (_add(combine(u, q), combine(v, t)), combine(v, q)),
        (_add(combine(p, u), combine(s, v)), combine(p, v)),
    )


class OctonionTree:
    """A real-valued field with eight-component states."""

    def __init__(self, n, seed=0):
        self.n = index(n)
        if self.n < 1:
            raise ValueError("positive dimension required")
        seed = index(seed)
        _p.check_parameters(seed, self.n)
        self.seed = seed
        self.readout_scale = math.sqrt(8 / self.n)

    def node(self, axis, k):
        signs = _p.sample_word(self.seed, _p.OCTONION_SIGN, 0, axis, k)
        bits = _p.sample_word(self.seed, _p.OCTONION_MARK, 0, axis, k)
        p = tuple(0.5 if signs & (1 << a) else -0.5 for a in range(4))
        mark = [0.0] * 8
        mark[bits & 7] = 1.0 if bits & 8 else -1.0
        return ((_ZERO[:4] + p) if k & 1 else (p + _ZERO[:4])), tuple(mark)

    def _leaf(self, i, x):
        _p.check_coordinate(x)
        k, t, l, h, dh, u = cell(x)
        b0, a0 = self.node(i, k)
        b1, a1 = self.node(i, k + 1)
        norm_sq = l * l + h * h
        inv = 1 / math.sqrt(norm_sq)
        log_derivative = dh * (h - l) / norm_sq
        p = _linear(l * inv, b0, h * inv, b1)
        s = _linear(l * t * inv, a0, -h * u * inv, a1)
        dp = _linear(1.0, _linear(-dh * inv, b0, dh * inv, b1), -log_derivative, p)
        ds = _linear(
            1.0, _linear((l - dh * t) * inv, a0, (h - dh * u) * inv, a1), -log_derivative, s
        )
        return (p, s), (dp, ds)

    def _check_dimension(self, x):
        if len(x) != self.n:
            raise ValueError("coordinate count must match the field dimension")

    def _build(self, x, lo, hi, slot, states=None, derivatives=None):
        if hi - lo == 1:
            state, tangent = self._leaf(lo, x[lo])
            if derivatives is not None:
                derivatives[lo] = tangent
        else:
            mid = (lo + hi) // 2
            state = _join(
                self._build(x, lo, mid, 2 * slot, states, derivatives),
                self._build(x, mid, hi, 2 * slot + 1, states, derivatives),
            )
        if states is not None:
            states[slot] = state
        return state

    def _read(self, state):
        return self.readout_scale * state[1][0]

    def value(self, x):
        self._check_dimension(x)
        return self._read(self._build(x, 0, self.n, 1))

    def value_gradient(self, x):
        self._check_dimension(x)
        states, derivatives, gradient = {}, [None] * self.n, [0.0] * self.n
        root = self._build(x, 0, self.n, 1, states, derivatives)

        def reverse(lo, hi, slot, upstream):
            if hi - lo == 1:
                gradient[lo] = self.readout_scale * sum(
                    a * b
                    for primal, dual in zip(derivatives[lo], upstream)
                    for a, b in zip(primal, dual)
                )
                return
            mid = (lo + hi) // 2
            left, right = _pullback(states[2 * slot], states[2 * slot + 1], upstream)
            reverse(lo, mid, 2 * slot, left)
            reverse(mid, hi, 2 * slot + 1, right)

        reverse(0, self.n, 1, (_ZERO, _REAL))
        return self._read(root), gradient

    def cache(self, x):
        self._check_dimension(x)
        return OctonionCacheRef(self, x)


class OctonionCacheRef:
    """Store every node and update only the path from the changed leaf."""

    def __init__(self, field, x):
        self._field = field
        field._check_dimension(x)
        self._states = {}
        field._build(x, 0, field.n, 1, self._states)

    def value(self):
        return self._field._read(self._states[1])

    def update(self, axis, coordinate):
        axis = index(axis)
        if not 0 <= axis < self._field.n:
            raise IndexError("coordinate index is out of range")
        state, _ = self._field._leaf(axis, coordinate)
        lo, hi, slot = 0, self._field.n, 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if axis < mid:
                hi, slot = mid, 2 * slot
            else:
                lo, slot = mid, 2 * slot + 1
        self._states[slot] = state
        while slot > 1:
            slot //= 2
            self._states[slot] = _join(self._states[2 * slot], self._states[2 * slot + 1])
        return self.value()
