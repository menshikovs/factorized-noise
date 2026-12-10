"""Quaternion FGN reference (sampler v2) with its segment tree."""

import math
from functools import partial
from operator import index as _index

from . import philox as _p
from .common import cell, unit


def quat_mul(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    )


def quat_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])


def quat_conj(a):
    return (a[0], -a[1], -a[2], -a[3])


def hopf_s3(w0, w1, w2):
    """Map three u64 words to a unit vector of S^3 in Hopf coordinates."""
    u0 = unit(w0)
    r1 = math.sqrt(u0)
    r2 = math.sqrt(1.0 - u0)
    t1 = math.tau * unit(w1)
    t2 = math.tau * unit(w2)
    return (r1 * math.cos(t1), r1 * math.sin(t1), r2 * math.cos(t2), r2 * math.sin(t2))


def _interpolate(xi, a_end, phase_word, mixer, need_deriv):
    k, t, lo, hi, dh, u = cell(xi)
    norm2 = lo * lo + hi * hi
    inv_d = 1.0 / math.sqrt(norm2)
    log_d = dh * (hi - lo) / norm2 if need_deriv else 0.0

    def b_end(kv):
        ang = math.tau * unit(phase_word(kv))
        c, s = math.cos(ang), math.sin(ang)
        return (c, s, 0.0, 0.0) if (kv & 1) == 0 else (0.0, 0.0, c, s)

    a0, a1 = a_end(k), a_end(k + 1)
    b0, b1 = b_end(k), b_end(k + 1)
    wt0, wt1 = lo * t * inv_d, -hi * u * inv_d
    wb0, wb1 = lo * inv_d, hi * inv_d
    aq = tuple(wt0 * a0[c] + wt1 * a1[c] for c in range(4))
    bq = tuple(wb0 * b0[c] + wb1 * b1[c] for c in range(4))
    a_out = quat_mul(aq, mixer)
    b_out = quat_mul(bq, mixer)
    if not need_deriv:
        z = (0.0, 0.0, 0.0, 0.0)
        return a_out, b_out, z, z
    da_raw = tuple(
        ((lo - dh * t) * a0[c] + (hi - dh * u) * a1[c]) * inv_d - aq[c] * log_d for c in range(4)
    )
    db_raw = tuple(dh * (b1[c] - b0[c]) * inv_d - bq[c] * log_d for c in range(4))
    return a_out, b_out, quat_mul(da_raw, mixer), quat_mul(db_raw, mixer)


def _factors(xi, i, need_deriv, *, seed, rank):
    def hopf(domain, k):
        w0, w1 = _p.sample_words(seed, domain, rank, i, k)
        w2 = _p.sample_word(seed, domain + _p.QFGN_HOPF_EXTRA_DOMAIN, rank, i, k)
        return hopf_s3(w0, w1, w2)

    return _interpolate(
        xi,
        partial(hopf, _p.QFGN_MARK),
        lambda k: _p.sample_word(seed, _p.QFGN_PHASE, rank, i, k),
        hopf(_p.QFGN_MIXER, 0),
        need_deriv,
    )


def _combine(left, right):
    """``(P1, S1) * (P2, S2) = (P1 P2, S1 P2 + P1 S2)``."""
    p1, s1 = left
    p2, s2 = right
    return quat_mul(p1, p2), quat_add(quat_mul(s1, p2), quat_mul(p1, s2))


def _check(x, seed, rank):
    if not len(x) or rank < 1:
        raise ValueError("positive dimension and rank required")
    _p.check_parameters(seed, len(x), rank)
    for coordinate in x:
        _p.check_coordinate(coordinate)


def sample(x, seed, rank=1):
    _check(x, seed, rank)
    total = 0.0
    ident = ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    for r in range(rank):
        local = partial(_factors, seed=seed, rank=r)
        state = ident
        for i, xi in enumerate(x):
            a, b, _, _ = local(xi, i, False)
            state = _combine(state, (b, a))
        total += state[1][0]
    return total * (2.0 / math.sqrt(len(x) * rank))


def value_gradient(x, seed, rank=1):
    _check(x, seed, rank)
    n = len(x)
    grad = [0.0] * n
    total = 0.0
    for r in range(rank):
        local = partial(_factors, seed=seed, rank=r)
        p = (1.0, 0.0, 0.0, 0.0)
        s = (0.0, 0.0, 0.0, 0.0)
        tape = []
        for i, xi in enumerate(x):
            a, b, da, db = local(xi, i, True)
            tape.append((p, s, a, b, da, db))
            s = quat_add(quat_mul(s, b), quat_mul(p, a))
            p = quat_mul(p, b)
        total += s[0]
        adj_s = (1.0, 0.0, 0.0, 0.0)
        adj_p = (0.0, 0.0, 0.0, 0.0)
        for i in range(n - 1, -1, -1):
            p_i, s_i, a_i, b_i, da_i, db_i = tape[i]
            ds_local = quat_add(quat_mul(s_i, db_i), quat_mul(p_i, da_i))
            dp_local = quat_mul(p_i, db_i)
            grad[i] += sum(adj_s[c] * ds_local[c] for c in range(4)) + sum(
                adj_p[c] * dp_local[c] for c in range(4)
            )
            cb, ca = quat_conj(b_i), quat_conj(a_i)
            adj_s, adj_p = (
                quat_mul(adj_s, cb),
                quat_add(quat_mul(adj_s, ca), quat_mul(adj_p, cb)),
            )
    factor = 2.0 / math.sqrt(n * rank)
    return total * factor, [g * factor for g in grad]


class QuaternionCache:
    """Segment-tree cache with drift-free coordinate replacement."""

    def __init__(self, coordinates, seed, rank=1):
        _check(coordinates, seed, rank)
        self.x = [float(v) for v in coordinates]
        self.n = len(self.x)
        self.seed, self.rank = seed, rank
        size = 1
        while size < self.n:
            size <<= 1
        self.size = size
        ident = ((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
        self._local = [partial(_factors, seed=seed, rank=r) for r in range(rank)]
        self.trees = [[ident] * (2 * size) for _ in range(rank)]
        for r, local in enumerate(self._local):
            tr = self.trees[r]
            for i, xi in enumerate(self.x):
                a, b, _, _ = local(xi, i, False)
                tr[size + i] = (b, a)
            for node in range(size - 1, 0, -1):
                tr[node] = _combine(tr[2 * node], tr[2 * node + 1])

    def update_coordinate(self, index, new_value):
        index = _index(index)
        if not 0 <= index < self.n:
            raise IndexError("coordinate index out of bounds")
        _p.check_coordinate(new_value)
        self.x[index] = float(new_value)
        for r, local in enumerate(self._local):
            tr = self.trees[r]
            a, b, _, _ = local(self.x[index], index, False)
            node = self.size + index
            tr[node] = (b, a)
            node >>= 1
            while node > 0:
                tr[node] = _combine(tr[2 * node], tr[2 * node + 1])
                node >>= 1

    def value(self):
        total = sum(tr[1][1][0] for tr in self.trees)
        return total * (2.0 / math.sqrt(self.n * self.rank))
