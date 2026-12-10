"""Shared helpers: unit conversion and the cell decomposition."""

import math


def unit(w):
    return (w >> 11) * 2.0**-53


def sign(w):
    return 1 if w & 1 else -1


def cell(x):
    """Return ``(k, t, low, high, dh, u)`` for one validated coordinate."""
    k = math.floor(x)
    t = x - k
    # Complementary evaluation avoids cancellation near either endpoint.
    u = (k + 1) - x

    def fade(s):
        return s * s * s * (10 + s * (-15 + 6 * s))

    lo, hi = (1 - fade(t), fade(t)) if t <= 0.5 else (fade(u), 1 - fade(u))
    return k, t, lo, hi, 30 * t * t * u * u, u
