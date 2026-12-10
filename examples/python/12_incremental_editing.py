"""Editing single coordinates of a cached point without full re-evaluation."""

import time

import numpy as np
from factorized_noise import ScalarNoise

noise = ScalarNoise(seed=42, rank=4)
point = np.random.default_rng(42).random(4096) * 4
cache = noise.create_cache(point)
print("initial", cache.value)

cache.update(axis=12, value=0.75)
cache.update(axis=34, value=1.25)
cache.update_many(axes=[0, 1, 0], values=[2.5, -1.5, 3.5])  # applied in order
point[[12, 34, 0, 1]] = [0.75, 1.25, 3.5, -1.5]
print("cache  ", cache.value)
print("fresh  ", noise.sample(point))

edits = 2000
start = time.perf_counter()
for i in range(edits):
    cache.update(i % point.size, 0.001 * i)
cached = (time.perf_counter() - start) / edits
start = time.perf_counter()
for _ in range(20):
    noise.sample(point)
full = (time.perf_counter() - start) / 20
print(
    f"per edit: cache {cached * 1e6:.1f} us (Python call overhead included) vs full evaluation {full * 1e6:.0f} us"
)

cache.rebuild()  # discard accumulated rounding drift explicitly (also done automatically every n edits)
