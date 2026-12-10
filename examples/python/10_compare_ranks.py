"""How the rank changes the sample distribution (not a quality claim; see the documentation)."""

import numpy as np
from factorized_noise import ScalarNoise

rng = np.random.default_rng(0)
points = rng.random((5000, 8)) * 6 - 3
print("rank   mean     std      max|v|")
for rank in (1, 2, 4, 8, 16, 32):
    v = ScalarNoise(seed=2024, rank=rank).sample_batch(points)
    print(f"{rank:>4}  {v.mean():+.4f}  {v.std():.4f}  {np.abs(v).max():.4f}")
