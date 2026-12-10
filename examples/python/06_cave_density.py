"""A 3-D cave density volume (negative = empty space), evaluated in bounded-memory blocks."""

import numpy as np
from _common import output_dir, size
from factorized_noise import ScalarNoise
from factorized_noise.procedural import volume3d

noise = ScalarNoise(seed=20261130, rank=2)
n = size(96, 24)
density = volume3d(noise, n, n, n, scale=0.045, octaves=4, dtype=np.float32, block_bytes=8 * 2**20)
caves = density < -0.15
print(f"volume {density.shape} {density.dtype}; {caves.mean():.1%} of voxels are open space")
np.save(output_dir() / "cave_density.npy", density)
