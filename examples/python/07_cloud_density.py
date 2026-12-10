"""A cloud density volume with a spherical envelope, plus a column-integrated shadow image."""

import numpy as np
from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import volume3d

noise = ScalarNoise(seed=7, rank=2)
n = size(96, 24)
raw = volume3d(
    noise, n, n, n, scale=0.03, octaves=4, gain=0.55, mode="turbulence", dtype=np.float32
)
z, y, x = np.meshgrid(*(np.linspace(-1, 1, n),) * 3, indexing="ij")
envelope = np.clip(1.0 - (x * x + y * y + z * z), 0.0, None)
density = np.clip(envelope * (raw - raw.mean() + 0.35), 0.0, None)
shadow = np.exp(-3.0 * density.sum(axis=0) / n)
write_pgm(output_dir() / "cloud_shadow.pgm", shadow)
print(f"cloud volume {density.shape}, mean density {density.mean():.4f}")
