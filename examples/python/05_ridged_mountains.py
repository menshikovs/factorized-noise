"""Ridged mountains, as in the project showcase, in a 4-D field (two extra fixed coordinates)."""

from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import heightmap

noise = ScalarNoise(seed=20261130, rank=3)
n = size(512)
mountains = heightmap(
    noise,
    n,
    n,
    scale=0.0045,
    octaves=5,
    mode="ridged",
    dimension=4,
    fixed={2: 0.431 + 0.33, 3: 0.719},
    origin=(0.217, 0.631),
)
write_pgm(output_dir() / "mountains.pgm", mountains)
print("ridged mountains:", mountains.shape, f"max {mountains.max():.3f}")
