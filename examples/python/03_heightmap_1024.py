"""A 1024 x 1024 heightmap (reduced under FGN_EXAMPLES_SMOKE)."""

import time

from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import heightmap

noise = ScalarNoise(seed=42, rank=4)
n = size(1024)
start = time.perf_counter()
terrain = heightmap(
    noise, width=n, height=n, scale=0.02, octaves=6, lacunarity=2.0, gain=0.5, mode="ridged"
)
elapsed = time.perf_counter() - start
out = output_dir()
write_pgm(out / "heightmap.pgm", terrain)
print(
    f"{terrain.shape} {terrain.dtype} in {elapsed:.2f}s ({terrain.size / elapsed / 1e6:.2f} Mpoints/s, "
    f"6 octaves, includes NumPy coordinate generation)"
)
