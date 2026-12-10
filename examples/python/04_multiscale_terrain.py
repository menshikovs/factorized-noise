"""Multiscale terrain: fractional Brownian motion with a derived-seed octave per scale."""

from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import heightmap

noise = ScalarNoise(seed=2024, rank=3)
n = size(512)
for octaves in (1, 3, 6):
    z = heightmap(noise, n, n, scale=0.015, octaves=octaves, lacunarity=2.0, gain=0.5, mode="fbm")
    write_pgm(output_dir() / f"terrain_{octaves}_octaves.pgm", z)
    print(
        f"{octaves} octave(s): std {z.std():.3f}, range [{z.min():.2f}, {z.max():.2f}] (raw, unnormalized sum)"
    )
