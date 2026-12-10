"""A 2-D grayscale texture written as a PGM file."""

from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import texture2d

noise = ScalarNoise(seed=42, rank=4)
n = size(512)
image = texture2d(noise, width=n, height=n, scale=0.02, octaves=4)  # min-max normalized to [0, 1]
path = output_dir() / "texture.pgm"
write_pgm(path, image)
print(f"{image.shape} texture in [{image.min():.3f}, {image.max():.3f}] -> {path}")
