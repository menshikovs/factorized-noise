"""Animated slices of a 6-D field: two hidden coordinates drift along a line, frame by frame."""

from _common import output_dir, size, write_pgm
from factorized_noise import ScalarNoise
from factorized_noise.procedural import frames, linear_path

noise = ScalarNoise(seed=11, rank=4)
n, count = size(256, 32), size(24, 4)
out = output_dir()
stream = frames(
    noise,
    n,
    n,
    count,
    time_axes=(4, 5),
    path=linear_path([0.2, 0.4], [0.03, -0.02]),
    scale=0.03,
    octaves=3,
    dimension=6,
    fixed={2: 0.31, 3: 0.77},
)
for index, frame in enumerate(stream):  # one frame in memory at a time
    write_pgm(out / f"slice_{index:03d}.pgm", frame)
print(f"wrote {count} frames of {n}x{n} to {out}")
