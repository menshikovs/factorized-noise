"""A seamless animation loop: two extra coordinates trace a circle."""

import numpy as np
from _common import output_dir, size
from factorized_noise import ScalarNoise
from factorized_noise.procedural import circle_path, frames, loop_animation

noise = ScalarNoise(seed=42, rank=4)
n, count = size(128, 32), size(60, 12)
loop = loop_animation(noise, n, n, count, scale=0.03, octaves=3, radius=0.4, center=(0.5, 0.5))

# The frame after the last one is frame 0 again (up to rounding of the angle):
after_last = next(
    frames(
        noise,
        n,
        n,
        1,
        path=lambda _f: circle_path(count, 0.4, (0.5, 0.5))(count),
        scale=0.03,
        octaves=3,
    )
)
print("seam error:", float(np.abs(after_last - loop[0]).max()))
steps = np.abs(np.diff(np.concatenate([loop, loop[:1]]), axis=0)).max(axis=(1, 2))
print("largest change between consecutive frames (incl. last->first):", steps.round(4).tolist())
np.save(output_dir() / "loop.npy", loop.astype(np.float32))
