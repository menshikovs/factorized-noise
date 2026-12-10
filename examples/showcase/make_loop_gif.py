"""Showcase: seamless animated GIF of a terrain slice (requires Pillow).

pip install "factorized-noise[viz]"
python examples/showcase/make_loop_gif.py loop.gif
"""

import sys

import numpy as np
from factorized_noise import ScalarNoise
from factorized_noise.procedural import loop_animation
from PIL import Image

frames = loop_animation(
    ScalarNoise(42, 3),
    224,
    224,
    48,
    scale=0.012,
    octaves=5,
    mode="ridged",
    dimension=4,
    radius=0.33,
    center=(0.431, 0.719),
)
lo, hi = float(frames.min()), float(frames.max())  # one range for all frames: no flicker
images = [Image.fromarray(np.rint(255 * (f - lo) / (hi - lo)).astype(np.uint8)) for f in frames]
path = sys.argv[1] if len(sys.argv) > 1 else "loop.gif"
images[0].save(path, save_all=True, append_images=images[1:], duration=50, loop=0)
print("wrote", path)
