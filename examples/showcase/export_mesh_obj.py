"""Showcase: export a heightmap as a Wavefront OBJ triangle mesh (NumPy only)."""

import sys

import numpy as np
from factorized_noise import ScalarNoise
from factorized_noise.procedural import heightmap

n = 128
z = heightmap(ScalarNoise(42, 4), n, n, scale=0.02, octaves=5, mode="ridged")
path = sys.argv[1] if len(sys.argv) > 1 else "terrain.obj"
ys, xs = np.mgrid[0:n, 0:n]
vertices = np.column_stack([xs.ravel(), ys.ravel(), 25.0 * z.ravel()])
index = np.arange(n * n).reshape(n, n)
a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
faces = (
    np.concatenate(
        [
            np.column_stack([a.ravel(), b.ravel(), c.ravel()]),
            np.column_stack([b.ravel(), d.ravel(), c.ravel()]),
        ]
    )
    + 1
)
with open(path, "w", encoding="ascii") as fh:
    fh.writelines(f"v {x} {y} {h:.5f}\n" for x, y, h in vertices)
    fh.writelines(f"f {i} {j} {k}\n" for i, j, k in faces)
print(f"wrote {path}: {len(vertices)} vertices, {len(faces)} faces")
