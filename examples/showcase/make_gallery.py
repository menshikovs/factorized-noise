"""Showcase: render the gallery used in the README (requires matplotlib).

pip install "factorized-noise[viz]"
python examples/showcase/make_gallery.py docs/assets/gallery.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise  # noqa: E402
from factorized_noise.procedural import heightmap, texture2d  # noqa: E402

N = 384
out = Path(sys.argv[1] if len(sys.argv) > 1 else "gallery.png")
panels = []
for rank in (1, 4, 16):
    panels.append(
        (
            f"Scalar, rank {rank}",
            texture2d(
                ScalarNoise(42, rank),
                N,
                N,
                scale=0.025,
                dimension=6,
                fixed={2: 0.31, 3: 0.77, 4: 0.13, 5: 0.59},
            ),
        )
    )
panels.append(
    (
        "Quaternion, rank 2",
        texture2d(
            QuaternionNoise(42, 2),
            N,
            N,
            scale=0.025,
            dimension=6,
            fixed={2: 0.31, 3: 0.77, 4: 0.13, 5: 0.59},
        ),
    )
)
panels.append(
    (
        "Octonion Tree",
        texture2d(
            OctonionNoise(42),
            N,
            N,
            scale=0.025,
            dimension=6,
            fixed={2: 0.31, 3: 0.77, 4: 0.13, 5: 0.59},
        ),
    )
)
panels.append(
    (
        "fBm, 6 octaves",
        texture2d(
            ScalarNoise(42, 4), N, N, scale=0.012, octaves=6, dimension=4, fixed={2: 0.31, 3: 0.77}
        ),
    )
)
panels.append(
    (
        "Turbulence",
        texture2d(
            ScalarNoise(7, 4),
            N,
            N,
            scale=0.012,
            octaves=6,
            mode="turbulence",
            dimension=4,
            fixed={2: 0.31, 3: 0.77},
        ),
    )
)
terrain = heightmap(
    ScalarNoise(42, 4),
    N,
    N,
    scale=0.012,
    octaves=6,
    mode="ridged",
    dimension=4,
    fixed={2: 0.31, 3: 0.77},
)
panels.append(("Ridged terrain", terrain))

fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), dpi=110)
for ax, (title, img) in zip(axes.ravel(), panels, strict=True):
    ax.imshow(img, cmap="magma" if "Ridged" in title else "gray", interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
fig.suptitle(
    "2-D slices of FGN fields (6-D and 4-D, extra coordinates fixed) generated with factorized-noise "
    f"{__import__('factorized_noise').__version__}",
    fontsize=10,
)
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
