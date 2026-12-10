"""Tiny helpers shared by the examples (no third-party dependencies beyond NumPy)."""

import os
import sys
from pathlib import Path

import numpy as np

#: Set FGN_EXAMPLES_SMOKE=1 to run every example at a tiny size (used by the test suite).
SMOKE = bool(os.environ.get("FGN_EXAMPLES_SMOKE"))


def size(full: int, smoke: int = 48) -> int:
    return smoke if SMOKE else full


def output_dir() -> Path:
    """Output directory: first CLI argument, else ./example_output."""
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("example_output")
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_pgm(path: Path, values: np.ndarray) -> None:
    """Write a 2-D float array as an 8-bit binary PGM, min-max normalized for display."""
    lo, hi = float(values.min()), float(values.max())
    scaled = np.zeros_like(values) if hi == lo else (values - lo) / (hi - lo)
    img = np.rint(scaled * 255).astype(np.uint8)
    with open(path, "wb") as fh:
        fh.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        fh.write(img.tobytes())
