"""Python bindings versus the Rust API (same source, compared bit for bit)."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, bits_to_float, float_to_bits
from factorized_noise import OctonionNoise, QuaternionNoise, ScalarNoise

pytestmark = pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not available")


def _hex(x):
    return f"0x{float_to_bits(float(x)):016x}"


def test_python_and_rust_api_agree_bit_for_bit(tmp_path: Path):
    rng = np.random.default_rng(2026)
    cases, sequences = [], []
    for model in ("scalar", "quaternion", "octonion"):
        for seed in (0, 42, 2**64 - 1):
            for n in (1, 3, 9, 64):
                rank = 1 if model == "octonion" else 3
                point = rng.random(n) * 10 - 5
                cases.append(
                    {
                        "model": model,
                        "seed": str(seed),
                        "rank": rank,
                        "point": [_hex(v) for v in point],
                    }
                )
        n = 12
        initial = rng.random(n) * 6 - 3
        edits = [(int(rng.integers(n)), float(rng.random() * 12 - 6)) for _ in range(150)]
        sequences.append(
            {
                "model": model,
                "seed": "777",
                "rank": 1 if model == "octonion" else 2,
                "initial": [_hex(v) for v in initial],
                "edits": [[a, _hex(v)] for a, v in edits],
            }
        )
    spec = tmp_path / "cases.json"
    spec.write_text(json.dumps({"cases": cases, "sequences": sequences}), encoding="utf-8")
    run = subprocess.run(
        [
            "cargo",
            "run",
            "--quiet",
            "--release",
            "--example",
            "parity_dump",
            "-p",
            "factorized-noise",
            "--",
            str(spec),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=900,
    )
    rust = json.loads(run.stdout)
    make = {
        "scalar": ScalarNoise,
        "quaternion": QuaternionNoise,
        "octonion": lambda s, r: OctonionNoise(s),
    }
    for case, out in zip(cases, rust["cases"], strict=True):
        noise = make[case["model"]](int(case["seed"]), case["rank"])
        value, gradient = noise.value_gradient([bits_to_float(h) for h in case["point"]])
        assert float_to_bits(value) == int(out["value"], 16), case["model"]
        assert [float_to_bits(g) for g in gradient] == [int(h, 16) for h in out["gradient"]]
    for seq, out in zip(sequences, rust["sequences"], strict=True):
        noise = make[seq["model"]](int(seq["seed"]), seq["rank"])
        cache = noise.create_cache([bits_to_float(h) for h in seq["initial"]])
        for axis, h in seq["edits"]:
            cache.update(axis, bits_to_float(h))
        assert float_to_bits(cache.value) == int(out, 16), seq["model"]
