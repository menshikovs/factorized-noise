"""Build the release artifacts (wheel, sdist, .crate) reproducibly and inspect them.

Usage:  python tools/build_release.py [--out dist]

It never uploads anything. It:
  1. removes stale build products from the source tree (bytecode, extension modules, PDBs);
  2. builds with ``--remap-path-prefix`` so that no local user/home/checkout path is embedded in the
     native module (panic messages contain source paths otherwise);
  3. runs ``maturin build``, ``maturin sdist`` and ``cargo package``;
  4. runs ``twine check`` (if installed) and ``tools/check_artifacts.py``.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def home(env: str, default: str) -> Path:
    return Path(os.environ.get(env) or Path.home() / default)


def rustflags() -> str:
    flags = [os.environ.get("RUSTFLAGS", "")]
    for source, target in (
        (home("CARGO_HOME", ".cargo"), "/cargo"),
        (home("RUSTUP_HOME", ".rustup"), "/rustup"),
        (ROOT, "/src"),
    ):
        flags.append(f"--remap-path-prefix={source}={target}")
    if sys.platform == "win32":
        flags.append("-C link-arg=/PDBALTPATH:%_PDB%")  # embed only the PDB file name
    return " ".join(f for f in flags if f)


def run(*cmd: str, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="dist")
    args = parser.parse_args()
    out = ROOT / args.out

    for pattern in ("**/__pycache__", "python/factorized_noise/_native.*"):
        for path in ROOT.glob(pattern):
            if ".venv" in path.parts or "target" in path.parts:
                continue
            if path.name == "_native.pyi":
                continue
            shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink()
    shutil.rmtree(out, ignore_errors=True)

    env = dict(os.environ, RUSTFLAGS=rustflags())
    maturin = [sys.executable, "-m", "maturin"]
    run(*maturin, "build", "--release", "--out", str(out), env=env)
    run(*maturin, "sdist", "--out", str(out), env=env)
    run("cargo", "package", "-p", "factorized-noise", "--allow-dirty", env=env)
    crate = next((ROOT / "target" / "package").glob("factorized-noise-*.crate"))
    shutil.copy2(crate, out / crate.name)

    if (
        shutil.which("twine")
        or subprocess.run(
            [sys.executable, "-m", "twine", "--version"], capture_output=True
        ).returncode
        == 0
    ):
        run(
            sys.executable,
            "-m",
            "twine",
            "check",
            *[str(p) for p in out.glob("*.whl")],
            *[str(p) for p in out.glob("*.tar.gz")],
        )
    else:
        print("twine is not installed; skipping `twine check`", file=sys.stderr)
    run(sys.executable, "tools/check_artifacts.py", str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
