"""Compute the RUSTFLAGS that keep build-machine paths out of the native module.

rustc embeds source paths in panic locations (``file!()``), in dependency sources under the cargo
registry and in debug information. A wheel built on a developer machine or a CI runner would
otherwise record e.g. ``C:\\Users\\<name>\\...``, ``/Users/runner/...`` or ``/home/runner/...``.

The same flags are used by every build entry point:

* ``tools/build_release.py`` (local release build),
* ``.github/workflows/wheels.yml`` (``python tools/remap_rustflags.py --github-env``), including the
  manylinux container, which mounts the checkout at the *same* path as on the host and keeps cargo and
  rustup under ``/root`` (maturin-action forwards ``RUSTFLAGS`` into the container).

Prefixes that do not exist on a machine are harmless, so one list covers host and container builds.
The original path is replaced by a short stable placeholder; file names and line numbers stay, so
panic messages remain useful (``/src/crates/factorized-noise/src/scalar.rs:123``).

Usage:
    python tools/remap_rustflags.py                 print the flags
    python tools/remap_rustflags.py --github-env    append ``RUSTFLAGS=...`` to $GITHUB_ENV
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _home(env: str, default: str) -> Path:
    return Path(os.environ.get(env) or Path.home() / default)


def remap_pairs() -> list[tuple[str, str]]:
    """(source prefix, replacement) pairs; most specific first, duplicates removed."""
    candidates: list[tuple[Path | str, str]] = [
        (ROOT, "/src"),
        (os.environ.get("GITHUB_WORKSPACE", ""), "/src"),
        (_home("CARGO_HOME", ".cargo"), "/cargo"),
        (_home("RUSTUP_HOME", ".rustup"), "/rustup"),
        (Path.home() / ".cargo", "/cargo"),
        (Path.home() / ".rustup", "/rustup"),
        # manylinux containers (maturin-action): the checkout keeps its host path, toolchains live in /root
        ("/root/.cargo", "/cargo"),
        ("/root/.rustup", "/rustup"),
    ]
    seen: set[str] = set()
    pairs: list[tuple[str, str]] = []
    for source, target in candidates:
        text = str(source)
        if text and text not in seen:
            seen.add(text)
            pairs.append((text, target))
    return pairs


def rustflags(extra: str = "") -> str:
    flags = [extra or os.environ.get("RUSTFLAGS", "")]
    flags += [f"--remap-path-prefix={source}={target}" for source, target in remap_pairs()]
    if sys.platform == "win32":
        flags.append("-C link-arg=/PDBALTPATH:%_PDB%")  # embed only the PDB file name
    return " ".join(f for f in flags if f)


def main() -> int:
    value = rustflags()
    if "--github-env" in sys.argv[1:]:
        target = os.environ.get("GITHUB_ENV")
        if not target:
            print("GITHUB_ENV is not set", file=sys.stderr)
            return 1
        with open(target, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"RUSTFLAGS={value}\n")
        print(f"RUSTFLAGS={value}")
    else:
        print(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
