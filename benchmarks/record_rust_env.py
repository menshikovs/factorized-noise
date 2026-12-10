"""Write the environment description that accompanies a Rust benchmark CSV.

Usage: python benchmarks/record_rust_env.py benchmarks/results/rust_bench.env.json [profile-note]
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd: str) -> str:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, cwd=ROOT, timeout=10, check=False
        ).stdout.strip()
    except Exception:
        return ""


info = {
    "platform": platform.platform(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "cpu_count": os.cpu_count(),
    "rustc": run("rustc", "--version") or "unavailable",
    "cargo": run("cargo", "--version") or "unavailable",
    "git_head": run("git", "rev-parse", "--verify", "-q", "HEAD")
    or "none (no commit yet or git unavailable)",
    "git_dirty": bool(run("git", "status", "--porcelain")),
    "build_profile": sys.argv[2]
    if len(sys.argv) > 2
    else "cargo bench (release profile of the workspace)",
    "command": "cargo bench -p factorized-noise --features parallel",
}
Path(sys.argv[1]).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
print("wrote", sys.argv[1])
