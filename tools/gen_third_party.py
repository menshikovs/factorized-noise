"""Generate THIRD_PARTY_NOTICES.md from the Cargo dependency closure of the Python wheel.

Run from the repository root after ``cargo fetch``. For every crate that is linked into the
extension module it records the declared license and reproduces the license text found in the
crate source (MIT is chosen where a crate offers ``MIT OR Apache-2.0``).
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Procedural-macro and code-generation crates run at build time only; they are not linked.
BUILD_TIME_ONLY = {
    "pyo3-macros",
    "pyo3-macros-backend",
    "syn",
    "quote",
    "proc-macro2",
    "unicode-ident",
    "heck",
}
OWN = {"factorized-noise", "factorized-noise-python"}


def main():
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    tree = subprocess.run(
        [
            "cargo",
            "tree",
            "-p",
            "factorized-noise-python",
            "-e",
            "normal",
            "--target",
            "all",
            "--prefix",
            "none",
            "--format",
            "{p}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    names = {line.split()[0] for line in tree.splitlines() if line.strip()}
    linked = sorted(names - OWN - BUILD_TIME_ONLY)
    pkgs = {p["name"]: p for p in meta["packages"] if p["name"] in linked}
    out = [
        "# Third-party notices\n",
        "The `factorized-noise` Rust crate has no runtime dependencies (the optional `parallel` feature "
        "adds `rayon`). The Python wheel statically links the following Rust crates into its extension "
        "module. Where a crate is offered under `MIT OR Apache-2.0`, the MIT terms are used. "
        "Texts below are reproduced from the crate sources.\n",
        "| Crate | Version | License |",
        "| --- | --- | --- |",
    ]
    for name in linked:
        out.append(f"| {name} | {pkgs[name]['version']} | {pkgs[name]['license']} |")
    out.append("")
    for name in linked:
        pkg = pkgs[name]
        root = Path(pkg["manifest_path"]).parent
        files = sorted(
            p for p in root.glob("LICENSE*") if p.is_file() and not p.name.endswith(".md.orig")
        )
        mit = [p for p in files if "MIT" in p.name.upper()]
        chosen = mit or [p for p in files if "APACHE" not in p.name.upper()] or files
        out.append(f"## {name} {pkg['version']}\n")
        out.append(
            f"License expression: `{pkg['license']}`. Source: {pkg.get('repository') or 'crates.io'}\n"
        )
        for path in chosen:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            out.append(f"```text\n{text}\n```\n")
        if not chosen:
            out.append(
                "_No license file shipped in the crate source; see the declared license above._\n"
            )
    out += [
        "## Algorithms and test vectors\n",
        "* **Philox4x32-10** (Salmon, Moraes, Dror, Shaw, *Parallel random numbers: as easy as 1, 2, 3*, SC11) "
        "is implemented from the published algorithm and its published constants; no Random123 source code or copyright notice is present in this repository (the author is asked to confirm the provenance, see LICENSE_AUDIT.md). "
        "The Random123 known-answer vectors used in tests are published numerical facts.",
        "* The research material (manuscripts, data and renders) of the Factorized Gradient Noise project is "
        "licensed separately (CC BY 4.0 for original figures); the images under `docs/assets` are original "
        "project renders and are not covered by the MIT license of the code.",
        "* FastNoiseLite, which appears in the research repository for baseline comparisons, is **not** part of "
        "this package.",
        "",
    ]
    (ROOT / "THIRD_PARTY_NOTICES.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote THIRD_PARTY_NOTICES.md with {len(linked)} crates")


if __name__ == "__main__":
    main()
