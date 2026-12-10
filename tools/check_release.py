"""Release consistency check: versions agree across Cargo, CITATION and CHANGELOG (and the tag, if given).

Usage: python tools/check_release.py [vX.Y.Z]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def first(pattern: str, text: str, what: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    if not match:
        sys.exit(f"cannot find {what}")
    return match.group(1)


def main() -> int:
    cargo = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    version = first(
        r'^version\s*=\s*"([^"]+)"', cargo.split("[workspace.package]", 1)[1], "workspace version"
    )
    errors: list[str] = []

    citation = first(
        r'^version:\s*"([^"]+)"',
        (ROOT / "CITATION.cff").read_text(encoding="utf-8"),
        "CITATION version",
    )
    if citation != version:
        errors.append(f"CITATION.cff version {citation} != {version}")

    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if not re.search(rf"^## \[{re.escape(version)}\]", changelog, re.MULTILINE):
        errors.append(f"CHANGELOG.md has no section for {version}")

    bindings = (ROOT / "crates/python-bindings/Cargo.toml").read_text(encoding="utf-8")
    dep = first(
        r'factorized-noise\s*=\s*\{[^}]*version\s*=\s*"=?([^"]+)"', bindings, "bindings dependency"
    )
    if dep != version:
        errors.append(f"python-bindings depends on factorized-noise {dep} != {version}")

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if re.search(r"^version\s*=", pyproject, re.MULTILINE) and "dynamic" not in pyproject:
        errors.append("pyproject.toml has a static version; it must come from Cargo (dynamic)")

    if len(sys.argv) > 1 and sys.argv[1]:
        tag = sys.argv[1]
        if tag != f"v{version}":
            errors.append(f"tag {tag} != v{version}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"release metadata consistent at version {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
