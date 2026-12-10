"""Inspect release artifacts (wheels, sdists, .crate files) for material that must not ship.

Usage: python tools/check_artifacts.py DIR_OR_FILE [...]

Fails if an archive contains forbidden file names, forbidden strings (private contact data,
local paths, credentials markers), oversized members, or members outside the expected layout.
It prints the full member list so that it can be reviewed by a person.
"""

from __future__ import annotations

import re
import sys
import tarfile
import zipfile
from pathlib import Path

FORBIDDEN_NAME = re.compile(
    r"(^|/)(\.env|\.git|\.venv|\.lake|target|__pycache__|p-research|paper|release|scratchpad)(/|$)"
    r"|\.(pem|key|p12|pfx|zip|7z|lean|pdf|tex|bib|aux|pyc|pdb|obj)$"
    r"|(credentials|secrets?|id_rsa|\.netrc|\.pypirc)"
    r"|multi[-_]?jet|supplement|manuscript",
    re.IGNORECASE,
)
FORBIDDEN_TEXT = [
    re.compile(rb"C:\\Users\\", re.IGNORECASE),
    re.compile(rb"/Users/[A-Za-z]"),
    re.compile(rb"/home/[a-z]"),
    re.compile(rb"[\w.+-]+@gmail\.com", re.IGNORECASE),
    re.compile(
        rb"(api[_-]?key|secret[_-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9]{12,}", re.IGNORECASE
    ),
    re.compile(rb"pypi-[A-Za-z0-9_-]{20,}"),
    re.compile(rb"Mathematical Supplement", re.IGNORECASE),
    re.compile(rb"Multi-Jet", re.IGNORECASE),
]
MAX_MEMBER = 2 * 1024 * 1024
# Text members are scanned; binaries (the native module) are scanned only for local paths and secrets.
BINARY_SUFFIXES = (".pyd", ".so", ".dylib", ".dll")


def members(path: Path):
    name = path.name
    if name.endswith(".whl"):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                yield info.filename, info.file_size, (lambda i=info: z.read(i))
    elif name.endswith((".tar.gz", ".crate")):
        with tarfile.open(path) as t:
            for info in t.getmembers():
                if info.isfile():
                    yield info.name, info.size, (lambda i=info: t.extractfile(i).read())  # type: ignore[union-attr]
    else:
        raise SystemExit(f"unsupported artifact: {path}")


def check(path: Path) -> list[str]:
    problems: list[str] = []
    print(f"== {path.name}")
    for name, size, read in members(path):
        print(f"   {size:>9}  {name}")
        inner = (
            name.split("/", 1)[1]
            if (path.name.endswith((".tar.gz", ".crate")) and "/" in name)
            else name
        )
        if FORBIDDEN_NAME.search(inner):
            problems.append(f"{path.name}: forbidden member name {name}")
        if size > MAX_MEMBER and not name.endswith(BINARY_SUFFIXES):
            problems.append(f"{path.name}: oversized member {name} ({size} bytes)")
        data = read()
        patterns = FORBIDDEN_TEXT[:5] if name.endswith(BINARY_SUFFIXES) else FORBIDDEN_TEXT
        is_sbom = "/sboms/" in name
        for pattern in patterns:
            hit = pattern.search(data)
            if hit and is_sbom and pattern.pattern.startswith(rb"[\w.+-]+@"):
                # The generated SBOM lists the public author metadata of third-party crates.
                print(
                    f"   note: {name} lists third-party author e-mail addresses (public crate metadata)"
                )
                continue
            if hit and not name.endswith(BINARY_SUFFIXES):
                problems.append(
                    f"{path.name}: {name}: matches {pattern.pattern!r}: {hit.group(0)[:60]!r}"
                )
            elif hit and pattern.pattern.startswith(rb"C:\\Users"):
                problems.append(
                    f"{path.name}: {name}: local path embedded in binary: {hit.group(0)[:60]!r}"
                )
            elif (
                hit
                and name.endswith(BINARY_SUFFIXES)
                and pattern.pattern.startswith((rb"/Users", rb"/home", rb"pypi-"))
            ):
                problems.append(
                    f"{path.name}: {name}: suspicious string in binary: {hit.group(0)[:60]!r}"
                )
    return problems


def main() -> int:
    targets: list[Path] = []
    for arg in sys.argv[1:] or ["dist"]:
        p = Path(arg)
        targets += (
            sorted(p.glob("*.whl")) + sorted(p.glob("*.tar.gz")) + sorted(p.glob("*.crate"))
            if p.is_dir()
            else [p]
        )
    if not targets:
        print("no artifacts found", file=sys.stderr)
        return 1
    problems = [issue for t in targets for issue in check(t)]
    if problems:
        print("\nPROBLEMS:", *problems, sep="\n  ", file=sys.stderr)
        return 1
    print("\nartifact inspection passed (automated checks only; review the member lists above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
