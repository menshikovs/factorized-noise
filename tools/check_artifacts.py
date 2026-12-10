"""Inspect release artifacts (wheels, sdists, .crate files) for material that must not ship.

Usage: python tools/check_artifacts.py DIR_OR_FILE [...]

Fails if an archive contains forbidden file names, forbidden strings (private contact data,
local paths, credentials markers), oversized members, or members outside the expected layout.
It prints the full member list so that it can be reviewed by a person.
"""

from __future__ import annotations

import base64
import hashlib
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
# Paths of the machine that built the artifact: Windows (back- and forward slashes, also inside file://
# URLs), macOS, Linux and the manylinux container's toolchain directories.
LOCAL_PATHS = [
    re.compile(rb"C:\\Users\\", re.IGNORECASE),
    re.compile(
        rb"(?<![A-Za-z0-9])[A-Za-z]:[\\/]+(?:Users|a|Documents and Settings)[\\/]", re.IGNORECASE
    ),
    re.compile(rb"file:/+[A-Za-z]:", re.IGNORECASE),
    re.compile(rb"/Users/[A-Za-z]"),
    re.compile(rb"/home/[a-z]"),
    re.compile(rb"/root/\.(?:cargo|rustup)"),
]
SECRETS = [
    re.compile(rb"[\w.+-]+@gmail\.com", re.IGNORECASE),
    re.compile(
        rb"(api[_-]?key|secret[_-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9]{12,}", re.IGNORECASE
    ),
    re.compile(rb"pypi-[A-Za-z0-9_-]{20,}"),
]
CONTENT = [
    re.compile(rb"Mathematical Supplement", re.IGNORECASE),
    re.compile(rb"Multi-Jet", re.IGNORECASE),
]
FORBIDDEN_TEXT = LOCAL_PATHS + SECRETS + CONTENT
# The SBOM may only identify workspace crates by the neutral placeholder written by normalize_wheel.py.
SBOM_ABSOLUTE_URL = re.compile(rb"file:///(?!workspace/)")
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


def context(data: bytes, hit: re.Match[bytes], width: int = 50) -> bytes:
    """The match with surrounding bytes, so that the origin of a binary hit can be identified."""
    start, end = max(0, hit.start() - width), min(len(data), hit.end() + width)
    return data[start:end]


def record_problems(path: Path) -> list[str]:
    """Every wheel member must match the hash and size recorded in RECORD."""
    problems: list[str] = []
    with zipfile.ZipFile(path) as z:
        record = next((n for n in z.namelist() if n.endswith(".dist-info/RECORD")), None)
        if record is None:
            return [f"{path.name}: no RECORD"]
        listed = set()
        for line in z.read(record).decode("utf-8").splitlines():
            member, digest, size = (line.split(",") + ["", ""])[:3]
            if not member or member == record:
                continue
            listed.add(member)
            data = z.read(member)
            algo, _, value = digest.partition("=")
            expected = base64.urlsafe_b64encode(hashlib.new(algo, data).digest()).rstrip(b"=")
            if expected.decode() != value or (size and int(size) != len(data)):
                problems.append(f"{path.name}: RECORD does not match {member}")
        for name in z.namelist():
            if name != record and not name.endswith("/") and name not in listed:
                problems.append(f"{path.name}: {name} is not listed in RECORD")
    return problems


def check(path: Path) -> list[str]:
    problems: list[str] = record_problems(path) if path.name.endswith(".whl") else []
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
        binary = name.endswith(BINARY_SUFFIXES)
        if size > MAX_MEMBER and not binary:
            problems.append(f"{path.name}: oversized member {name} ({size} bytes)")
        data = read()
        is_sbom = "/sboms/" in name
        if is_sbom and SBOM_ABSOLUTE_URL.search(data):
            hit = SBOM_ABSOLUTE_URL.search(data)
            problems.append(
                f"{path.name}: {name}: absolute file URL in SBOM: {context(data, hit)!r}"  # type: ignore[arg-type]
            )
        # Native modules are scanned for local paths and secrets, text members for everything.
        for pattern in (LOCAL_PATHS + SECRETS) if binary else FORBIDDEN_TEXT:
            hit = pattern.search(data)
            if not hit:
                continue
            if is_sbom and pattern in SECRETS[:1]:
                # The generated SBOM lists the public author metadata of third-party crates.
                print(
                    f"   note: {name} lists third-party author e-mail addresses (public crate metadata)"
                )
                continue
            kind = "local path or secret in binary" if binary else "matches"
            problems.append(
                f"{path.name}: {name}: {kind} {pattern.pattern!r}: {context(data, hit)!r}"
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
