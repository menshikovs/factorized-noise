"""Remove build-machine paths from the CycloneDX SBOM inside built wheels.

``maturin build`` embeds a CycloneDX SBOM (``*.dist-info/sboms/*.cyclonedx.json``) produced by
cargo-cyclonedx. Cargo identifies workspace crates by package id, ``path+file:///<absolute path>#name@version``,
and cargo-cyclonedx copies that id into every ``bom-ref`` and ``dependencies`` entry. The absolute path is
the checkout of the build machine (``C:/Users/<name>/...``, ``/Users/runner/work/...``,
``/home/runner/work/...``). Neither maturin nor cargo-cyclonedx offers a way to change it, and the only
other option (turning the Rust SBOM off) would drop the dependency inventory, so this tool rewrites it:

* every ``path+file://<absolute dir>`` becomes ``path+file:///workspace/<path below the checkout>``;
  e.g. ``path+file:///C:/work/fgn/crates/python-bindings#pkg@0.1.0`` ->
  ``path+file:///workspace/crates/python-bindings#pkg@0.1.0``;
* the replacement is applied to the whole document, so references stay consistent;
* names, versions, licenses, hashes, package URLs and the dependency graph are untouched; the tool
  verifies this by comparing the parsed documents (component/dependency counts, purls, licenses and
  the graph after applying the same renaming) before it writes anything;
* the wheel is rewritten member by member with unchanged names, order, timestamps and attributes;
  only the SBOM and ``RECORD`` change, and ``RECORD`` gets the new hash and size.

Usage: python tools/normalize_wheel.py DIR_OR_WHEEL [...]
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

PLACEHOLDER = "/workspace"
# path+file://<abs path>  (<abs path> is /home/.., /Users/.., /C:/Users/.. or a mount like /io)
PATH_ID = re.compile(r"path\+file://(?P<path>/[^#\s\"\\]*)")
SBOM_MEMBER = re.compile(r"\.dist-info/sboms/[^/]+\.json$")


def _below_checkout(path: str) -> str:
    """The part of ``path`` that is relative to the checkout (``crates/...``); stable on every OS."""
    for marker in ("/crates/", "/python/", "/reference/"):
        index = path.find(marker)
        if index != -1:
            return path[index:]
    # A package at the checkout root (or an unknown layout): keep only its directory name.
    return "/" + path.rstrip("/").rsplit("/", 1)[-1]


def rename(text: str) -> str:
    return PATH_ID.sub(
        lambda m: f"path+file://{PLACEHOLDER}{_below_checkout(m.group('path'))}", text
    )


def _walk(value, fn):
    if isinstance(value, dict):
        return {key: _walk(item, fn) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk(item, fn) for item in value]
    if isinstance(value, str):
        return fn(value)
    return value


def normalize_sbom(data: bytes) -> bytes:
    """Return the SBOM with workspace paths replaced; raise if anything but those strings changed."""
    original = json.loads(data)
    text = data.decode("utf-8")
    new_text = rename(text)
    updated = json.loads(new_text)
    # The new document must equal the old one after applying the same renaming to every string.
    if updated != _walk(original, rename):
        raise ValueError("SBOM rewrite changed more than the workspace paths")
    refs = [c["bom-ref"] for c in _all_components(updated) if "bom-ref" in c]
    if len(refs) != len(set(refs)):
        raise ValueError("SBOM bom-ref values are no longer unique after path normalization")
    for key in ("bomFormat", "specVersion", "metadata", "components", "dependencies"):
        if key in original and key not in updated:
            raise ValueError(f"SBOM lost {key}")
    return new_text.encode("utf-8")


def _all_components(doc):
    metadata = doc.get("metadata", {})
    stack = [metadata.get("component")] + list(doc.get("components", []))
    while stack:
        item = stack.pop()
        if not item:
            continue
        yield item
        stack.extend(item.get("components", []))


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}"


def normalize_wheel(path: Path) -> bool:
    """Rewrite ``path`` in place. Returns True if the wheel changed."""
    with zipfile.ZipFile(path) as source:
        infos = source.infolist()
        contents = {info.filename: source.read(info) for info in infos}
    changed: dict[str, bytes] = {}
    for name, data in contents.items():
        if SBOM_MEMBER.search(name):
            new = normalize_sbom(data)
            if new != data:
                changed[name] = new
    if not changed:
        return False
    record_name = next(n for n in contents if n.endswith(".dist-info/RECORD"))
    rows = []
    for line in contents[record_name].decode("utf-8").splitlines():
        member = line.split(",", 1)[0]
        if member in changed:
            line = f"{member},{_record_hash(changed[member])},{len(changed[member])}"
        rows.append(line)
    changed[record_name] = ("\n".join(rows) + "\n").encode("utf-8")

    temporary = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(temporary, "w") as target:
        for info in infos:
            clone = zipfile.ZipInfo(info.filename, info.date_time)
            clone.compress_type = info.compress_type
            clone.external_attr = info.external_attr
            clone.create_system = info.create_system
            clone.comment = info.comment
            clone.extra = info.extra
            target.writestr(clone, changed.get(info.filename, contents[info.filename]))
    os.replace(temporary, path)
    return True


def normalize_directory(directory: Path) -> None:
    for wheel in sorted(directory.glob("*.whl")):
        print(f"{wheel.name}: SBOM {'normalized' if normalize_wheel(wheel) else 'unchanged'}")


def main() -> int:
    targets = [Path(arg) for arg in sys.argv[1:]] or [Path("dist")]
    for target in targets:
        if target.is_dir():
            normalize_directory(target)
        else:
            print(f"{target.name}: SBOM {'normalized' if normalize_wheel(target) else 'unchanged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
