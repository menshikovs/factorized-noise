"""Regression tests for the release tooling: artifact scanner, wheel SBOM normalization, path remapping.

The path strings of build machines are assembled at run time so that this file itself does not
trip the scanner when it travels in the sdist.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if not (TOOLS / "check_artifacts.py").exists():  # the sdist does not ship tools/
    pytest.skip("release tools are not part of the sdist", allow_module_level=True)


def load(name: str):
    sys.path.insert(0, str(TOOLS))
    try:
        spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(TOOLS))


scanner = load("check_artifacts")
normalizer = load("normalize_wheel")
remap = load("remap_rustflags")

# Every build-machine path form seen in the first cross-platform release validation, and a few cousins.
SLASH, BACK = "/", "\\"
WINDOWS_BACK = (
    "C:" + BACK + "Us" + "ers" + BACK + "dev" + BACK + "fgn" + BACK + "src" + BACK + "lib.rs"
)
WINDOWS_RUNNER = "D:" + BACK + "a" + BACK + "factorized-noise" + BACK + "factorized-noise"
WINDOWS_FORWARD = "C:" + SLASH + "Us" + "ers" + SLASH + "dev" + SLASH + "fgn"
MACOS = SLASH + "Us" + "ers" + SLASH + "runner" + SLASH + "work" + SLASH + "fgn"
LINUX = SLASH + "ho" + "me" + SLASH + "runner" + SLASH + "work" + SLASH + "fgn"
CONTAINER = SLASH + "ro" + "ot" + SLASH + ".cargo" + SLASH + "registry" + SLASH + "src"

ROOTS = {
    "windows": "file:" + "///C:" + "/Us" + "ers/dev/fgn",
    "windows-runner": "file:" + "///D:" + "/a/factorized-noise/factorized-noise",
    "macos": "file://" + MACOS,
    "linux": "file://" + LINUX,
}


def sbom(root: str) -> dict:
    py = f"path+{root}/crates/python-bindings#factorized-noise-python@0.1.0"
    core = f"path+{root}/crates/factorized-noise#0.1.0"
    pyo3 = "registry+https://github.com/rust-lang/crates.io-index#pyo3@0.30.1"
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "metadata": {
            "component": {
                "type": "library",
                "bom-ref": py,
                "name": "factorized-noise-python",
                "version": "0.1.0",
                "licenses": [{"expression": "MIT"}],
                "purl": "pkg:cargo/factorized-noise-python@0.1.0?download_url=file://.",
                "components": [
                    {"type": "library", "bom-ref": py + " bin-target-0", "name": "_native"}
                ],
            }
        },
        "components": [
            {
                "type": "library",
                "bom-ref": core,
                "name": "factorized-noise",
                "version": "0.1.0",
                "licenses": [{"expression": "MIT"}],
                "purl": "pkg:cargo/factorized-noise@0.1.0?download_url=file://../factorized-noise",
            },
            {
                "type": "library",
                "bom-ref": pyo3,
                "name": "pyo3",
                "version": "0.30.1",
                "hashes": [{"alg": "SHA-256", "content": "ab" * 32}],
                "licenses": [{"expression": "MIT OR Apache-2.0"}],
                "purl": "pkg:cargo/pyo3@0.30.1",
            },
        ],
        "dependencies": [
            {"ref": py, "dependsOn": [core, pyo3]},
            {"ref": core, "dependsOn": []},
            {"ref": pyo3, "dependsOn": []},
        ],
    }


def record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def make_wheel(path: Path, members: dict[str, bytes]) -> Path:
    record = "".join(record_line(n, d) + "\n" for n, d in members.items())
    record += "pkg-0.1.0.dist-info/RECORD,,\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 2, 3, 4, 6)), data)
        z.writestr(zipfile.ZipInfo("pkg-0.1.0.dist-info/RECORD", (2026, 1, 2, 3, 4, 6)), record)
    return path


def wheel_with(tmp_path: Path, extra: dict[str, bytes] | None = None) -> Path:
    members = {"pkg/__init__.py": b"x = 1\n", **(extra or {})}
    return make_wheel(tmp_path / "pkg-0.1.0-cp310-abi3-any.whl", members)


def test_clean_wheel_passes(tmp_path):
    wheel = wheel_with(tmp_path, {"pkg/_native.so": b"\x7fELF panic at /src/crates/x.rs:1"})
    assert scanner.check(wheel) == []


@pytest.mark.parametrize(
    "path",
    [WINDOWS_BACK, WINDOWS_RUNNER, WINDOWS_FORWARD, MACOS, LINUX, CONTAINER],
    ids=["windows", "windows-runner", "windows-forward", "macos", "linux", "container"],
)
def test_native_module_with_build_path_is_rejected(tmp_path, path):
    blob = b"\x00\x01 called at " + path.encode() + b" line 3\x00"
    for suffix in ("pkg/_native.so", "pkg/_native.pyd"):
        wheel = wheel_with(tmp_path, {suffix: blob})
        assert any("binary" in p for p in scanner.check(wheel)), path
        wheel.unlink()


@pytest.mark.parametrize("name", list(ROOTS))
def test_sbom_with_absolute_file_url_is_rejected(tmp_path, name):
    data = json.dumps(sbom(ROOTS[name])).encode()
    wheel = wheel_with(tmp_path, {"pkg-0.1.0.dist-info/sboms/a.cyclonedx.json": data})
    problems = scanner.check(wheel)
    assert any("SBOM" in p for p in problems), problems


@pytest.mark.parametrize("name", list(ROOTS))
def test_normalization_removes_paths_and_keeps_identity(tmp_path, name):
    original = sbom(ROOTS[name])
    key = "pkg-0.1.0.dist-info/sboms/a.cyclonedx.json"
    wheel = wheel_with(
        tmp_path,
        {key: json.dumps(original).encode(), "pkg/_native.so": b"\x7fELF binary payload"},
    )
    with zipfile.ZipFile(wheel) as z:
        before = {i.filename: (z.read(i), i.date_time) for i in z.infolist()}
    assert normalizer.normalize_wheel(wheel) is True

    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        after = {i.filename: (z.read(i), i.date_time) for i in z.infolist()}
    assert list(after) == list(before)  # same members, same order
    for member, (data, stamp) in before.items():
        assert after[member][1] == stamp
        if "sboms" not in member and not member.endswith("RECORD"):
            assert after[member][0] == data  # everything else is byte-identical

    assert scanner.check(wheel) == []  # path scan and RECORD verification both pass
    new = json.loads(after["pkg-0.1.0.dist-info/sboms/a.cyclonedx.json"][0])
    assert new["metadata"]["component"]["bom-ref"] == (
        "path+file:///workspace/crates/python-bindings#factorized-noise-python@0.1.0"
    )
    # identities, versions, licenses, hashes, purls and the graph survive
    registry = "registry+https://github.com/rust-lang/crates.io-index#pyo3@0.30.1"
    assert registry in json.dumps(new)
    old_text = json.dumps(original)
    for keep in ("0.30.1", "MIT OR Apache-2.0", "ab" * 32, "pkg:cargo/pyo3@0.30.1"):
        assert keep in json.dumps(new) and keep in old_text
    assert [d["ref"] for d in new["dependencies"]][0].startswith("path+file:///workspace/")
    assert new["dependencies"][0]["dependsOn"][1] == registry
    assert new["components"][0]["purl"] == original["components"][0]["purl"]
    refs = [c["bom-ref"] for c in new["components"]]
    assert len(refs) == len(set(refs))

    # idempotent
    assert normalizer.normalize_wheel(wheel) is False


def test_record_mismatch_is_rejected(tmp_path):
    wheel = wheel_with(tmp_path)
    with zipfile.ZipFile(wheel) as z:
        members = {i.filename: z.read(i) for i in z.infolist()}
    members["pkg/__init__.py"] = b"x = 2\n"  # content no longer matches RECORD
    with zipfile.ZipFile(wheel, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    assert any("RECORD" in p for p in scanner.check(wheel))


def test_remap_covers_host_and_container_paths(monkeypatch):
    monkeypatch.setenv("GITHUB_WORKSPACE", "/some/runner/work/repo/repo")
    sources = {source for source, _ in remap.remap_pairs()}
    assert str(remap.ROOT) in sources
    assert "/some/runner/work/repo/repo" in sources
    assert {"/ro" + "ot/.cargo", "/ro" + "ot/.rustup"} <= sources
    flags = remap.rustflags("")
    assert "--remap-path-prefix=/ro" + "ot/.cargo=/cargo" in flags
