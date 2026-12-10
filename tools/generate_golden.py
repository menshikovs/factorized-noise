"""Regenerate tests/golden/golden_v2.json from the historical FGN v2 sources.

Usage:
    python tools/generate_golden.py PATH_TO_EXTRACTED_FGN_Source_Code OUTPUT.json

PATH_TO_EXTRACTED_FGN_Source_Code is the directory that contains `rust/` from
`FGN_Source_Code.zip` (FGN v1.0 publication, sampler "v2"). The script builds
`tools/golden/generate_golden.rs` against the historical `fgn::phase19` API in
a temporary Cargo project, runs it, and rewrites the golden file together with
provenance metadata. Nothing in the published packages depends on this script.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    legacy = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "src").mkdir()
        (tmp / "Cargo.toml").write_text(
            '[package]\nname = "golden-gen"\nversion = "0.0.0"\nedition = "2021"\n'
            f'[dependencies]\nfgn = {{ path = "{(legacy / "rust").as_posix()}" }}\n',
            encoding="utf-8",
        )
        (tmp / "src" / "main.rs").write_text(
            (HERE / "golden" / "generate_golden.rs").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        result = subprocess.run(
            [
                "cargo",
                "run",
                "--release",
                "--quiet",
                "--manifest-path",
                str(tmp / "Cargo.toml"),
                "--target-dir",
                str(tmp / "target"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    data = json.loads(result.stdout)
    sums = legacy / "SHA256SUMS"
    data["meta"] = {
        "description": "Bit-exact outputs of the historical FGN v2 sampler (fgn::phase19).",
        "encoding": "all floats are IEEE-754 binary64 bit patterns as 0x%016x strings",
        "source_archive": "FGN_Source_Code.zip of the FGN v1.0 publication",
        "legacy_lib_rs_sha256": hashlib.sha256(
            (legacy / "rust/src/lib.rs").read_bytes()
        ).hexdigest(),
        "legacy_phase19_rs_sha256": hashlib.sha256(
            (legacy / "rust/src/phase19.rs").read_bytes()
        ).hexdigest(),
        "legacy_manifest_present": sums.exists(),
        "generator": "tools/golden/generate_golden.rs",
        "platform_note": "Generated on one platform; bitwise comparison is only asserted for the same platform family, other platforms use tolerances.",
    }
    out.write_text(json.dumps(data, indent=None, separators=(",", ":")) + "\n", encoding="utf-8")
    print(
        f"wrote {out} ({len(data['cases'])} cases, {len(data['cache_sequences'])} cache sequences)"
    )


if __name__ == "__main__":
    main()
