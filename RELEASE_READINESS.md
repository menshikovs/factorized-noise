# Release readiness — factorized-noise 0.1.0

**Status: RELEASED (0.1.0 on crates.io and PyPI)**

Version 0.1.0 is published on crates.io, TestPyPI and PyPI from git tag `v0.1.0` (commit `2026245`, all CI and
wheel jobs green). The Zenodo DOI 10.5281/zenodo.25058208 is reserved but the record is not published. Everything marked
*pending* below is unverified, not passed.

## What was actually run (all on Windows 11 x86-64, rustc 1.99.0, 2026-12-10)

### Rust crate `factorized-noise`

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | pass |
| `cargo clippy --workspace --all-targets --all-features -- -D warnings` | pass |
| `FGN_STRICT_BITS=1 cargo test -p factorized-noise --all-features` | pass: batch 5, caches 8, contract 9, golden 2 (820 cases + 12 cache sequences, **bit-for-bit** vs. the historical v2 implementation), gradients 4, philox 4, properties 7 (proptest) |
| `cargo test --doc` (incl. README examples) | pass, 9 doctests |
| `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features` | pass |
| MSRV: `cargo build -p factorized-noise` with rustc **1.74.1** | pass (library, default features) |
| MSRV: `--features parallel` with rustc **1.80.1** | pass (rayon 1.12 needs 1.80) |
| `cargo package` + `cargo publish --dry-run` | pass ("aborting upload due to dry run"); run with `--allow-dirty` because the repository has no commits |
| Packaged `.crate` unpacked and used from a separate minimal project (path dependency, `parallel`) | pass; the unpacked crate's own test suite also passes |
| Rust examples (`basic_sampling`, `analytical_gradients`, `incremental_editing`, `compare_ranks`, `texture_pgm`) | run |

Not verified: examples and tests below Rust 1.85-era toolchains (their dev-dependencies need a current
compiler), `cargo doc` on docs.rs.

### Python package `factorized-noise`

| Check | Result |
| --- | --- |
| `pytest tests/python` (wheel installed in clean venvs, tests run from the extracted **sdist**) | 98 passed, 1 skipped (`longdouble` equals `float64` on Windows) on CPython **3.10, 3.11, 3.12, 3.13, 3.14** |
| NumPy range | 1.26.4 (Python 3.12) and 2.2.6 – 2.5.5 pass |
| `ruff check`, `ruff format --check`, `mypy` (strict) | pass |
| `maturin build --release` (abi3, `cp310-abi3-win_amd64`) / `maturin sdist` | built |
| `twine check` | pass (wheel + sdist) |
| Wheel installed in a clean venv, imported outside the source tree | pass |
| Build from the sdist alone in a clean Python 3.12 venv (needs a Rust toolchain) | pass |
| Python ↔ Rust parity (bitwise, fixed configuration) | pass |
| Examples (all 12 Python examples in smoke mode via pytest; 1024² heightmap at full size: 0.32 s) | run |
| Artifact inspection (`tools/check_artifacts.py`) | pass after fixes: no `__pycache__`, `.pyd`/`.pdb` from the source tree, local paths or credentials; wheel root no longer contains `LICENSE`; the SBOM lists third-party crate authors' public e-mail addresses (informational) |

Artifacts: `dist/` (wheel, sdist, `.crate`, `SHA256SUMS`; rebuilt 2026-12-10 after the audit). The wheel is the Windows x86-64 build only.

### Numerical status

* Rust core vs. historical v2 golden vectors: **bitwise equal on this machine** (including the quaternion model,
  which depends on the platform's `sin`/`cos`).
* Pure-Python reference vs. Rust: agreement within tolerance (largest observed difference ≈ 4.4e-16 on the
  fixtures; a measurement, not a bound).
* Bit-for-bit equality on other operating systems / CPUs is **not claimed**. Default tests use an absolute
  tolerance of 1e-12; on GitHub Actions the golden vectors also matched **bitwise** on Linux x86-64, macOS ARM64 and macOS x86-64 (see below).

### Benchmarks

Measured on this machine only (`benchmarks/results/`, with environment files); summarized in
`docs/performance-guide.md`. Run-to-run variation up to ≈2× was observed (hybrid P/E cores). No comparison
with other noise libraries was made or claimed.

### Research archive

The read-only research archive was not modified: the SHA-256 manifest of 7 303 files (excluding build/cache
directories) taken before the work is identical to the one taken after.

### Paper patch

`paper/fgn-software-section.patch` (kept locally, git-ignored, not in the repository) applies cleanly to the article sources, the patched document builds with
`latexmk` and has no undefined references. The packages are described as *not yet published*
(`\fgnreleasedfalse`).

## Pre-release verification round (2026-12-10)

* **License / dependency audit:** `LICENSE_AUDIT.md` (engineering inventory, **not a legal opinion**; the legal profiles
  referenced by `AGENTS.md` are unconfigured templates, so no profile-driven legal review was possible). No copyleft-only
  dependency in any scope; wheel-linked crates are permissive. `THIRD_PARTY_NOTICES.md` regenerated with
  `--target all` (20 crates; it previously missed `portable-atomic*`).
* **Open licensing items for the owner:** confirm Philox provenance (no Random123 text found; the notice now says so),
  confirm the showcase renders are entirely yours to license, AI-assistance/ownership question (see audit §7).
* **Public repository audit:** scan of the tree found no e-mail addresses, credentials, unpublished manuscripts or
  unpublished manuscripts; local paths remained only in git-ignored build products (`*.pyd`, `*.pdb`) and in a
  benchmark log, which was removed (CSV and environment files are kept). `.gitignore` verified with `git check-ignore`.
  Rebuilt wheel, sdist and `.crate` pass `tools/check_artifacts.py`; the wheel was reinstalled in a clean venv and the
  98 tests pass from the extracted sdist. research-archive manifest still identical (7 303 files).
* **CI review against current official docs:** crates.io Trusted Publishing cannot do the first release (manual token
  publish first), PyPI pending publishers work for a new project, PyPI trusted publishing is not supported inside a
  called reusable workflow (the publish job is top-level, only the build is reused). Changes made: publish workflows
  gate on a version tag + `tools/check_release.py`, **no required reviewers** (single maintainer), crates workflow uses
  `rust-lang/crates-io-auth-action` (no stored token). Added jobs: oldest NumPy (1.26.4), standalone sdist build/tests
  outside the checkout, crate packaging used from a separate project, informational strict-bits golden run on every
  platform. Golden assertions were **not** weakened. Runner labels `macos-15-intel` and `ubuntu-24.04-arm` kept.
  Syntax of all five workflows parses; **none has run — status pending.**

## GitHub Actions results (https://github.com/menshikovs/factorized-noise)

Pushed without force. `e3e3402` (112 files, initial commit) exposed two real problems, fixed in `f4fd2dd`: `cargo fmt`
with the current rustfmt, and a GIL-release test whose threshold assumed fine OS timer granularity (Windows ticks at
~15.6 ms; the threshold now scales with elapsed time, and a held GIL would still give 0-1 ticks). No numerical test was
weakened. `2acb303` adds the reserved-DOI metadata.

Results on `f4fd2dd` and `2acb303` (a platform is listed as passed only if its job completed with success):

| Check | Result |
|---|---|
| Rust tests: Windows x86-64, Linux x86-64, macOS ARM64 (macos-15) | passed |
| Rust tests: macOS x86-64 (macos-15-intel) | passed on `f4fd2dd`; on `2acb303` the runner was never acquired (infrastructure, job cancelled) - **not re-run yet** |
| Golden vectors, strict bits | bitwise match on Windows, Linux x86-64, macOS ARM64, macOS x86-64 |
| Rust MSRV 1.74.1 (library) and 1.80.1 (`parallel`) | passed |
| fmt, clippy, doc, ruff, mypy | passed |
| Python 3.10-3.14 on Linux x86-64 and Windows x86-64 | passed |
| Python 3.10-3.14 on macOS ARM64 | passed (3.12 was cancelled on `f4fd2dd` and passed on `2acb303`) |
| Oldest NumPy (1.26.4), sdist standalone, crate packaging | passed |
| Wheels: windows-x86_64, linux-x86_64 (manylinux), linux-aarch64, macos-arm64, macos-x86_64, sdist | built, `2acb303` Wheels run: success |
| Wheel install smoke tests (Win 3.10/3.14, Linux 3.10/3.14, Linux ARM64 3.12, macOS x86-64 3.12, macOS ARM64 3.10/3.14) | passed |

Linux ARM64 was exercised through the wheel build and an install smoke test only, not the full Rust/Python suites.

## Cross-platform artifact fix (commit `2026245`)

The first release validation on tag `v0.1.0` (`1bfff81`) failed `tools/check_artifacts.py`: build-machine paths in the
native modules (macOS, Windows) and in the CycloneDX SBOM (all platforms).

* **Causes.** (1) `wheels.yml` built without `--remap-path-prefix`; only the local `tools/build_release.py` had it, so CI
  wheels embedded the runner's checkout, cargo registry and rustup paths in panic locations. (2) maturin embeds a
  cargo-cyclonedx SBOM whose `bom-ref`/`dependsOn` values for workspace crates are cargo package ids
  `path+file:///<absolute checkout>#name@version`. This is not configurable in maturin or cargo-cyclonedx. The old scanner
  also missed the forward-slash Windows form, so the local Windows wheel carried it unnoticed.
* **Fix.** `tools/remap_rustflags.py` is the single source of `RUSTFLAGS` for local builds and for CI, including the
  manylinux container (maturin-action forwards `RUSTFLAGS`, mounts the checkout at its host path and keeps cargo in
  `/root`). `tools/normalize_wheel.py` rewrites only the workspace ids to `path+file:///workspace/crates/...`, verifies that
  nothing else in the SBOM changed, and updates `RECORD`. Dependency identities, versions, licenses, hashes, purls and the
  graph are preserved. `tools/check_artifacts.py` keeps every earlier check and adds drive-letter and `file://` paths,
  toolchain paths under `/root`, an SBOM rule, `RECORD` verification and match context. No scanner exception was added.
  Regression tests: `tests/python/test_release_tools.py` (17).
* **Result on `2026245`:** CI 25/25 jobs and Wheels 14/14 jobs succeeded; the artifact inspection step passed for the
  Windows x86-64, Linux x86-64, Linux ARM64, macOS ARM64 and macOS x86-64 wheels and for the sdist. Locally: 115 Python tests
  passed, golden vectors bitwise, wheel install in a clean venv, `twine check` passed. No algorithm, API or numerical test changed.
* **Tag.** `v0.1.0` points to `1bfff81`, which predates this fix. `publish-pypi.yml` uses the workflow files of the tag it
  runs from, so publishing from that tag would build unchecked wheels. The tag has not been moved by this work.
* **Tag.** `v0.1.0` was moved by the owner (with the owner's consent) from `1bfff81` to `2026245` before any PyPI
  upload; release validation on the new tag passed.
* **Published state.**
  * crates.io: `factorized-noise` 0.1.0 (checksum equals the locally built `.crate`).
  * TestPyPI: 0.1.0, five wheels and the sdist; installed in a clean venv, imports and computes.
  * PyPI: 0.1.0, five wheels (Windows x86-64, Linux x86-64, Linux ARM64, macOS ARM64, macOS x86-64) and the sdist;
    installed from PyPI in a clean venv on Windows x86-64 (`ScalarNoise(42, 4).sample([0.137, 0.271, 0.419])` =
    0.2768263850384108, equal to the batch call). The four non-Windows wheels were downloaded from PyPI and passed
    `tools/check_artifacts.py`; they were not executed locally (their install smoke tests ran in CI).
  * No GitHub Release object exists.

## Pending (not run)

* **Not built or tested:** Windows ARM64, musllinux, PyPy, free-threaded CPython; Python 3.15+.
* TestPyPI/PyPI installation; docs.rs build.
* Zenodo record publication (DOI reserved only).

## Actions after the GitHub repository exists (in order)

1. `git add` / review / commit; push; create the repository **yourself** (nothing here creates one).
2. Add `repository`/`homepage`/`documentation` (Cargo) and `[project.urls]` (pyproject); make README image links
   absolute; rebuild (`python tools/build_release.py`).
3. Wait for CI (`ci.yml`, `wheels.yml`). Fix failures; investigate any quaternion golden difference numerically;
   then update this file with real results.
4. Resolve the owner items of `LICENSE_AUDIT.md` §7.
5. Create GitHub environments `testpypi`, `pypi`, `crates-io` without required reviewers.
6. Tag `v0.1.0`; run `release-validation.yml`.
7. TestPyPI: add a *pending trusted publisher*, dispatch `publish-pypi.yml` (target `testpypi`), install from TestPyPI in
   a clean venv.
8. crates.io: **manual first release** — scoped token, `cargo login` at the prompt, dry run, `cargo publish`, then revoke
   the token.
9. crates.io: configure Trusted Publishing (`publish-crates.yml`, environment `crates-io`) for later releases.
10. PyPI: add the pending trusted publisher, dispatch `publish-pypi.yml` (target `pypi`).
11. Verify installation of the public packages from a clean environment outside the repository.
12. Apply the article patch with `\fgnreleasedtrue` only now. DOI registration is your separate decision.

Details and commands: `release/RELEASE_CHECKLIST.md`.

## Honest scope notes

* v1/legacy hash conventions, Real/Complex research modes and experiment drivers are intentionally not
  included. The Octonion Tree stays rank-one.
* Procedural helpers (`fbm`, `ridged`, `turbulence`, min-max normalization) are nonlinear compositions and do
  not inherit the proved properties of the base field; this is documented.
* No Lean proof is listed or claimed as verified by this repository.
* The showcase renders in `docs/assets` come from the research code, not from this package; `gallery.png` does.
