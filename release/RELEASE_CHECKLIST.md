# Release process (single maintainer)

Nothing in this repository publishes automatically. Publishing workflows run only by manual dispatch from a
version tag; the dispatch itself is the approval step (no second reviewer is required or configured). Never put
a token into the repository, a log, a shell history or a chat. Items are ticked only after you have checked them.

## 0. One-time preparation (owner)

- [x] GitHub repository: https://github.com/menshikovs/factorized-noise (metadata, README links and image URLs already point to it;
      README images use `raw.githubusercontent.com/.../main/...`, so they render on PyPI/crates.io once `main` is pushed).
- [ ] The unpublished article patch (`paper/`) is kept **out of the repository** (git-ignored); keep it locally.
- [ ] Confirm Philox provenance and the licensing split described in `LICENSE_AUDIT.md` (items marked *owner*).
- [ ] Create GitHub environments `testpypi`, `pypi`, `crates-io` **without** required reviewers.

## 1. First commit and CI

- [ ] `git add` / review `git status` (nothing from `.venv`, `target`, `dist`, `*.pyd`, `*.pdb`), commit, push to a branch or `main`.
- [ ] Wait for `CI` (`ci.yml`) and `Wheels` (`wheels.yml`) on every platform. Until a job has actually run it is *pending*.

## 2. Fix what CI finds

- [ ] Quaternion golden vectors on Linux/macOS: the default run uses tolerance 1e-12 and the strict-bits step is
      informational. If either differs, find the numerical cause (libm `sin`/`cos`, FMA contraction) and document it;
      **do not** loosen the golden assertions.
- [ ] Repeat until green; update `RELEASE_READINESS.md` to reflect real results only.

## 3. Release candidate

- [ ] Versions agree (`python tools/check_release.py`), `CHANGELOG.md` has the release date.
- [ ] Tag `v0.1.0` (or `v0.1.0rc1` style only if you also change the crate/package version consistently).
- [ ] `release-validation.yml` passes: wheels + sdist + twine check + artifact inspection + `cargo package`/dry-run.
- [ ] Locally (optional): `python tools/build_release.py`; inspect the member lists.

## 4. TestPyPI

- [ ] On test.pypi.org add a **pending trusted publisher**: project `factorized-noise`, your owner/repo,
      workflow `publish-pypi.yml`, environment `testpypi`.
- [ ] Run `Publish to PyPI` from the tag with target `testpypi`.
- [ ] In a clean venv outside the source tree:
      `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ factorized-noise`
      then run the smoke test (import, `ScalarNoise(7, 4).sample([.137,.271,.419])`).

## 5. First crates.io release (manual — trusted publishing cannot do the first one)

- [ ] Re-check the name: `curl -s -o /dev/null -w "%{http_code}\n" https://crates.io/api/v1/crates/factorized-noise` must be `404`.
- [ ] Create a scoped API token on crates.io (scopes `publish-new`, `publish-update`, crate pattern `factorized-noise`).
- [ ] On the clean tagged checkout: `cargo login` (it prompts; paste the token at the prompt so it never enters your shell history).
- [ ] `cargo publish --dry-run -p factorized-noise`, then `cargo publish -p factorized-noise`. A version can never be overwritten, only yanked.
- [ ] Afterwards revoke the token on crates.io (or let it expire) and run `cargo logout`.

## 6. Trusted Publishing for later Rust releases

- [ ] crates.io → crate settings → Trusted Publishing: owner, repository, workflow `publish-crates.yml`, environment `crates-io`.
- [ ] Future releases: dispatch `Publish to crates.io` from the tag (dry run first). It uses `rust-lang/crates-io-auth-action`; no secret is stored.

## 7. PyPI

- [ ] On pypi.org add a **pending trusted publisher**: project `factorized-noise`, same owner/repo, workflow `publish-pypi.yml`, environment `pypi`.
- [ ] Re-check the name: `https://pypi.org/pypi/factorized-noise/json` must be `404`.
- [ ] Run `Publish to PyPI` from the tag with target `pypi`. (The pending publisher becomes a normal publisher on first upload.)

## 8. Verify the public packages

- [ ] Clean venv, **outside** the repository: `pip install factorized-noise`; import; run an example; `pip download` the sdist and build it.
- [ ] Clean Cargo project: `cargo add factorized-noise`; run the README example; check docs.rs built successfully.
- [ ] Create the GitHub release from the tag; attach artifacts and `SHA256SUMS`.

## 9. After publication

- [ ] Set `\fgnreleasedtrue` in the article patch (`paper/`) and apply it; only now state that the packages are publicly available.
- [ ] Update README/`RELEASE_READINESS.md` status; DOI/Zenodo registration is your separate decision.

## Artifact inspection (before every upload)

`python tools/check_artifacts.py dist` checks for forbidden names (private archives, manuscripts, credentials, bytecode,
build products), local paths and secrets. It is an aid, not a substitute for reading the member lists.
