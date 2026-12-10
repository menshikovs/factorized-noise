# Reproducibility and citation

This package is the software companion of the article *Factorized Gradient Noise: Algorithms, Applications and
Mathematical Foundations* (A. Meņšikovs, version 1.0). The article, its LaTeX sources, figures, data and build
instructions are distributed as a separate archive with the article. They are not part of this repository or of the
published packages.

## Article DOI

Zenodo DOI [10.5281/zenodo.25058208](https://doi.org/10.5281/zenodo.25058208) is **reserved** for the article. The record is **not yet published**, so the
DOI does not resolve until the owner publishes it. Nothing in this repository claims that the article is published.
After publication, the README badge (currently commented out) and the status wording are updated.

## Reproducing the software results

| Item | How | Where |
|---|---|---|
| Golden vectors (bitwise against the historical v2 implementation) | `FGN_STRICT_BITS=1 cargo test -p factorized-noise --all-features` | `crates/factorized-noise/tests/data/golden_v2.json`, regenerate with `tools/generate_golden.py` |
| Python tests | `pytest tests/python` | `tests/python` |
| Benchmarks | scripts in `benchmarks/` | `benchmarks/results/*.csv` with `*.env.json` |
| Showcase renders | `examples/showcase` | `docs/assets/showcase_renders.sha256` |

Measured results are produced by the checked-in scripts. Idealized ensemble predictions in the article are kept distinct
from seeded measurements here. Python and Rust use the same Philox4x32-10 addressing, hash conventions and coordinate
domains; the tests compare both implementations over identical structured gradients.

## Platforms

Golden vectors match bitwise on Windows x86-64, Linux x86-64, macOS ARM64 and macOS x86-64 in the continuous
integration runs of this repository. Other platforms, compilers and math libraries are tested to a tolerance of 1e-12
only. See [Numerical guarantees](numerical-guarantees.md). Timings vary by machine; compare the recorded environment
files.

## Citing

Cite the article and the software separately. [`CITATION.cff`](../CITATION.cff) holds both records, and the README has
BibTeX entries. Software version 0.1.0 is published on PyPI and crates.io (git tag `v0.1.0`).
