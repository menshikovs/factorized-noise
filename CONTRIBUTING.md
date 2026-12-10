# Contributing

Thank you for your interest. This project packages a verified research implementation, so the
bar for changing numerical behaviour is high.

## Ground rules

- **Do not change algorithms, normalizations, operation order or node addressing** without a
  written justification and updated golden vectors. Golden vectors in
  `crates/factorized-noise/tests/data/golden_v2.json` come from the historical verified v2
  implementation; do not regenerate them to make a test pass.
- Do not loosen test tolerances to make tests pass; explain any new tolerance.
- Keep the Rust and Python behaviour identical: the Python package is a binding over the Rust core.
- New public API needs docs, type stubs (`python/factorized_noise/_native.pyi`) and tests.
- Procedural helpers must not alter the base field; document any nonlinear composition as such.

## Development setup

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install maturin pytest hypothesis numpy ruff mypy
maturin develop --release                            # builds the Rust extension in place
pytest tests/python
cargo test --workspace --all-features
```

## Checks before a pull request

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test --doc -p factorized-noise
ruff check . && ruff format --check .
mypy
pytest tests/python
```

Set `FGN_STRICT_BITS=1` to require bit-for-bit equality with the golden vectors (the quaternion
golden vectors are bit-exact only where they were generated: Windows x86-64).

## Licensing

Contributions are accepted under the MIT license of the code. Do not submit code you cannot
license that way, and do not include third-party material without its license.
