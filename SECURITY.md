# Security Policy

## Supported versions

Only the latest released version receives fixes.

## Reporting a vulnerability

Please report suspected vulnerabilities **privately** (for example with GitHub's "Report a
vulnerability" feature on the repository's Security tab on the repository at https://github.com/menshikovs/factorized-noise) and do
not open a public issue. Include the version, platform, a minimal reproduction and the impact you
expect. You should receive an acknowledgement within a few days.

## Scope

This library is a deterministic numerical sampler. It is **not** a cryptographic library:
Philox4x32-10 is used as a counter-based generator for procedural noise, and neither the
generator nor FGN output should be used for secrets, tokens or any security purpose.

Relevant issues include memory-safety problems in the Python binding, panics or aborts on
crafted input, unbounded allocation from small inputs, and supply-chain problems in release
artifacts. The Rust core forbids `unsafe` code.
