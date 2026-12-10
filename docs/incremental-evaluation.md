# Incremental Evaluation

When one coordinate of a point changes — a slider in an editor, a single parameter of an
optimizer, a coordinate walked one at a time — re-evaluating the whole field costs `O(n·rank)`.
A **cache** stores the intermediate state and updates the value after a coordinate edit
much faster than full recomputation.

```python
cache = noise.create_cache(point)  # O(n·rank) once
cache.update(axis=12, value=0.75)  # cheap
cache.update_many(axes=[0, 1, 0], values=[2.5, -1.5, 3.5])  # applied in order
print(cache.value, cache.point[:3])
```

| Sampler | Update cost | State |
| --- | --- | --- |
| `ScalarCache` | amortized `O(rank)` | per-rank unit product and Kahan-compensated sum |
| `QuaternionCache` | `O(rank·log n)` | a segment tree per rank |
| `OctonionCache` | `O(log n)` | one segment tree |

## Guarantees

* **Quaternion and octonion caches** recompute the edited leaf-to-root path in the same order
  and bracketing as a fresh evaluation, so after any sequence of edits their value is
  *bit-for-bit identical* to a freshly constructed cache of the final point (tested).
* **Scalar cache.** The sum is maintained incrementally with Kahan compensation, which is not
  bitwise the same as a fresh evaluation. To bound drift the cache **rebuilds itself from the
  stored coordinates after every `n` edits that actually change a coordinate** (`n` is the
  dimension). Setting a coordinate to the value it already has is a no-op and is not counted.
  `cache.rebuild()` forces a rebuild at any time. Tests compare long edit sequences (several
  rebuild periods) against fresh evaluation with a tight absolute tolerance.
* **Failure is atomic.** An invalid axis, an invalid value (NaN, ∞, out of range) or a mismatched
  batch leaves the cache exactly as it was. `update_many` validates everything before applying
  anything.
* **Cell crossing.** Updates that cross a cell boundary are handled like any other; the cache
  tracks the new cell's knots.
* **Re-initialization.** `cache.reset(point)` replaces the whole point (same dimension) and
  rebuilds; `noise.create_cache(point)` makes an independent cache. Caches hold a copy of the
  sampler parameters, so they stay valid regardless of what happens to the sampler object.

## Cost in Python

A single `update` from Python costs a few microseconds, dominated by call overhead, not by the
algorithm. To exploit the algorithmic advantage in a hot loop, batch edits with `update_many`, or
use the Rust API directly. The benchmark suites measure update cost separately from binding
overhead.
