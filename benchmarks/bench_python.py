"""Python benchmark suite: pure-Python reference vs the Rust-backed package.

Usage:  python benchmarks/bench_python.py [--quick] [--out benchmarks/results/python_bench.csv]

Timing protocol: every measurement is the median of repeated runs of a loop sized to last
at least ~20 ms; results are in the unit named by the ``unit`` column. Creating the NumPy
input arrays is timed separately (``numpy_input_creation``) and is never included in the
native-generation rows. Numbers describe one machine and one build; they are not
comparisons with other noise libraries.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))

import factorized_noise as fn  # noqa: E402
from fgn_reference import octonion as ref_oct  # noqa: E402
from fgn_reference import quaternion as ref_q  # noqa: E402
from fgn_reference import scalar as ref_s  # noqa: E402

ROWS: list[dict] = []


def measure(func, *, min_time=0.02, repeats=7, inner_hint=1):
    """Median seconds per call of ``func`` over ``repeats`` timed loops."""
    loops = max(1, inner_hint)
    while True:
        start = time.perf_counter()
        for _ in range(loops):
            func()
        if time.perf_counter() - start >= min_time or loops >= 1 << 22:
            break
        loops *= 2
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(loops):
            func()
        samples.append((time.perf_counter() - start) / loops)
    return statistics.median(samples), min(samples), max(samples)


def record(suite, op, impl, unit, stats, scale=1.0, **params):
    median, low, high = (v * scale for v in stats)
    ROWS.append(
        {
            "suite": suite,
            "operation": op,
            "implementation": impl,
            "unit": unit,
            "median": f"{median:.4f}",
            "min": f"{low:.4f}",
            "max": f"{high:.4f}",
            **{
                k: params.get(k, "")
                for k in ("model", "dimension", "rank", "batch", "threads", "note")
            },
        }
    )
    print(
        f"{suite:12s} {op:26s} {impl:14s} {params.get('model', ''):10s} n={params.get('dimension', '')!s:>6} "
        f"r={params.get('rank', '')!s:>3} b={params.get('batch', '')!s:>7} t={params.get('threads', '')!s:>4}"
        f"  {median:12.3f} {unit}"
    )


def environment():
    def run(*cmd):
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, cwd=ROOT, timeout=10
            ).stdout.strip()
        except Exception:
            return ""

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "factorized_noise": fn.__version__,
        "cpu_count": __import__("os").cpu_count(),
        "git_head": run("git", "rev-parse", "--verify", "-q", "HEAD")
        or "none (no commit yet or git unavailable)",
        "git_dirty": bool(run("git", "status", "--porcelain")),
        "rustc": run("rustc", "--version") or "unavailable",
        "build_profile": __import__("os").environ.get("FGN_BUILD_PROFILE", "not recorded"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" / "python_bench.csv"))
    args = ap.parse_args()
    quick = args.quick
    rng = np.random.default_rng(12345)

    models = {
        "scalar": (lambda r: fn.ScalarNoise(42, r), lambda x, r: ref_s.sample(x, 42, r)),
        "quaternion": (lambda r: fn.QuaternionNoise(42, r), lambda x, r: ref_q.sample(x, 42, r)),
        "octonion": (
            lambda r: fn.OctonionNoise(42),
            lambda x, r: ref_oct.OctonionTree(len(x), 42).value(x),
        ),
    }

    # 1. pointwise: pure-Python reference vs Rust-backed package (call overhead included)
    for model, (make, ref) in models.items():
        for n in [3, 32] if quick else [3, 16, 128, 1024]:
            rank = 1 if model == "octonion" else 4
            noise = make(rank)
            x = (rng.random(n) * 8 - 4).tolist()
            xa = np.asarray(x)
            reps = 1 if n >= 128 else 5
            ref_stats = measure(
                lambda x=x, rank=rank, ref=ref: ref(x, rank),
                min_time=0.0 if n >= 128 else 0.05,
                repeats=3 if n >= 128 else 7,
            )
            record(
                "pointwise",
                "sample",
                "python-ref",
                "us",
                ref_stats,
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            record(
                "pointwise",
                "sample[list]",
                "rust-backed",
                "us",
                measure(lambda: noise.sample(x)),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            record(
                "pointwise",
                "sample[ndarray]",
                "rust-backed",
                "us",
                measure(lambda: noise.sample(xa)),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            record(
                "pointwise",
                "value_gradient",
                "rust-backed",
                "us",
                measure(lambda: noise.value_gradient(xa)),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            _ = reps

    # 2. Python binding overhead: the cheapest possible call
    noise1 = fn.ScalarNoise(42, 1)
    record(
        "overhead",
        "sample n=1 (list)",
        "rust-backed",
        "us",
        measure(lambda: noise1.sample([0.5])),
        1e6,
        model="scalar",
        dimension=1,
        rank=1,
        note="dominated by argument conversion and call overhead; compare with the Rust bench",
    )
    p1 = np.array([0.5])
    record(
        "overhead",
        "sample n=1 (ndarray)",
        "rust-backed",
        "us",
        measure(lambda: noise1.sample(p1)),
        1e6,
        model="scalar",
        dimension=1,
        rank=1,
    )
    record("overhead", "no-op python call", "python", "us", measure(lambda: len([0.5])), 1e6)

    # 3. batch: Python loop of pointwise calls vs one native batch call; numpy creation reported separately
    n, rank = 16, 4
    for count in [1000] if quick else [100, 1000, 10_000, 100_000]:
        create = measure(lambda: rng.random((count, n)), min_time=0.01)
        record(
            "batch",
            "numpy_input_creation",
            "numpy",
            "ns/point",
            create,
            1e9 / count,
            dimension=n,
            batch=count,
            note="excluded from all native-generation rows",
        )
        pts = rng.random((count, n)) * 8 - 4
        noise = fn.ScalarNoise(42, rank)
        if count <= 10_000:
            rows = pts.tolist()
            loop = measure(lambda: [noise.sample(r) for r in rows], min_time=0.0, repeats=3)
            record(
                "batch",
                "python_loop_of_sample",
                "rust-backed",
                "ns/point",
                loop,
                1e9 / count,
                model="scalar",
                dimension=n,
                rank=rank,
                batch=count,
                threads=1,
            )
        if count <= 1000:
            rows = pts.tolist()
            refs = measure(
                lambda: [ref_s.sample(r, 42, rank) for r in rows], min_time=0.0, repeats=3
            )
            record(
                "batch",
                "python_loop_of_sample",
                "python-ref",
                "ns/point",
                refs,
                1e9 / count,
                model="scalar",
                dimension=n,
                rank=rank,
                batch=count,
                threads=1,
            )
        for threads in (1, 2, 4, None):
            label = "all" if threads is None else threads
            record(
                "batch",
                "sample_batch",
                "rust-backed",
                "ns/point",
                measure(lambda t=threads: noise.sample_batch(pts, threads=t), min_time=0.05),
                1e9 / count,
                model="scalar",
                dimension=n,
                rank=rank,
                batch=count,
                threads=label,
            )
        record(
            "batch",
            "value_gradient_batch",
            "rust-backed",
            "ns/point",
            measure(lambda: noise.value_gradient_batch(pts, threads=1), min_time=0.05),
            1e9 / count,
            model="scalar",
            dimension=n,
            rank=rank,
            batch=count,
            threads=1,
        )

    # 4. scaling with dimension and rank (batch of 2000 points, single thread)
    count = 2000
    for n in [8, 64] if quick else [4, 16, 64, 256, 1024, 4096]:
        pts = rng.random((count, n)) * 8 - 4
        for model in ("scalar", "quaternion", "octonion"):
            noise = models[model][0](4)
            record(
                "dim_scaling",
                "sample_batch",
                "rust-backed",
                "ns/point",
                measure(lambda: noise.sample_batch(pts, threads=1), min_time=0.05, repeats=5),
                1e9 / count,
                model=model,
                dimension=n,
                rank=1 if model == "octonion" else 4,
                batch=count,
                threads=1,
            )
    pts = rng.random((count, 32)) * 8 - 4
    for rank in [1, 4] if quick else [1, 2, 4, 8, 16, 32, 64]:
        for model in ("scalar", "quaternion"):
            noise = models[model][0](rank)
            record(
                "rank_scaling",
                "sample_batch",
                "rust-backed",
                "ns/point",
                measure(lambda: noise.sample_batch(pts, threads=1), min_time=0.05, repeats=5),
                1e9 / count,
                model=model,
                dimension=32,
                rank=rank,
                batch=count,
                threads=1,
            )

    # 5. incremental caches (Python call overhead included)
    for n in [128, 1024] if quick else [128, 1024, 8192, 65536]:
        x = rng.random(n) * 8 - 4
        for model in ("scalar", "quaternion", "octonion"):
            rank = 1 if model == "octonion" else 4
            noise = models[model][0](rank)
            record(
                "cache",
                "create_cache",
                "rust-backed",
                "us",
                measure(lambda: noise.create_cache(x), min_time=0.05, repeats=3),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            cache = noise.create_cache(x)
            record(
                "cache",
                "memory_retained",
                "rust-backed",
                "bytes",
                (cache.nbytes,) * 3,
                1.0,
                model=model,
                dimension=n,
                rank=rank,
                note="cache.nbytes",
            )
            counter = [0]

            def edit(cache=cache, n=n, counter=counter):
                counter[0] += 1
                cache.update(
                    (counter[0] * 7919) % n,
                    ((counter[0] * 37) % 97) * 0.17 - 8.0 + counter[0] * 1e-6,
                )

            record(
                "cache",
                "update_single",
                "rust-backed",
                "us",
                measure(edit, repeats=5),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            axes = np.arange(50) * 3 % n
            vals = rng.random(50) * 4

            def multi(cache=cache, axes=axes, vals=vals, counter=counter):
                counter[0] += 1
                cache.update_many(axes, vals + counter[0] * 1e-6)

            record(
                "cache",
                "update_many_50",
                "rust-backed",
                "us",
                measure(multi, repeats=5),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
            )
            record(
                "cache",
                "full_recompute_sample",
                "rust-backed",
                "us",
                measure(lambda: noise.sample(x), min_time=0.03, repeats=5),
                1e6,
                model=model,
                dimension=n,
                rank=rank,
                note="baseline for update_single",
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(ROWS[0].keys()))
        writer.writeheader()
        writer.writerows(ROWS)
    out.with_suffix(".env.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    print(f"\nwrote {out} ({len(ROWS)} rows)")


if __name__ == "__main__":
    main()
