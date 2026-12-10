//! Benchmark suite for the Rust core (`cargo bench -p factorized-noise --features parallel`).
//!
//! A dependency-free harness: each configuration is warmed up, then timed in
//! several samples of adaptively sized loops; the median ns per item is reported.
//! Output is CSV on stdout (one header line). Pass a path as the first argument
//! after `--` to also write the CSV to a file. Timings are specific to the
//! machine that produced them; see `benchmarks/README.md` for the protocol.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

struct Row {
    suite: &'static str,
    model: &'static str,
    operation: &'static str,
    dimension: usize,
    rank: usize,
    batch: usize,
    threads: &'static str,
    ns_median: f64,
    ns_min: f64,
    ns_max: f64,
    note: String,
}

/// Times `f` (which processes `items` items per call); returns (median, min, max) ns/item.
fn time<F: FnMut()>(items: usize, mut f: F) -> (f64, f64, f64) {
    // calibrate: find a loop count that takes at least ~25 ms
    let mut loops = 1usize;
    loop {
        let t = Instant::now();
        for _ in 0..loops {
            f();
        }
        if t.elapsed().as_millis() >= 25 || loops >= 1 << 24 {
            break;
        }
        loops *= 2;
    }
    let mut samples: Vec<f64> = (0..7)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..loops {
                f();
            }
            t.elapsed().as_nanos() as f64 / (loops * items) as f64
        })
        .collect();
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples[3], samples[0], samples[6])
}

fn coords(n: usize, salt: u64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let h = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ salt.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ((h >> 11) as f64 / (1u64 << 53) as f64) * 8.0 - 4.0
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn push(
    rows: &mut Vec<Row>,
    suite: &'static str,
    model: &'static str,
    operation: &'static str,
    dimension: usize,
    rank: usize,
    batch: usize,
    threads: &'static str,
    stats: (f64, f64, f64),
    note: &str,
) {
    rows.push(Row {
        suite,
        model,
        operation,
        dimension,
        rank,
        batch,
        threads,
        ns_median: stats.0,
        ns_min: stats.1,
        ns_max: stats.2,
        note: note.to_string(),
    });
}

fn main() {
    let quick = std::env::var("FGN_BENCH_QUICK").is_ok();
    let mut rows: Vec<Row> = Vec::new();
    let dims: &[usize] = if quick {
        &[3, 128]
    } else {
        &[3, 16, 128, 1024]
    };

    // ---- pointwise sample and value+gradient, scaling in dimension and rank
    for &rank in &[1usize, 4] {
        for &n in dims {
            let x = coords(n, 1);
            macro_rules! point {
                ($name:expr, $noise:expr) => {{
                    let name: &'static str = $name;
                    if name == "octonion" && rank != 1 {
                        continue;
                    }
                    let r = if name == "octonion" { 1 } else { rank };
                    let s = time(1, || {
                        black_box($noise.sample(black_box(&x)).unwrap());
                    });
                    push(&mut rows, "pointwise", name, "sample", n, r, 1, "1", s, "");
                    let mut g = vec![0.0; n];
                    let s = time(1, || {
                        black_box($noise.value_gradient_into(black_box(&x), &mut g).unwrap());
                    });
                    push(
                        &mut rows,
                        "pointwise",
                        name,
                        "value_gradient",
                        n,
                        r,
                        1,
                        "1",
                        s,
                        "",
                    );
                }};
            }
            let scalar = ScalarNoise::new(42, rank).unwrap();
            let quaternion = QuaternionNoise::new(42, rank).unwrap();
            let octonion = OctonionNoise::new(42);
            point!("scalar", scalar);
            point!("quaternion", quaternion);
            point!("octonion", octonion);
        }
    }

    // ---- rank scaling (scalar, quaternion), n = 64
    for &rank in &[1usize, 2, 4, 8, 16, 32] {
        let x = coords(64, 2);
        let scalar = ScalarNoise::new(42, rank).unwrap();
        let quaternion = QuaternionNoise::new(42, rank).unwrap();
        let s = time(1, || {
            black_box(scalar.sample(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "rank_scaling",
            "scalar",
            "sample",
            64,
            rank,
            1,
            "1",
            s,
            "",
        );
        let s = time(1, || {
            black_box(quaternion.sample(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "rank_scaling",
            "quaternion",
            "sample",
            64,
            rank,
            1,
            "1",
            s,
            "",
        );
    }

    // ---- batch sampling: sequential vs parallel, scaling in batch size
    let (bn, rank) = (16usize, 4usize);
    let batch_sizes: &[usize] = if quick {
        &[1000]
    } else {
        &[100, 1000, 10_000, 100_000]
    };
    for &count in batch_sizes {
        let pts = coords(count * bn, 3);
        let mut out = vec![0.0; count];
        let mut grads = vec![0.0; count * bn];
        macro_rules! batch {
            ($name:expr, $noise:expr, $r:expr) => {{
                let s = time(count, || {
                    $noise
                        .sample_batch_into(black_box(&pts), bn, &mut out)
                        .unwrap();
                });
                push(
                    &mut rows,
                    "batch",
                    $name,
                    "sample_batch",
                    bn,
                    $r,
                    count,
                    "1",
                    s,
                    "",
                );
                let s = time(count, || {
                    $noise
                        .value_gradient_batch_into(black_box(&pts), bn, &mut out, &mut grads)
                        .unwrap();
                });
                push(
                    &mut rows,
                    "batch",
                    $name,
                    "value_gradient_batch",
                    bn,
                    $r,
                    count,
                    "1",
                    s,
                    "",
                );
                #[cfg(feature = "parallel")]
                {
                    let s = time(count, || {
                        $noise
                            .par_sample_batch_into(black_box(&pts), bn, &mut out)
                            .unwrap();
                    });
                    push(
                        &mut rows,
                        "batch",
                        $name,
                        "sample_batch",
                        bn,
                        $r,
                        count,
                        "rayon",
                        s,
                        "global pool",
                    );
                    let s = time(count, || {
                        $noise
                            .par_value_gradient_batch_into(
                                black_box(&pts),
                                bn,
                                &mut out,
                                &mut grads,
                            )
                            .unwrap();
                    });
                    push(
                        &mut rows,
                        "batch",
                        $name,
                        "value_gradient_batch",
                        bn,
                        $r,
                        count,
                        "rayon",
                        s,
                        "global pool",
                    );
                }
            }};
        }
        let scalar = ScalarNoise::new(42, rank).unwrap();
        let quaternion = QuaternionNoise::new(42, rank).unwrap();
        let octonion = OctonionNoise::new(42);
        batch!("scalar", scalar, rank);
        batch!("quaternion", quaternion, rank);
        batch!("octonion", octonion, 1);
    }

    // ---- caches: initialization, single update, multi update, full-recompute reference
    let cache_dims: &[usize] = if quick {
        &[128, 1024]
    } else {
        &[128, 1024, 8192, 65_536]
    };
    for &n in cache_dims {
        let x = coords(n, 4);
        let rank = 4;
        let scalar = ScalarNoise::new(42, rank).unwrap();
        let quaternion = QuaternionNoise::new(42, rank).unwrap();
        let octonion = OctonionNoise::new(42);

        let s = time(1, || {
            black_box(scalar.create_cache(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "cache",
            "scalar",
            "create_cache",
            n,
            rank,
            1,
            "1",
            s,
            "",
        );
        let s = time(1, || {
            black_box(quaternion.create_cache(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "cache",
            "quaternion",
            "create_cache",
            n,
            rank,
            1,
            "1",
            s,
            "",
        );
        let s = time(1, || {
            black_box(octonion.create_cache(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "cache",
            "octonion",
            "create_cache",
            n,
            1,
            1,
            "1",
            s,
            "",
        );

        // Edits move a coordinate across cells and use different axes, so no call is a no-op.
        let edits: Vec<(usize, f64)> = (0..256)
            .map(|i| ((i * 7919) % n, ((i * 37) % 97) as f64 * 0.17 - 8.0))
            .collect();
        macro_rules! updates {
            ($name:expr, $cache:expr, $r:expr, $mem:expr) => {{
                let mut cache = $cache;
                let mut step = 0usize;
                let s = time(1, || {
                    let (a, v) = edits[step & 255];
                    step += 1;
                    cache.update(a, v + (step >> 8) as f64 * 1e-3).unwrap();
                });
                push(
                    &mut rows,
                    "cache",
                    $name,
                    "update_single",
                    n,
                    $r,
                    1,
                    "1",
                    s,
                    "",
                );
                for &k in &[10usize, 100] {
                    let batch: Vec<(usize, f64)> = (0..k).map(|i| edits[(i * 3) & 255]).collect();
                    let mut flip = 0.0f64;
                    let s = time(k, || {
                        flip += 1e-3;
                        let shifted: Vec<(usize, f64)> =
                            batch.iter().map(|&(a, v)| (a, v + flip)).collect();
                        cache.update_many(&shifted).unwrap();
                    });
                    push(
                        &mut rows,
                        "cache",
                        $name,
                        "update_many_per_edit",
                        n,
                        $r,
                        k,
                        "1",
                        s,
                        "includes building the edit list",
                    );
                }
                rows.push(Row {
                    suite: "memory",
                    model: $name,
                    operation: "cache_retained_bytes",
                    dimension: n,
                    rank: $r,
                    batch: 1,
                    threads: "1",
                    ns_median: $mem(&cache) as f64,
                    ns_min: $mem(&cache) as f64,
                    ns_max: $mem(&cache) as f64,
                    note: "bytes, not ns".to_string(),
                });
            }};
        }
        updates!(
            "scalar",
            scalar.create_cache(&x).unwrap(),
            rank,
            |c: &factorized_noise::ScalarCache| c.retained_bytes()
        );
        updates!(
            "quaternion",
            quaternion.create_cache(&x).unwrap(),
            rank,
            |c: &factorized_noise::QuaternionCache| c.retained_bytes()
        );
        updates!(
            "octonion",
            octonion.create_cache(&x).unwrap(),
            1,
            |c: &factorized_noise::OctonionCache| c.retained_bytes()
        );

        // reference: what an update costs if recomputed from scratch
        let s = time(1, || {
            black_box(scalar.sample(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "cache",
            "scalar",
            "full_recompute",
            n,
            rank,
            1,
            "1",
            s,
            "baseline for update_single",
        );
        let s = time(1, || {
            black_box(octonion.sample(black_box(&x)).unwrap());
        });
        push(
            &mut rows,
            "cache",
            "octonion",
            "full_recompute",
            n,
            1,
            1,
            "1",
            s,
            "baseline for update_single",
        );
    }

    let mut csv = String::from("suite,model,operation,dimension,rank,batch,threads,ns_per_item_median,ns_min,ns_max,note\n");
    for r in &rows {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{:.2},{:.2},{:.2},{}\n",
            r.suite,
            r.model,
            r.operation,
            r.dimension,
            r.rank,
            r.batch,
            r.threads,
            r.ns_median,
            r.ns_min,
            r.ns_max,
            r.note
        ));
    }
    print!("{csv}");
    if let Some(path) = std::env::args().skip(1).find(|a| !a.starts_with("--")) {
        std::fs::File::create(&path)
            .unwrap()
            .write_all(csv.as_bytes())
            .unwrap();
        eprintln!("wrote {path}");
    }
}
