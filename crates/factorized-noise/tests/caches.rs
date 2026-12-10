//! Incremental caches against full recomputation.

use factorized_noise::{Error, OctonionNoise, QuaternionNoise, ScalarNoise, COORDINATE_LIMIT};

fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 11
}
fn unit(state: &mut u64) -> f64 {
    lcg(state) as f64 / (1u64 << 53) as f64
}

#[test]
fn scalar_cache_tracks_fresh_evaluation_over_long_sequences() {
    for (n, rank) in [(1usize, 1usize), (3, 2), (64, 4), (257, 2)] {
        let noise = ScalarNoise::new(9, rank).unwrap();
        let mut rng = 1234u64 + n as u64;
        let mut x: Vec<f64> = (0..n).map(|_| unit(&mut rng) * 8.0 - 4.0).collect();
        let mut cache = noise.create_cache(&x).unwrap();
        let mut worst = 0.0f64;
        for step in 0..30_000 {
            let axis = (lcg(&mut rng) % n as u64) as usize;
            let v = unit(&mut rng) * 20.0 - 10.0;
            x[axis] = v;
            cache.update(axis, v).unwrap();
            if step % 97 == 0 {
                worst = worst.max((cache.value() - noise.sample(&x).unwrap()).abs());
            }
        }
        assert!(worst < 1e-11, "n={n} rank={rank}: worst drift {worst:e}");
        assert_eq!(cache.point(), &x[..]);
    }
}

#[test]
fn tree_caches_are_bit_identical_to_fresh_construction() {
    let mut rng = 77u64;
    for n in [1usize, 2, 3, 5, 8, 17, 100] {
        let q = QuaternionNoise::new(4, 2).unwrap();
        let o = OctonionNoise::new(4);
        let mut x: Vec<f64> = (0..n).map(|_| unit(&mut rng) * 6.0 - 3.0).collect();
        let mut qc = q.create_cache(&x).unwrap();
        let mut oc = o.create_cache(&x).unwrap();
        for _ in 0..500 {
            let axis = (lcg(&mut rng) % n as u64) as usize;
            let v = unit(&mut rng) * 12.0 - 6.0;
            x[axis] = v;
            qc.update(axis, v).unwrap();
            oc.update(axis, v).unwrap();
        }
        assert_eq!(
            qc.value().to_bits(),
            q.create_cache(&x).unwrap().value().to_bits(),
            "quaternion n={n}"
        );
        assert_eq!(
            oc.value().to_bits(),
            o.sample(&x).unwrap().to_bits(),
            "octonion n={n}"
        );
        assert!((qc.value() - q.sample(&x).unwrap()).abs() < 1e-12);
        assert!((oc.unmarked_norm_squared() - 1.0).abs() < 1e-12);
    }
}

#[test]
fn update_many_equals_sequential_updates() {
    let x: Vec<f64> = (0..20).map(|i| i as f64 * 0.31 - 3.0).collect();
    let edits = [
        (0usize, 2.5),
        (7, -1.25),
        (0, 3.5),
        (19, 9.0),
        (7, -1.25),
        (3, 0.0),
    ];
    let s = ScalarNoise::new(3, 3).unwrap();
    let (mut a, mut b) = (s.create_cache(&x).unwrap(), s.create_cache(&x).unwrap());
    a.update_many(&edits).unwrap();
    for &(i, v) in &edits {
        b.update(i, v).unwrap();
    }
    assert_eq!(a.value().to_bits(), b.value().to_bits());
    let q = QuaternionNoise::new(3, 2).unwrap();
    let (mut a, mut b) = (q.create_cache(&x).unwrap(), q.create_cache(&x).unwrap());
    a.update_many(&edits).unwrap();
    for &(i, v) in &edits {
        b.update(i, v).unwrap();
    }
    assert_eq!(a.value().to_bits(), b.value().to_bits());
    let o = OctonionNoise::new(3);
    let (mut a, mut b) = (o.create_cache(&x).unwrap(), o.create_cache(&x).unwrap());
    a.update_many(&edits).unwrap();
    for &(i, v) in &edits {
        b.update(i, v).unwrap();
    }
    assert_eq!(a.value().to_bits(), b.value().to_bits());
    // empty batch is a no-op
    let before = a.value();
    a.update_many(&[]).unwrap();
    assert_eq!(before, a.value());
}

#[test]
fn failed_updates_leave_every_cache_unchanged() {
    let x = [0.25, -0.75, 1.5];
    let outside = COORDINATE_LIMIT + 1.0;
    let mut s = ScalarNoise::new(7, 2).unwrap().create_cache(&x).unwrap();
    let mut q = QuaternionNoise::new(7, 2)
        .unwrap()
        .create_cache(&x)
        .unwrap();
    let mut o = OctonionNoise::new(7).create_cache(&x).unwrap();
    let (sv, qv, ov) = (s.value(), q.value(), o.value());
    assert!(matches!(
        s.update(3, 0.0),
        Err(Error::AxisOutOfBounds {
            axis: 3,
            dimension: 3
        })
    ));
    assert!(matches!(
        q.update(99, 0.0),
        Err(Error::AxisOutOfBounds { .. })
    ));
    assert!(matches!(
        o.update(3, 0.0),
        Err(Error::AxisOutOfBounds { .. })
    ));
    assert!(matches!(
        s.update(0, f64::NAN),
        Err(Error::NonFiniteCoordinate { .. })
    ));
    assert!(matches!(
        q.update(1, f64::INFINITY),
        Err(Error::NonFiniteCoordinate { .. })
    ));
    assert!(matches!(
        o.update(2, outside),
        Err(Error::CoordinateOutOfRange { .. })
    ));
    // atomic batches: a late invalid edit prevents the early valid ones
    assert!(s.update_many(&[(0, 0.6), (2, outside)]).is_err());
    assert!(q.update_many(&[(0, 0.6), (5, 0.0)]).is_err());
    assert!(o.update_many(&[(0, 0.6), (1, f64::NAN)]).is_err());
    assert_eq!((sv, qv, ov), (s.value(), q.value(), o.value()));
    assert_eq!(s.point(), &x);
    assert_eq!(q.point(), &x);
    assert_eq!(o.point(), &x);
}

#[test]
fn scalar_rebuilds_after_dimension_many_actual_edits() {
    // After exactly `n` actual changes the state equals a freshly built cache
    // bit for bit; unchanged assignments do not count.
    let noise = ScalarNoise::new(21, 3).unwrap();
    let x = [-1.25, 2.25, -0.5];
    let mut cache = noise.create_cache(&x).unwrap();
    cache.update(1, 2.25).unwrap(); // unchanged: no edit counted
    cache.update(0, -1.0625).unwrap(); // edit 1
    cache
        .update_many(&[(0, -1.0625), (1, 2.75), (0, -1.375)])
        .unwrap(); // edits 2 and 3 (first is a no-op)
    let fresh = noise.create_cache(&[-1.375, 2.75, -0.5]).unwrap();
    assert_eq!(cache.value().to_bits(), fresh.value().to_bits());
}

#[test]
fn reset_and_rebuild() {
    let noise = ScalarNoise::new(5, 2).unwrap();
    let a = [0.1, 0.2, 0.3];
    let b = [1.1, -2.2, 3.3];
    let mut cache = noise.create_cache(&a).unwrap();
    cache.update(0, 4.4).unwrap();
    cache.reset(&b).unwrap();
    assert_eq!(
        cache.value().to_bits(),
        noise.create_cache(&b).unwrap().value().to_bits()
    );
    assert_eq!(cache.point(), &b);
    assert_eq!(cache.dimension(), 3);
    let before = cache.value();
    assert!(matches!(
        cache.reset(&[1.0, 2.0]),
        Err(Error::DimensionMismatch {
            expected: 3,
            actual: 2
        })
    ));
    assert!(cache.reset(&[1.0, f64::NAN, 2.0]).is_err());
    assert_eq!(cache.value().to_bits(), before.to_bits());
    assert_eq!(cache.point(), &b);
    cache.rebuild();
    assert!((cache.value() - before).abs() < 1e-14);

    let q = QuaternionNoise::new(5, 2).unwrap();
    let mut qc = q.create_cache(&a).unwrap();
    qc.reset(&b).unwrap();
    assert_eq!(
        qc.value().to_bits(),
        q.create_cache(&b).unwrap().value().to_bits()
    );
    assert!(qc.reset(&[1.0]).is_err());
    let o = OctonionNoise::new(5);
    let mut oc = o.create_cache(&a).unwrap();
    oc.reset(&b).unwrap();
    assert_eq!(oc.value().to_bits(), o.sample(&b).unwrap().to_bits());
    assert!(oc.reset(&[1.0]).is_err());
    assert!(oc.retained_bytes() > 0 && qc.retained_bytes() > 0 && cache.retained_bytes() > 0);
}

#[test]
fn caches_accept_the_dimension_and_domain_extremes() {
    let x = vec![COORDINATE_LIMIT, -COORDINATE_LIMIT, 0.5];
    assert!(ScalarNoise::new(1, 1)
        .unwrap()
        .create_cache(&x)
        .unwrap()
        .value()
        .is_finite());
    assert!(QuaternionNoise::new(1, 1)
        .unwrap()
        .create_cache(&x)
        .unwrap()
        .value()
        .is_finite());
    assert!(OctonionNoise::new(1)
        .create_cache(&x)
        .unwrap()
        .value()
        .is_finite());
    assert!(ScalarNoise::new(1, 1).unwrap().create_cache(&[]).is_err());
    assert!(OctonionNoise::new(1).create_cache(&[f64::NAN]).is_err());
}

#[test]
fn single_coordinate_edits_of_a_wide_cache() {
    let n = 4096;
    let noise = ScalarNoise::new(2, 2).unwrap();
    let mut x: Vec<f64> = (0..n).map(|i| (i % 17) as f64 * 0.21).collect();
    let mut cache = noise.create_cache(&x).unwrap();
    for (axis, v) in [(0usize, 0.9), (4095, 1.7), (2048, -3.1)] {
        x[axis] = v;
        cache.update(axis, v).unwrap();
    }
    assert!((cache.value() - noise.sample(&x).unwrap()).abs() < 1e-12);
}
