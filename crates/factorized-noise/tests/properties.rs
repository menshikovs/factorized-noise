//! Property-based tests.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise, COORDINATE_LIMIT};
use proptest::prelude::*;

fn coordinate() -> impl Strategy<Value = f64> {
    prop_oneof![
        8 => -20.0f64..20.0,
        1 => (-20i32..20).prop_map(f64::from),
        1 => (-20i32..20, -1e-9f64..1e-9).prop_map(|(k, e)| f64::from(k) + e),
        1 => prop_oneof![Just(COORDINATE_LIMIT), Just(-COORDINATE_LIMIT), Just(0.0), Just(-0.0)],
    ]
}

fn point(max: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(coordinate(), 1..=max)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn same_seed_same_value(seed in any::<u64>(), rank in 1usize..6, p in point(12)) {
        let a = ScalarNoise::new(seed, rank).unwrap().sample(&p).unwrap();
        let b = ScalarNoise::new(seed, rank).unwrap().sample(&p).unwrap();
        prop_assert_eq!(a.to_bits(), b.to_bits());
        prop_assert!(a.is_finite());
        let q = QuaternionNoise::new(seed, rank).unwrap().sample(&p).unwrap();
        prop_assert!(q.is_finite());
        let o = OctonionNoise::new(seed).sample(&p).unwrap();
        prop_assert!(o.is_finite());
    }

    #[test]
    fn value_gradient_value_equals_sample(seed in any::<u64>(), rank in 1usize..5, p in point(10)) {
        let s = ScalarNoise::new(seed, rank).unwrap();
        let (v, g) = s.value_gradient(&p).unwrap();
        prop_assert_eq!(v.to_bits(), s.sample(&p).unwrap().to_bits());
        prop_assert_eq!(g.len(), p.len());
        prop_assert!(g.iter().all(|x| x.is_finite()));
        let o = OctonionNoise::new(seed);
        prop_assert_eq!(o.value_gradient(&p).unwrap().0.to_bits(), o.sample(&p).unwrap().to_bits());
    }

    #[test]
    fn scalar_cache_update_matches_fresh(
        seed in any::<u64>(), rank in 1usize..5,
        p in point(12), edits in prop::collection::vec((0usize..12, coordinate()), 1..40),
    ) {
        let noise = ScalarNoise::new(seed, rank).unwrap();
        let mut x = p.clone();
        let mut cache = noise.create_cache(&x).unwrap();
        for (axis, v) in edits {
            let axis = axis % x.len();
            x[axis] = v;
            cache.update(axis, v).unwrap();
        }
        let fresh = noise.sample(&x).unwrap();
        // Large-coordinate points are valid input; allow the documented drift scale.
        prop_assert!((cache.value() - fresh).abs() < 1e-9, "{} vs {}", cache.value(), fresh);
    }

    #[test]
    fn tree_caches_match_fresh_bitwise(
        seed in any::<u64>(), p in point(12),
        edits in prop::collection::vec((0usize..12, coordinate()), 1..30),
    ) {
        let q = QuaternionNoise::new(seed, 2).unwrap();
        let o = OctonionNoise::new(seed);
        let mut x = p.clone();
        let mut qc = q.create_cache(&x).unwrap();
        let mut oc = o.create_cache(&x).unwrap();
        for (axis, v) in edits {
            let axis = axis % x.len();
            x[axis] = v;
            qc.update(axis, v).unwrap();
            oc.update(axis, v).unwrap();
        }
        prop_assert_eq!(qc.value().to_bits(), q.create_cache(&x).unwrap().value().to_bits());
        prop_assert_eq!(oc.value().to_bits(), o.sample(&x).unwrap().to_bits());
    }

    #[test]
    fn batch_equals_pointwise(seed in any::<u64>(), dim in 1usize..9, count in 0usize..20, raw in prop::collection::vec(coordinate(), 160)) {
        let pts: Vec<f64> = raw.into_iter().take(count * dim).collect();
        let count = pts.len() / dim;
        let pts = &pts[..count * dim];
        let s = ScalarNoise::new(seed, 2).unwrap();
        let vals = s.sample_batch(pts, dim).unwrap();
        for i in 0..count {
            prop_assert_eq!(vals[i].to_bits(), s.sample(&pts[i * dim..(i + 1) * dim]).unwrap().to_bits());
        }
    }

    #[test]
    fn gradient_matches_finite_difference(seed in any::<u64>(), p in prop::collection::vec(-6.0f64..6.0, 1..8)) {
        // Avoid lattice-adjacent points where one-sided differences differ at the 1e-6 scale.
        prop_assume!(p.iter().all(|x| (x - x.round()).abs() > 1e-3));
        let s = ScalarNoise::new(seed, 2).unwrap();
        let (_, g) = s.value_gradient(&p).unwrap();
        for axis in 0..p.len() {
            let (mut lo, mut hi) = (p.clone(), p.clone());
            lo[axis] -= 1e-6;
            hi[axis] += 1e-6;
            let fd = (s.sample(&hi).unwrap() - s.sample(&lo).unwrap()) / 2e-6;
            prop_assert!((g[axis] - fd).abs() < 1e-6, "{} vs {}", g[axis], fd);
        }
    }

    #[test]
    fn nodes_are_zero(seed in any::<u64>(), nodes in prop::collection::vec(-1000i32..1000, 1..20)) {
        let p: Vec<f64> = nodes.iter().map(|&k| f64::from(k)).collect();
        prop_assert_eq!(ScalarNoise::new(seed, 3).unwrap().sample(&p).unwrap(), 0.0);
        prop_assert_eq!(QuaternionNoise::new(seed, 2).unwrap().sample(&p).unwrap(), 0.0);
        prop_assert_eq!(OctonionNoise::new(seed).sample(&p).unwrap(), 0.0);
    }
}
