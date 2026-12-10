//! Analytical gradients versus central differences, and derivative continuity.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise};

type Field = Box<dyn Fn(&[f64]) -> f64>;
type FieldGrad = Box<dyn Fn(&[f64]) -> (f64, Vec<f64>)>;

fn models(seed: u64, rank: usize) -> Vec<(String, Field, FieldGrad)> {
    let s = ScalarNoise::new(seed, rank).unwrap();
    let q = QuaternionNoise::new(seed, rank).unwrap();
    let o = OctonionNoise::new(seed);
    vec![
        (
            format!("scalar r{rank}"),
            Box::new(move |p: &[f64]| s.sample(p).unwrap()) as Field,
            Box::new(move |p: &[f64]| s.value_gradient(p).unwrap()) as FieldGrad,
        ),
        (
            format!("quaternion r{rank}"),
            Box::new(move |p: &[f64]| q.sample(p).unwrap()),
            Box::new(move |p: &[f64]| q.value_gradient(p).unwrap()),
        ),
        (
            "octonion".to_string(),
            Box::new(move |p: &[f64]| o.sample(p).unwrap()),
            Box::new(move |p: &[f64]| o.value_gradient(p).unwrap()),
        ),
    ]
}

#[test]
fn analytic_gradient_matches_central_differences() {
    let points: Vec<Vec<f64>> = vec![
        vec![0.137, 0.271, 0.419],
        vec![-3.125, 2.25, -0.5, 0.0625, 5.4],
        (0..16).map(|i| (i as f64) * 0.37 - 2.9).collect(),
        (0..33)
            .map(|i| ((i * 7919) % 101) as f64 / 13.0 - 3.0)
            .collect(),
        vec![0.25],
    ];
    let h = 1e-6;
    for rank in [1usize, 3] {
        for (name, field, grad) in models(0xfe12_45db_cade_7801, rank) {
            for p in &points {
                let (v, g) = grad(p);
                assert_eq!(
                    v.to_bits(),
                    field(p).to_bits(),
                    "{name}: value of value_gradient == sample"
                );
                for axis in 0..p.len() {
                    let (mut lo, mut hi) = (p.clone(), p.clone());
                    lo[axis] -= h;
                    hi[axis] += h;
                    let fd = (field(&hi) - field(&lo)) / (2.0 * h);
                    assert!(
                        (g[axis] - fd).abs() < 5e-8,
                        "{name} n={} axis {axis}: {} vs {fd}",
                        p.len(),
                        g[axis]
                    );
                }
            }
        }
    }
}

#[test]
fn gradient_is_continuous_across_cell_boundaries() {
    for (name, _field, grad) in models(5, 2) {
        for b in [0.0f64, 1.0, -2.0, 9.0] {
            let eps = 1e-7;
            let (_, gl) = grad(&[b - eps, 0.43, -0.17]);
            let (_, gr) = grad(&[b + eps, 0.43, -0.17]);
            for (l, r) in gl.iter().zip(&gr) {
                assert!((l - r).abs() < 1e-4, "{name} boundary {b}: {l} vs {r}");
            }
        }
    }
}

#[test]
fn gradient_on_the_lattice_matches_one_sided_limits() {
    // At a node the gradient is the (continuous) limit from both sides.
    for (name, _f, grad) in models(8, 2) {
        let node = [2.0, -1.0, 4.0];
        let (v, g) = grad(&node);
        assert_eq!(v, 0.0, "{name}");
        for axis in 0..3 {
            let mut near = node;
            near[axis] += 1e-9;
            let (_, gn) = grad(&near);
            assert!((g[axis] - gn[axis]).abs() < 1e-6, "{name} axis {axis}");
        }
    }
}

#[test]
fn gradient_into_equals_allocating_gradient() {
    let s = ScalarNoise::new(2, 4).unwrap();
    let p: Vec<f64> = (0..40).map(|i| i as f64 * 0.11 - 1.0).collect();
    let (v, g) = s.value_gradient(&p).unwrap();
    let mut out = vec![9.0; p.len()];
    let v2 = s.value_gradient_into(&p, &mut out).unwrap();
    assert_eq!(v.to_bits(), v2.to_bits());
    assert_eq!(g, out);
    assert_eq!(s.gradient(&p).unwrap(), g);
}
