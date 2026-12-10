//! Numerical contract: input validation, limits, lattice behaviour, reproducibility.

use factorized_noise::{
    Error, OctonionNoise, QuaternionNoise, ScalarNoise, COORDINATE_LIMIT, MAX_DIMENSION, MAX_RANK,
};

type Sampler = Box<dyn Fn(&[f64]) -> Result<f64, Error>>;

fn samplers() -> Vec<(&'static str, Sampler)> {
    let s = ScalarNoise::new(11, 3).unwrap();
    let q = QuaternionNoise::new(11, 2).unwrap();
    let o = OctonionNoise::new(11);
    vec![
        ("scalar", Box::new(move |p: &[f64]| s.sample(p))),
        ("quaternion", Box::new(move |p: &[f64]| q.sample(p))),
        ("octonion", Box::new(move |p: &[f64]| o.sample(p))),
    ]
}

#[test]
fn rank_validation() {
    assert_eq!(ScalarNoise::new(0, 0).unwrap_err(), Error::ZeroRank);
    assert_eq!(QuaternionNoise::new(0, 0).unwrap_err(), Error::ZeroRank);
    assert_eq!(
        ScalarNoise::new(0, MAX_RANK + 1).unwrap_err(),
        Error::RankTooLarge { rank: MAX_RANK + 1 }
    );
    assert_eq!(
        QuaternionNoise::new(0, usize::MAX).unwrap_err(),
        Error::RankTooLarge { rank: usize::MAX }
    );
    assert!(ScalarNoise::new(0, MAX_RANK).is_ok());
    assert_eq!(OctonionNoise::new(5).rank(), 1);
}

#[test]
fn invalid_points_are_typed_errors_for_every_model() {
    for (name, f) in samplers() {
        assert_eq!(f(&[]).unwrap_err(), Error::EmptyPoint, "{name}");
        assert!(
            matches!(
                f(&[0.1, f64::NAN]),
                Err(Error::NonFiniteCoordinate { axis: 1, .. })
            ),
            "{name}"
        );
        assert!(
            matches!(
                f(&[f64::INFINITY]),
                Err(Error::NonFiniteCoordinate { axis: 0, .. })
            ),
            "{name}"
        );
        assert!(
            matches!(
                f(&[f64::NEG_INFINITY, 0.0]),
                Err(Error::NonFiniteCoordinate { axis: 0, .. })
            ),
            "{name}"
        );
        let beyond = COORDINATE_LIMIT.next_up_compat();
        assert!(
            matches!(
                f(&[0.0, 0.0, beyond]),
                Err(Error::CoordinateOutOfRange { axis: 2, .. })
            ),
            "{name}"
        );
        assert!(
            matches!(
                f(&[-COORDINATE_LIMIT - 1.0]),
                Err(Error::CoordinateOutOfRange { .. })
            ),
            "{name}"
        );
        assert!(
            matches!(f(&[1e300]), Err(Error::CoordinateOutOfRange { .. })),
            "{name}"
        );
        let too_many = vec![0.5; MAX_DIMENSION + 1];
        assert!(
            matches!(f(&too_many), Err(Error::DimensionTooLarge { .. })),
            "{name}"
        );
        // The documented limits themselves are admitted.
        assert!(
            f(&[COORDINATE_LIMIT, -COORDINATE_LIMIT])
                .unwrap()
                .is_finite(),
            "{name}"
        );
        assert!(f(&vec![0.5; MAX_DIMENSION]).unwrap().is_finite(), "{name}");
    }
}

trait NextUp {
    fn next_up_compat(self) -> f64;
}
impl NextUp for f64 {
    fn next_up_compat(self) -> f64 {
        f64::from_bits(self.to_bits() + 1)
    }
}

#[test]
fn field_is_zero_on_lattice_nodes() {
    for (name, f) in samplers() {
        for point in [
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, -2.0, 3.0, 4.0],
            vec![-7.0, 5.0],
            vec![COORDINATE_LIMIT, -COORDINATE_LIMIT, 3.0],
        ] {
            assert_eq!(f(&point).unwrap(), 0.0, "{name} at {point:?}");
        }
    }
}

#[test]
fn values_are_continuous_across_cell_boundaries() {
    for (name, f) in samplers() {
        for boundary in [0.0, 1.0, -3.0, 17.0] {
            let eps = 1e-9;
            let left = f(&[boundary - eps, 0.37, 0.61]).unwrap();
            let mid = f(&[boundary, 0.37, 0.61]).unwrap();
            let right = f(&[boundary + eps, 0.37, 0.61]).unwrap();
            assert!(
                (left - mid).abs() < 1e-7 && (right - mid).abs() < 1e-7,
                "{name} {boundary}"
            );
        }
    }
}

#[test]
fn bracketing_places_exact_integers_in_the_upper_cell() {
    // Same value computed from x = 2.0 exactly and from the lower-cell limit
    // (continuity), and the sign of -0.0 does not matter.
    let n = ScalarNoise::new(3, 2).unwrap();
    assert_eq!(
        n.sample(&[-0.0, 0.5]).unwrap(),
        n.sample(&[0.0, 0.5]).unwrap()
    );
    let below = n.sample(&[2.0 - 1e-15, 0.5]).unwrap();
    let at = n.sample(&[2.0, 0.5]).unwrap();
    assert!((below - at).abs() < 1e-12);
}

#[test]
fn seed_reproducibility_and_seed_sensitivity() {
    let p = [0.137, 0.271, 0.419, 3.3];
    for seed in [0u64, 1, 42, u64::MAX] {
        let a = ScalarNoise::new(seed, 3).unwrap();
        let b = ScalarNoise::new(seed, 3).unwrap();
        assert_eq!(
            a.sample(&p).unwrap().to_bits(),
            b.sample(&p).unwrap().to_bits()
        );
        assert_eq!(a.with_seed(seed), a);
        assert_eq!(a.seed(), seed);
    }
    let v: Vec<f64> = (0..20)
        .map(|s| ScalarNoise::new(s, 3).unwrap().sample(&p).unwrap())
        .collect();
    for i in 0..v.len() {
        for j in i + 1..v.len() {
            assert_ne!(v[i], v[j], "seeds {i} and {j} collide");
        }
    }
    let q: Vec<f64> = (0..20)
        .map(|s| QuaternionNoise::new(s, 2).unwrap().sample(&p).unwrap())
        .collect();
    assert!(q.windows(2).all(|w| w[0] != w[1]));
    let o: Vec<f64> = (0..20)
        .map(|s| OctonionNoise::new(s).sample(&p).unwrap())
        .collect();
    assert!(o.windows(2).all(|w| w[0] != w[1]));
}

#[test]
fn gradient_length_is_checked() {
    let n = ScalarNoise::new(1, 1).unwrap();
    let mut g = [0.0; 2];
    assert_eq!(
        n.value_gradient_into(&[0.1, 0.2, 0.3], &mut g).unwrap_err(),
        Error::OutputLengthMismatch {
            expected: 3,
            actual: 2
        }
    );
    assert!(matches!(
        n.value_gradient(&[0.1, f64::NAN]),
        Err(Error::NonFiniteCoordinate { .. })
    ));
}

#[test]
fn error_messages_are_informative() {
    let msg = ScalarNoise::new(0, 0).unwrap_err().to_string();
    assert!(msg.contains("rank"));
    let msg = ScalarNoise::new(0, 1)
        .unwrap()
        .sample(&[f64::NAN])
        .unwrap_err()
        .to_string();
    assert!(msg.contains("coordinate 0"));
    let boxed: Box<dyn std::error::Error> = Box::new(Error::EmptyPoint);
    assert!(!boxed.to_string().is_empty());
}

#[test]
fn rank_one_scalar_is_sensible_in_one_dimension() {
    let n = ScalarNoise::new(9, 1).unwrap();
    let (v, g) = n.value_gradient(&[0.3]).unwrap();
    assert!(v.is_finite() && g.len() == 1 && g[0].is_finite());
}
