//! Batch evaluation against pointwise evaluation.

use factorized_noise::{Error, OctonionNoise, QuaternionNoise, ScalarNoise};

fn grid(count: usize, dim: usize) -> Vec<f64> {
    (0..count * dim)
        .map(|i| ((i as u64).wrapping_mul(2654435761) % 10_000) as f64 / 1000.0 - 5.0)
        .collect()
}

macro_rules! batch_matches_pointwise {
    ($name:ident, $noise:expr) => {
        #[test]
        fn $name() {
            let noise = $noise;
            for dim in [1usize, 2, 5, 16, 33] {
                let count = 37;
                let pts = grid(count, dim);
                let vals = noise.sample_batch(&pts, dim).unwrap();
                let (vals2, grads) = noise.value_gradient_batch(&pts, dim).unwrap();
                assert_eq!(vals.len(), count);
                assert_eq!(grads.len(), count * dim);
                for i in 0..count {
                    let p = &pts[i * dim..(i + 1) * dim];
                    assert_eq!(vals[i].to_bits(), noise.sample(p).unwrap().to_bits());
                    let (v, g) = noise.value_gradient(p).unwrap();
                    assert_eq!(vals2[i].to_bits(), v.to_bits());
                    assert_eq!(&grads[i * dim..(i + 1) * dim], &g[..]);
                }
                let mut out = vec![0.0; count];
                noise.sample_batch_into(&pts, dim, &mut out).unwrap();
                assert_eq!(out, vals);
                #[cfg(feature = "parallel")]
                {
                    let mut pout = vec![0.0; count];
                    noise.par_sample_batch_into(&pts, dim, &mut pout).unwrap();
                    assert_eq!(pout, vals);
                    let (mut pv, mut pg) = (vec![0.0; count], vec![0.0; count * dim]);
                    noise
                        .par_value_gradient_batch_into(&pts, dim, &mut pv, &mut pg)
                        .unwrap();
                    assert_eq!(pv, vals2);
                    assert_eq!(pg, grads);
                }
            }
        }
    };
}

batch_matches_pointwise!(scalar_batch, ScalarNoise::new(3, 3).unwrap());
batch_matches_pointwise!(quaternion_batch, QuaternionNoise::new(3, 2).unwrap());
batch_matches_pointwise!(octonion_batch, OctonionNoise::new(3));

#[test]
fn batch_shape_and_value_errors() {
    let noise = ScalarNoise::new(1, 1).unwrap();
    assert_eq!(
        noise.sample_batch(&[0.0; 6], 0).unwrap_err(),
        Error::EmptyPoint
    );
    assert_eq!(
        noise.sample_batch(&[0.0; 7], 3).unwrap_err(),
        Error::InvalidBatchLength {
            len: 7,
            dimension: 3
        }
    );
    assert_eq!(noise.sample_batch(&[], 3).unwrap(), Vec::<f64>::new());
    let mut bad = grid(10, 3);
    bad[3 * 3 + 1] = f64::NAN;
    match noise.sample_batch(&bad, 3).unwrap_err() {
        Error::AtPoint { point, source } => {
            assert_eq!(point, 3);
            assert!(matches!(
                *source,
                Error::NonFiniteCoordinate { axis: 1, .. }
            ));
        }
        other => panic!("unexpected {other:?}"),
    }
    let pts = grid(4, 3);
    let mut short = vec![0.0; 3];
    assert_eq!(
        noise.sample_batch_into(&pts, 3, &mut short).unwrap_err(),
        Error::OutputLengthMismatch {
            expected: 4,
            actual: 3
        }
    );
    let (mut v, mut g) = (vec![0.0; 4], vec![0.0; 11]);
    assert!(noise
        .value_gradient_batch_into(&pts, 3, &mut v, &mut g)
        .is_err());
    // output untouched on invalid input
    let mut out = vec![-1.0; 10];
    assert!(noise.sample_batch_into(&bad, 3, &mut out).is_err());
    assert!(out.iter().all(|&x| x == -1.0));
}

#[test]
fn one_dimensional_batch_of_many_points() {
    let noise = OctonionNoise::new(8);
    let pts: Vec<f64> = (0..1000).map(|i| i as f64 * 0.013).collect();
    let vals = noise.sample_batch(&pts, 1).unwrap();
    assert_eq!(vals.len(), 1000);
    assert!(vals.iter().all(|v| v.is_finite()));
}
