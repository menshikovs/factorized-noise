//! Comparison with bit-exact outputs of the historical FGN v2 implementation.
//!
//! Default mode checks agreement within an absolute tolerance. With
//! `FGN_STRICT_BITS=1` the scalar and octonion models (pure IEEE-754
//! `+ - * / sqrt`) must match bit for bit; the quaternion model depends on the
//! platform `sin`/`cos`, so it is bit-compared only on the platform family
//! that generated the golden file (Windows x86-64) when strict mode is on.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise};
use serde_json::Value;

const GOLDEN: &str = include_str!("data/golden_v2.json");
const TOLERANCE: f64 = 1e-12;

fn bits(v: &Value) -> f64 {
    let s = v.as_str().expect("hex string");
    f64::from_bits(u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap())
}

fn seed_of(v: &Value) -> u64 {
    u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(bits).collect()
}

fn strict(model: &str) -> bool {
    std::env::var("FGN_STRICT_BITS").is_ok_and(|v| v == "1")
        && (model != "quaternion" || cfg!(all(windows, target_arch = "x86_64")))
}

fn assert_same(model: &str, got: f64, want: f64, what: &str) {
    if strict(model) {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{model} {what}: {got:e} vs {want:e}"
        );
    } else {
        assert!(
            (got - want).abs() <= TOLERANCE,
            "{model} {what}: {got:e} vs {want:e}"
        );
    }
}

#[test]
fn values_and_gradients_match_historical_v2() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() > 500);
    for case in cases {
        let model = case["model"].as_str().unwrap();
        let seed = seed_of(&case["seed"]);
        let rank = case["rank"].as_u64().unwrap() as usize;
        let point = floats(&case["point"]);
        let want_value = bits(&case["value"]);
        let want_gradient = floats(&case["gradient"]);
        let (value, gradient, plain) = match model {
            "scalar" => {
                let n = ScalarNoise::new(seed, rank).unwrap();
                let (v, g) = n.value_gradient(&point).unwrap();
                (v, g, n.sample(&point).unwrap())
            }
            "quaternion" => {
                let n = QuaternionNoise::new(seed, rank).unwrap();
                let (v, g) = n.value_gradient(&point).unwrap();
                (v, g, n.sample(&point).unwrap())
            }
            "octonion" => {
                let n = OctonionNoise::new(seed);
                let (v, g) = n.value_gradient(&point).unwrap();
                (v, g, n.sample(&point).unwrap())
            }
            other => panic!("unknown model {other}"),
        };
        assert_same(model, value, want_value, "value_gradient value");
        assert_same(model, plain, want_value, "sample value");
        assert_eq!(gradient.len(), want_gradient.len());
        for (axis, (g, w)) in gradient.iter().zip(&want_gradient).enumerate() {
            assert_same(model, *g, *w, &format!("gradient[{axis}]"));
        }
    }
}

#[test]
fn cache_sequences_match_historical_v2() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    for seq in golden["cache_sequences"].as_array().unwrap() {
        let model = seq["model"].as_str().unwrap();
        let seed = seed_of(&seq["seed"]);
        let rank = seq["rank"].as_u64().unwrap() as usize;
        let initial = floats(&seq["initial"]);
        let edits: Vec<(usize, f64)> = seq["edits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_u64().unwrap() as usize, bits(&e[1])))
            .collect();
        let checkpoints: Vec<(usize, f64)> = seq["checkpoints"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c[0].as_u64().unwrap() as usize, bits(&c[1])))
            .collect();
        enum Cache {
            S(factorized_noise::ScalarCache),
            Q(factorized_noise::QuaternionCache),
            O(factorized_noise::OctonionCache),
        }
        let mut cache = match model {
            "scalar" => Cache::S(
                ScalarNoise::new(seed, rank)
                    .unwrap()
                    .create_cache(&initial)
                    .unwrap(),
            ),
            "quaternion" => Cache::Q(
                QuaternionNoise::new(seed, rank)
                    .unwrap()
                    .create_cache(&initial)
                    .unwrap(),
            ),
            _ => Cache::O(OctonionNoise::new(seed).create_cache(&initial).unwrap()),
        };
        let value = |c: &Cache| match c {
            Cache::S(c) => c.value(),
            Cache::Q(c) => c.value(),
            Cache::O(c) => c.value(),
        };
        let mut next = 0;
        for (step, &(axis, v)) in std::iter::once(&(usize::MAX, 0.0))
            .chain(edits.iter())
            .enumerate()
        {
            if step > 0 {
                match &mut cache {
                    Cache::S(c) => c.update(axis, v).unwrap(),
                    Cache::Q(c) => c.update(axis, v).unwrap(),
                    Cache::O(c) => c.update(axis, v).unwrap(),
                }
            }
            if next < checkpoints.len() && checkpoints[next].0 == step {
                assert_same(
                    model,
                    value(&cache),
                    checkpoints[next].1,
                    &format!("step {step}"),
                );
                next += 1;
            }
        }
        assert_eq!(next, checkpoints.len(), "all checkpoints visited");
    }
}
