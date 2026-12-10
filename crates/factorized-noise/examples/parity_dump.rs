//! Evaluates cases from a JSON file with the Rust API and prints bit-exact results.
//!
//! Used by the Python test suite to check that the Python bindings and the Rust
//! API agree: `cargo run --example parity_dump -- cases.json`.
//! Input: `{"cases":[{"model","seed","rank","point":[hex,..]}],
//! "sequences":[{"model","seed","rank","initial":[hex,..],"edits":[[axis,hex],..]}]}`
//! with floats as `0x%016x` IEEE-754 bit patterns.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise};
use serde_json::{json, Value};

fn f(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap().trim_start_matches("0x"), 16).unwrap())
}
fn hex(x: f64) -> String {
    format!("0x{:016x}", x.to_bits())
}
fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(f).collect()
}

fn main() {
    let path = std::env::args().nth(1).expect("path to cases.json");
    let input: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut cases = Vec::new();
    for c in input["cases"].as_array().unwrap() {
        let seed: u64 = c["seed"].as_str().unwrap().parse().unwrap();
        let rank = c["rank"].as_u64().unwrap() as usize;
        let point = floats(&c["point"]);
        let (value, gradient) = match c["model"].as_str().unwrap() {
            "scalar" => ScalarNoise::new(seed, rank)
                .unwrap()
                .value_gradient(&point)
                .unwrap(),
            "quaternion" => QuaternionNoise::new(seed, rank)
                .unwrap()
                .value_gradient(&point)
                .unwrap(),
            _ => OctonionNoise::new(seed).value_gradient(&point).unwrap(),
        };
        cases.push(json!({"value": hex(value), "gradient": gradient.into_iter().map(hex).collect::<Vec<_>>()}));
    }
    let mut sequences = Vec::new();
    for s in input["sequences"].as_array().unwrap() {
        let seed: u64 = s["seed"].as_str().unwrap().parse().unwrap();
        let rank = s["rank"].as_u64().unwrap() as usize;
        let initial = floats(&s["initial"]);
        let edits: Vec<(usize, f64)> = s["edits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_u64().unwrap() as usize, f(&e[1])))
            .collect();
        let value = match s["model"].as_str().unwrap() {
            "scalar" => {
                let mut c = ScalarNoise::new(seed, rank)
                    .unwrap()
                    .create_cache(&initial)
                    .unwrap();
                edits.iter().for_each(|&(a, v)| c.update(a, v).unwrap());
                c.value()
            }
            "quaternion" => {
                let mut c = QuaternionNoise::new(seed, rank)
                    .unwrap()
                    .create_cache(&initial)
                    .unwrap();
                edits.iter().for_each(|&(a, v)| c.update(a, v).unwrap());
                c.value()
            }
            _ => {
                let mut c = OctonionNoise::new(seed).create_cache(&initial).unwrap();
                edits.iter().for_each(|&(a, v)| c.update(a, v).unwrap());
                c.value()
            }
        };
        sequences.push(hex(value));
    }
    println!("{}", json!({"cases": cases, "sequences": sequences}));
}
