//! Basic pointwise sampling with the three architectures.

use factorized_noise::{OctonionNoise, QuaternionNoise, ScalarNoise};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let point = [0.137, 0.271, 0.419];

    let scalar = ScalarNoise::new(42, 4)?;
    let quaternion = QuaternionNoise::new(42, 2)?;
    let octonion = OctonionNoise::new(42); // rank one

    println!("scalar     = {:+.12}", scalar.sample(&point)?);
    println!("quaternion = {:+.12}", quaternion.sample(&point)?);
    println!("octonion   = {:+.12}", octonion.sample(&point)?);

    // Any dimension up to 65 536 works with the same sampler.
    let high: Vec<f64> = (0..128).map(|i| 0.01 * i as f64 + 0.37).collect();
    println!("scalar in 128-D = {:+.12}", scalar.sample(&high)?);

    // Invalid input is a typed error, not a panic.
    match scalar.sample(&[0.5, f64::NAN]) {
        Err(error) => println!("rejected: {error}"),
        Ok(_) => unreachable!(),
    }
    Ok(())
}
