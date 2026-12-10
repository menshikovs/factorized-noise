//! Analytical gradients compared with central finite differences.

use factorized_noise::ScalarNoise;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let noise = ScalarNoise::new(7, 4)?;
    let point = [0.137, 0.271, 0.419, 1.25];
    let (value, gradient) = noise.value_gradient(&point)?;
    println!("value = {value:+.12}");

    let h = 1e-6;
    for axis in 0..point.len() {
        let (mut lo, mut hi) = (point, point);
        lo[axis] -= h;
        hi[axis] += h;
        let numeric = (noise.sample(&hi)? - noise.sample(&lo)?) / (2.0 * h);
        println!(
            "axis {axis}: analytic {:+.10}  finite-difference {:+.10}  |diff| {:.2e}",
            gradient[axis],
            numeric,
            (gradient[axis] - numeric).abs()
        );
    }

    // Batches: a flat row-major buffer of `count * dimension` coordinates.
    let points: Vec<f64> = (0..4 * 3).map(|i| 0.1 * i as f64 + 0.05).collect();
    let (values, gradients) = noise.value_gradient_batch(&points, 3)?;
    println!(
        "batch of {} values, {} gradient entries",
        values.len(),
        gradients.len()
    );
    Ok(())
}
