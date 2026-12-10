//! How the sample distribution changes with the rank of the scalar model.

use factorized_noise::ScalarNoise;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dimension = 8;
    let count = 2000;
    let points: Vec<f64> = (0..count * dimension)
        .map(|i| {
            // A deterministic low-discrepancy-style fill; not part of the library.
            let x = (i as f64 * 0.618_033_988_749_894_9).fract();
            x * 6.0 - 3.0
        })
        .collect();
    println!("rank  mean      std       max|value|");
    for rank in [1usize, 2, 4, 8, 16] {
        let values = ScalarNoise::new(2024, rank)?.sample_batch(&points, dimension)?;
        let mean = values.iter().sum::<f64>() / count as f64;
        let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / count as f64;
        let max = values.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        println!("{rank:>4}  {mean:+.4}  {:.4}    {max:.4}", var.sqrt());
    }
    Ok(())
}
