//! Writes a 256x256 grayscale texture as a binary PGM file (no dependencies).

use factorized_noise::ScalarNoise;
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height, scale) = (256usize, 256usize, 0.03);
    let noise = ScalarNoise::new(42, 4)?;

    // A 2-D slice of a 4-D field: the two extra coordinates stay fixed.
    let mut points = Vec::with_capacity(width * height * 4);
    for j in 0..height {
        for i in 0..width {
            points.extend_from_slice(&[i as f64 * scale + 0.1, j as f64 * scale + 0.1, 0.25, 0.75]);
        }
    }
    let values = noise.sample_batch(&points, 4)?;

    let (lo, hi) = values
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "texture.pgm".into());
    let mut out = std::io::BufWriter::new(std::fs::File::create(&path)?);
    write!(out, "P5\n{width} {height}\n255\n")?;
    let bytes: Vec<u8> = values
        .iter()
        .map(|&v| (255.0 * (v - lo) / (hi - lo)) as u8)
        .collect();
    out.write_all(&bytes)?;
    println!("wrote {path} (value range {lo:+.3} .. {hi:+.3}, min-max normalized for display)");
    Ok(())
}
