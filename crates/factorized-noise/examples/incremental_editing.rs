//! Editing coordinates of a cached point without full re-evaluation.

use factorized_noise::ScalarNoise;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let noise = ScalarNoise::new(42, 4)?;
    let mut point: Vec<f64> = (0..1024).map(|i| 0.001 * i as f64).collect();

    let mut cache = noise.create_cache(&point)?;
    println!("initial      {:+.12}", cache.value());

    cache.update(12, 0.75)?;
    cache.update(34, 1.25)?;
    point[12] = 0.75;
    point[34] = 1.25;
    println!("two edits    {:+.12}", cache.value());
    println!("fresh sample {:+.12}", noise.sample(&point)?);

    cache.update_many(&[(0, 2.5), (1, -1.5), (0, 3.5)])?; // applied in order
    point[0] = 3.5;
    point[1] = -1.5;
    println!("batch edit   {:+.12}", cache.value());
    println!("fresh sample {:+.12}", noise.sample(&point)?);

    // A failed edit leaves the cache unchanged.
    let before = cache.value();
    assert!(cache.update(5000, 0.0).is_err());
    assert!(cache.update(0, f64::INFINITY).is_err());
    assert_eq!(before, cache.value());

    // Discard any accumulated rounding drift explicitly.
    cache.rebuild();
    println!("after rebuild {:+.12}", cache.value());
    Ok(())
}
