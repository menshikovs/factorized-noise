//! Golden-vector generator for the *historical* FGN v2 implementation.
//!
//! This program is compiled against the original research sources
//! (`fgn::phase19`, from the FGN v1.0 source archive) by
//! `tools/generate_golden.py`; it is not part of the published crate. It
//! writes bit-exact (hex) inputs and outputs so that the new library can be
//! compared against the original implementation without re-deriving anything.

use fgn::phase19::{
    octonion, qfgn, qfgn_cache, qfgn_value_gradient, scalar, scalar_cache, scalar_value_gradient,
    COORDINATE_LIMIT,
};

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn hex(x: f64) -> String {
    format!("\"0x{:016x}\"", x.to_bits())
}
fn hexes(xs: &[f64]) -> String {
    format!("[{}]", xs.iter().map(|&x| hex(x)).collect::<Vec<_>>().join(","))
}

fn points(rng: &mut SplitMix) -> Vec<Vec<f64>> {
    let mut out: Vec<Vec<f64>> = Vec::new();
    for &n in &[1usize, 2, 3, 5, 8, 13, 17, 64, 129] {
        // interior points of moderate size
        out.push((0..n).map(|_| rng.unit() * 10.0 - 5.0).collect());
        // wide points
        out.push((0..n).map(|_| rng.unit() * 2000.0 - 1000.0).collect());
    }
    // lattice nodes, half-integers, near-integer neighbours
    out.push(vec![0.0, 0.0, 0.0]);
    out.push(vec![1.0, -2.0, 3.0, 4.0]);
    out.push(vec![0.5, 0.5, 0.5]);
    out.push(vec![-0.5, 1.5, -2.5, 0.5, 7.5]);
    out.push(vec![1.0 - 1e-13, 2.0 + 1e-13, -3.0 + 1e-15, 0.25]);
    out.push(vec![-1e-20, 1e-20, 0.5]);
    out.push(vec![-0.0, 0.0, 1.0]);
    // domain boundary
    out.push(vec![-COORDINATE_LIMIT, COORDINATE_LIMIT, COORDINATE_LIMIT - 0.25, -COORDINATE_LIMIT + 0.125, 0.37]);
    out.push(vec![COORDINATE_LIMIT; 4]);
    out
}

fn main() {
    let seeds: [u64; 6] = [0, 7, 42, 20_261_130, 0xfe12_45db_cade_7801, u64::MAX];
    let mut rng = SplitMix(0x5eed_f00d);
    let pts = points(&mut rng);
    let mut cases = Vec::new();
    for &seed in &seeds {
        for p in &pts {
            for &rank in &[1usize, 3] {
                let (v, g) = scalar_value_gradient(p, seed, rank).unwrap();
                assert_eq!(v, scalar(p, seed, rank).unwrap());
                cases.push(format!(
                    "{{\"model\":\"scalar\",\"seed\":\"0x{seed:016x}\",\"rank\":{rank},\"point\":{},\"value\":{},\"gradient\":{}}}",
                    hexes(p), hex(v), hexes(&g)));
                let (v, g) = qfgn_value_gradient(p, seed, rank).unwrap();
                assert_eq!(v, qfgn(p, seed, rank).unwrap());
                cases.push(format!(
                    "{{\"model\":\"quaternion\",\"seed\":\"0x{seed:016x}\",\"rank\":{rank},\"point\":{},\"value\":{},\"gradient\":{}}}",
                    hexes(p), hex(v), hexes(&g)));
            }
            let (v, g) = octonion(p.len(), seed).unwrap().value_gradient(p).unwrap();
            cases.push(format!(
                "{{\"model\":\"octonion\",\"seed\":\"0x{seed:016x}\",\"rank\":1,\"point\":{},\"value\":{},\"gradient\":{}}}",
                hexes(p), hex(v), hexes(&g)));
        }
    }
    // Rank sweep at a fixed point, including a large rank.
    let p: Vec<f64> = vec![0.137, 0.271, 0.419, -1.7, 2.9];
    for &rank in &[2usize, 4, 7, 16, 100] {
        let (v, g) = scalar_value_gradient(&p, 42, rank).unwrap();
        cases.push(format!(
            "{{\"model\":\"scalar\",\"seed\":\"0x{:016x}\",\"rank\":{rank},\"point\":{},\"value\":{},\"gradient\":{}}}",
            42u64, hexes(&p), hex(v), hexes(&g)));
        let (v, g) = qfgn_value_gradient(&p, 42, rank).unwrap();
        cases.push(format!(
            "{{\"model\":\"quaternion\",\"seed\":\"0x{:016x}\",\"rank\":{rank},\"point\":{},\"value\":{},\"gradient\":{}}}",
            42u64, hexes(&p), hex(v), hexes(&g)));
    }

    // Cache sequences: values after selected edits, from the original caches.
    let mut sequences = Vec::new();
    for &(n, seed, rank) in &[(3usize, 7u64, 2usize), (5, 0xfe12_45db_cade_7801, 3), (17, 42, 4), (64, 20_261_130, 2)] {
        let initial: Vec<f64> = (0..n).map(|_| rng.unit() * 8.0 - 4.0).collect();
        let edits: Vec<(usize, f64)> = (0..400)
            .map(|_| {
                let axis = (rng.next() % n as u64) as usize;
                // mix of in-cell tweaks, cross-cell jumps and exact lattice values
                let v = match rng.next() % 4 {
                    0 => initial[axis] + (rng.unit() - 0.5) * 0.2,
                    1 => rng.unit() * 20.0 - 10.0,
                    2 => (rng.unit() * 20.0 - 10.0).round(),
                    _ => initial[axis],
                };
                (axis, v)
            })
            .collect();
        for model in ["scalar", "quaternion", "octonion"] {
            let mut checkpoints = Vec::new();
            match model {
                "scalar" => {
                    let mut c = scalar_cache(seed, &initial, rank).unwrap();
                    checkpoints.push((0usize, c.value()));
                    for (i, &(a, v)) in edits.iter().enumerate() {
                        c.update_coordinate(a, v).unwrap();
                        if (i + 1) % 20 == 0 { checkpoints.push((i + 1, c.value())); }
                    }
                }
                "quaternion" => {
                    let mut c = qfgn_cache(seed, &initial, rank).unwrap();
                    checkpoints.push((0, c.value()));
                    for (i, &(a, v)) in edits.iter().enumerate() {
                        c.update_coordinate(a, v).unwrap();
                        if (i + 1) % 20 == 0 { checkpoints.push((i + 1, c.value())); }
                    }
                }
                _ => {
                    let m = octonion(n, seed).unwrap();
                    let mut c = m.cache(&initial).unwrap();
                    checkpoints.push((0, c.value()));
                    for (i, &(a, v)) in edits.iter().enumerate() {
                        c.update(a, v).unwrap();
                        if (i + 1) % 20 == 0 { checkpoints.push((i + 1, c.value())); }
                    }
                }
            }
            let r = if model == "octonion" { 1 } else { rank };
            let edit_json = edits.iter().map(|&(a, v)| format!("[{a},{}]", hex(v))).collect::<Vec<_>>().join(",");
            let cp_json = checkpoints.iter().map(|&(k, v)| format!("[{k},{}]", hex(v))).collect::<Vec<_>>().join(",");
            sequences.push(format!(
                "{{\"model\":\"{model}\",\"seed\":\"0x{seed:016x}\",\"rank\":{r},\"initial\":{},\"edits\":[{edit_json}],\"checkpoints\":[{cp_json}]}}",
                hexes(&initial)));
        }
    }
    println!("{{\n\"cases\":[\n{}\n],\n\"cache_sequences\":[\n{}\n]\n}}", cases.join(",\n"), sequences.join(",\n"));
}
