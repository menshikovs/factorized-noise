//! Philox4x32-10 addressing of lattice-node randomness.
//!
//! Every random draw is a pure function of `(seed, domain, rank, axis, knot)`.
//! The counter is four 32-bit words: the low and high halves of the signed
//! knot in two's complement, the axis, and an 8-bit domain concatenated with a
//! 24-bit rank index. The seed is split into the two key words.
//!
//! Domains (see the numerical contract in the documentation):
//!
//! | Domain | Use |
//! | --- | --- |
//! | 1, 2 | Scalar marked phase and unmarked sign |
//! | 21, 85, 22 | Quaternion marked draw (three words) and unmarked phase |
//! | 23, 87 | Quaternion right mixer |
//! | 40, 41 | Octonion unmarked sign code and marked basis code |
//!
//! Ordinary users never need this module; it is public so that the
//! known-answer tests of the numerical contract can be reproduced.

use crate::error::{Error, Result};

/// Largest rank index that fits the 24-bit counter field.
pub const MAX_COUNTER_RANK: u32 = (1 << 24) - 1;

/// Applies Philox4x32-10 to the packed counter and returns the full block.
///
/// Returns [`Error::CounterOverflow`] if `rank` does not fit in 24 bits.
///
/// ```
/// // Random123 known-answer vector for the all-zero counter and key.
/// let block = factorized_noise::philox::block(0, 0, 0, 0, 0).unwrap();
/// assert_eq!(block, [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]);
/// ```
pub fn block(seed: u64, domain: u8, rank: u32, axis: u32, knot: i64) -> Result<[u32; 4]> {
    if rank > MAX_COUNTER_RANK {
        return Err(Error::CounterOverflow);
    }
    Ok(block_unchecked(seed, domain, rank, axis, knot))
}

/// [`block`] without the rank check; callers guarantee `rank < 2^24`.
#[inline]
pub(crate) fn block_unchecked(seed: u64, domain: u8, rank: u32, axis: u32, knot: i64) -> [u32; 4] {
    debug_assert!(rank <= MAX_COUNTER_RANK);
    let knot = knot as u64;
    let mut c = [
        knot as u32,
        (knot >> 32) as u32,
        axis,
        (u32::from(domain) << 24) | rank,
    ];
    let mut k = [seed as u32, (seed >> 32) as u32];
    for _ in 0..10 {
        let p = 0xd251_1f53u64 * u64::from(c[0]);
        let q = 0xcd9e_8d57u64 * u64::from(c[2]);
        c = [
            (q >> 32) as u32 ^ c[1] ^ k[0],
            q as u32,
            (p >> 32) as u32 ^ c[3] ^ k[1],
            p as u32,
        ];
        k[0] = k[0].wrapping_add(0x9e37_79b9);
        k[1] = k[1].wrapping_add(0xbb67_ae85);
    }
    c
}

/// Two 64-bit lanes of a block: words (0, 1) and words (2, 3), low word first.
#[inline]
fn lanes(block: [u32; 4]) -> [u64; 2] {
    [
        u64::from(block[0]) | (u64::from(block[1]) << 32),
        u64::from(block[2]) | (u64::from(block[3]) << 32),
    ]
}

/// A typed random stream: a fixed `(seed, domain, rank)` triple.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stream {
    seed: u64,
    domain: u8,
    rank: u32,
}

impl Stream {
    #[inline]
    pub(crate) fn new(seed: u64, domain: u8, rank: usize) -> Self {
        Self {
            seed,
            domain,
            rank: rank as u32,
        }
    }

    /// Lane 0 of the block at `(axis, knot)`.
    #[inline]
    pub(crate) fn word(self, axis: usize, knot: i64) -> u64 {
        lanes(block_unchecked(
            self.seed,
            self.domain,
            self.rank,
            axis as u32,
            knot,
        ))[0]
    }

    /// Three words for a Hopf-coordinate draw: both lanes of the block in this
    /// stream's domain and lane 0 of the block in domain `domain + 64`.
    #[inline]
    pub(crate) fn hopf_words(self, axis: usize, knot: i64) -> [u64; 3] {
        let axis = axis as u32;
        let [a, b] = lanes(block_unchecked(
            self.seed,
            self.domain,
            self.rank,
            axis,
            knot,
        ));
        let c = lanes(block_unchecked(
            self.seed,
            self.domain + 64,
            self.rank,
            axis,
            knot,
        ))[0];
        [a, b, c]
    }
}

/// Uniform sample in `[0, 1)` from the top 53 bits of a word.
#[inline]
pub(crate) fn unit(w: u64) -> f64 {
    (w >> 11) as f64 * (1. / (1u64 << 53) as f64)
}

/// Rademacher sign from the lowest bit of a word.
#[inline]
pub(crate) fn sign(w: u64) -> f64 {
    if w & 1 == 1 {
        1.
    } else {
        -1.
    }
}
