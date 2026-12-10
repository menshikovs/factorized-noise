//! Philox4x32-10 known-answer tests and address separation.

use factorized_noise::philox::block;
use factorized_noise::Error;

#[test]
fn random123_known_answers() {
    // https://github.com/DEShawResearch/random123 (kat_vectors)
    assert_eq!(
        block(0, 0, 0, 0, 0).unwrap(),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
}

#[test]
fn packed_fields_do_not_alias() {
    for seed in [0, 7, u64::MAX] {
        // axis/knot packing: (axis 10, knot 0) vs (axis 50, knot with equal legacy hash)
        assert_ne!(
            block(seed, 1, 0, 10, 0).unwrap(),
            block(seed, 1, 0, 50, -1011597749630828).unwrap()
        );
        // domain/rank packing: legacy `rank * 8 + domain` mapped these to the same stream
        assert_ne!(
            block(seed, 41, 0, 0, 0).unwrap(),
            block(seed, 1, 5, 0, 0).unwrap()
        );
        assert_ne!(
            block(seed, 21, 0, 0, -1).unwrap(),
            block(seed, 85, 0, 0, -1).unwrap()
        );
    }
}

#[test]
fn rank_field_is_24_bits() {
    assert!(block(1, 0, (1 << 24) - 1, 0, 0).is_ok());
    assert_eq!(block(1, 0, 1 << 24, 0, 0), Err(Error::CounterOverflow));
}

#[test]
fn seed_halves_and_signed_knots_are_distinct() {
    let a = block(1, 1, 0, 0, 0).unwrap();
    let b = block(1 << 32, 1, 0, 0, 0).unwrap();
    let c = block(1, 1, 0, 0, i64::MIN).unwrap();
    let d = block(1, 1, 0, 0, i64::MAX).unwrap();
    assert!(a != b && a != c && c != d);
}
