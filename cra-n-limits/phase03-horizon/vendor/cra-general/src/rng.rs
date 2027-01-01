//! Deterministic initialization streams.
//!
//! The reference calibration script (`/tmp/cra_calib_uniform.py` at design time)
//! seeds every tensor independently:
//!
//! ```text
//! stream_seed = FNV-1a-64(relative_name) XOR user_seed
//! value_i     = (2 * ((next_u64() >> 11) * 2^-53) - 1) * bound
//! ```
//!
//! Only integer arithmetic and exactly representable `f64` operations are used,
//! so the same seed yields bit-identical tensors in Python and Rust. There is
//! no global RNG and no thread-local state: each tensor owns a
//! [`SplitMix64`] stream.

/// FNV-1a 64-bit hash of a UTF-8 name.
///
/// # Examples
///
/// ```
/// # use cra_general::rng::fnv1a64;
/// assert_eq!(fnv1a64(""), 0xcbf2_9ce4_8422_2325);
/// assert_eq!(fnv1a64("a"), 0xaf63_dc4c_8601_ec8c);
/// ```
pub fn fnv1a64(name: &str) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// SplitMix64 generator (Steele, Lea & Flood).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Create a stream from an explicit 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance and return the next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    /// Uniform value in `[0, 1)` with 53 random bits.
    pub fn unit(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / 9_007_199_254_740_992.0; // 2^-53
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform value in `[-bound, bound)`; the exact mapping used by the
    /// Python calibration script.
    pub fn uniform(&mut self, bound: f64) -> f64 {
        (2.0 * self.unit() - 1.0) * bound
    }
}

#[cfg(test)]
mod tests {
    use super::{SplitMix64, fnv1a64};

    #[test]
    fn fnv1a64_matches_known_vectors() {
        assert_eq!(fnv1a64(""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a64("a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a64("foobar"), 0x8594_4171_f739_67e8);
        assert_ne!(fnv1a64("init_target.weight"), fnv1a64("init_target.bias"));
    }

    #[test]
    fn same_seed_repeats_bit_for_bit() {
        let mut first = SplitMix64::new(0);
        let mut second = SplitMix64::new(0);
        for _ in 0..16 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
        let mut left = SplitMix64::new(59);
        let mut right = SplitMix64::new(59);
        let left_values: Vec<u64> = (0..8).map(|_| left.next_u64()).collect();
        let right_values: Vec<u64> = (0..8).map(|_| right.next_u64()).collect();
        assert_eq!(left_values, right_values);
    }

    #[test]
    fn different_seeds_diverge() {
        let mut left = SplitMix64::new(1);
        let mut right = SplitMix64::new(2);
        assert_ne!(left.next_u64(), right.next_u64());
    }

    #[test]
    fn uniform_stays_inside_the_interval_and_covers_both_signs() {
        let mut rng = SplitMix64::new(7);
        let mut saw_negative = false;
        let mut saw_positive = false;
        for _ in 0..10_000 {
            let value = rng.uniform(0.25);
            assert!(
                (-0.25..0.25).contains(&value),
                "value {value} outside bound"
            );
            if value < 0.0 {
                saw_negative = true;
            }
            if value > 0.0 {
                saw_positive = true;
            }
        }
        assert!(saw_negative && saw_positive);
    }

    #[test]
    fn unit_is_exactly_representable_and_below_one() {
        let mut rng = SplitMix64::new(123);
        for _ in 0..10_000 {
            let value = rng.unit();
            assert!((0.0..1.0).contains(&value));
            // 2^-53 grid: multiplying back by 2^53 must be an integer.
            let scaled = value * 9_007_199_254_740_992.0;
            assert_eq!(scaled, scaled.trunc());
        }
    }
}
