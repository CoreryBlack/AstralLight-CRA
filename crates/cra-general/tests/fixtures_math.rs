//! `math.erf` parity against the committed 201-point torch table.
//!
//! The design requires the Rust `erf` to agree with `torch.erf` (f64) on the
//! 201-point `[-6, 6]` grid within 2 ulp. The table under
//! `tests/fixtures/erf_table.json` is produced by the fixture generator with
//! `torch.erf` and is never regenerated from the Rust implementation.

use std::fs;

use cra_general::math::erf::erf;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ErfTable {
    format: String,
    encoding: String,
    dtype: String,
    torch_version: String,
    domain: [f64; 2],
    points: usize,
    x: Vec<f64>,
    erf: Vec<f64>,
}

fn load() -> ErfTable {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/erf_table.json");
    let text = fs::read_to_string(path).expect("read erf_table.json");
    let table: ErfTable = serde_json::from_str(&text).expect("parse erf_table.json");
    assert_eq!(table.format, "cra-general-erf-table-v1");
    assert_eq!(table.encoding, "f64-sentinel-v1");
    assert_eq!(table.dtype, "f64");
    assert_eq!(table.torch_version, "2.8.0");
    assert_eq!(table.domain, [-6.0, 6.0]);
    assert_eq!(table.points, 201);
    assert_eq!(table.x.len(), table.points);
    assert_eq!(table.erf.len(), table.points);
    table
}

/// ULP distance between two finite `f64` values, using the IEEE-754 total
/// order that maps `-0.0` and `+0.0` to adjacent keys.
fn ulp_distance(left: f64, right: f64) -> u64 {
    fn key(value: f64) -> u64 {
        let bits = value.to_bits();
        if bits & (1u64 << 63) != 0 {
            !bits
        } else {
            bits | (1u64 << 63)
        }
    }
    if left == right {
        0
    } else {
        key(left).abs_diff(key(right))
    }
}

#[test]
fn erf_matches_the_201_point_torch_table_within_two_ulp() {
    let table = load();
    let mut worst = 0u64;
    for (input, expected) in table.x.iter().zip(&table.erf) {
        let actual = erf(*input);
        let distance = ulp_distance(actual, *expected);
        assert!(
            distance <= 2,
            "erf({input}) = {actual}, expected {expected}, ulp distance {distance}"
        );
        worst = worst.max(distance);
    }
    // The table endpoints must exercise the saturation path.
    assert_eq!(table.x[0], -6.0);
    assert_eq!(table.x[200], 6.0);
    assert_eq!(erf(-6.0), -1.0);
    assert_eq!(erf(6.0), 1.0);
}
