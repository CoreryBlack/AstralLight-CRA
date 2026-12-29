#![cfg(unix)]

use std::ffi::CString;

use cra_gpu::{
    Device, GlobalPairSelectF64, TrustedGeneralPairPartitionedPtx, TrustedGeneralPairPtx,
};

const ORACLE_THREADS: usize = 256;

fn load_ptx() -> TrustedGeneralPairPtx {
    let path = std::env::var_os("CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX")
        .expect("set CRA_GPU_GENERAL_PAIR_SELECT_F64_PTX to trusted compiled PTX");
    let ptx = CString::new(std::fs::read(path).expect("read PTX")).expect("PTX has no NUL byte");
    // SAFETY: this opt-in test requires PTX compiled from the bundled source
    // with the exact strict-FP64 selector ABI.
    unsafe { TrustedGeneralPairPtx::new(ptx) }
}

fn load_partitioned_ptx() -> TrustedGeneralPairPartitionedPtx {
    let path = std::env::var_os("CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX")
        .expect("set CRA_GPU_GENERAL_PAIR_SELECT_F64_PARTITIONED_PTX to trusted experimental PTX");
    let ptx = CString::new(std::fs::read(path).expect("read PTX")).expect("PTX has no NUL byte");
    // SAFETY: this opt-in test requires PTX compiled from the bundled
    // experimental source, which includes the default fallback symbol.
    unsafe { TrustedGeneralPairPartitionedPtx::new(ptx) }
}

fn reference(
    left: &[f64],
    right: &[f64],
    source_valid: &[bool],
    rows: usize,
    mask_groups: usize,
    sources: usize,
    cap: usize,
) -> (Vec<Option<usize>>, Vec<bool>, Vec<f64>, Vec<f64>) {
    let cap = cap.min(sources * sources);
    let group_size = rows / mask_groups;
    let mut indices = vec![None; rows * cap];
    let mut valid = vec![false; rows * cap];
    let mut scores = vec![0.0; rows * cap];
    let mut weights = vec![0.0; rows * cap];

    for row in 0..rows {
        let group = row / group_size;
        let mask = &source_valid[group * sources..(group + 1) * sources];
        let mut candidates = Vec::new();
        for l in 0..sources {
            for r in 0..sources {
                if l != r && mask[l] && mask[r] {
                    candidates.push((
                        left[row * sources + l] + right[row * sources + r],
                        l * sources + r,
                    ));
                }
            }
        }
        candidates.sort_by(|a, b| {
            if a.0 == b.0 {
                a.1.cmp(&b.1)
            } else {
                b.0.total_cmp(&a.0)
            }
        });
        let count = cap.min(candidates.len());
        let start = row * cap;
        for rank in 0..count {
            indices[start + rank] = Some(candidates[rank].1);
            valid[start + rank] = true;
            scores[start + rank] = candidates[rank].0;
        }
        let mut maximum = f64::NEG_INFINITY;
        for rank in 0..count {
            if scores[start + rank] > maximum {
                maximum = scores[start + rank];
            }
        }
        if maximum != f64::NEG_INFINITY {
            let mut denominator = 0.0;
            for rank in 0..count {
                let value = (scores[start + rank] - maximum).exp();
                weights[start + rank] = value;
                denominator += value;
            }
            for rank in 0..count {
                weights[start + rank] /= denominator;
            }
        }
    }
    (indices, valid, scores, weights)
}

/// Host oracle for the exact CUDA strategy under review: enumerate every
/// legal pair once, keep each lane's stable local top-cap, then merge those
/// sorted lane lists. It intentionally does not prune endpoint scores, so
/// FP64 addition rounding ties remain ordered by the original flat index.
fn partitioned_reference(
    left: &[f64],
    right: &[f64],
    source_valid: &[bool],
    rows: usize,
    mask_groups: usize,
    sources: usize,
    cap: usize,
) -> (Vec<Vec<(f64, usize)>>, Vec<bool>) {
    let group_size = rows / mask_groups;
    let k = cap.min(sources * sources);
    let mut selected_rows = Vec::with_capacity(rows);
    let mut non_finite_rows = vec![false; rows];

    for row in 0..rows {
        let group_start = (row / group_size) * sources;
        let mut lane_candidates = vec![Vec::<(f64, usize)>::new(); ORACLE_THREADS];
        for flat in 0..sources * sources {
            let left_index = flat / sources;
            let right_index = flat % sources;
            if left_index == right_index
                || !source_valid[group_start + left_index]
                || !source_valid[group_start + right_index]
            {
                continue;
            }
            let score = left[row * sources + left_index] + right[row * sources + right_index];
            if !score.is_finite() {
                non_finite_rows[row] = true;
                continue;
            }
            lane_candidates[flat % ORACLE_THREADS].push((score, flat));
        }

        for candidates in &mut lane_candidates {
            candidates.sort_by(|a, b| {
                if a.0 == b.0 {
                    a.1.cmp(&b.1)
                } else {
                    b.0.total_cmp(&a.0)
                }
            });
            candidates.truncate(k);
        }

        let mut lane_offsets = vec![0usize; ORACLE_THREADS];
        let mut merged = Vec::with_capacity(k);
        while merged.len() < k {
            let mut best_lane: Option<usize> = None;
            for lane in 0..ORACLE_THREADS {
                let Some(candidate) = lane_candidates[lane].get(lane_offsets[lane]) else {
                    continue;
                };
                let is_better = best_lane.is_none_or(|best| {
                    let other = lane_candidates[best][lane_offsets[best]];
                    candidate.0 > other.0 || (candidate.0 == other.0 && candidate.1 < other.1)
                });
                if is_better {
                    best_lane = Some(lane);
                }
            }
            let Some(lane) = best_lane else {
                break;
            };
            merged.push(lane_candidates[lane][lane_offsets[lane]]);
            lane_offsets[lane] += 1;
        }
        selected_rows.push(merged);
    }

    (selected_rows, non_finite_rows)
}

#[test]
fn exact_partitioned_topk_handles_rounding_ties_and_non_finite_sums() {
    // Endpoint top-k pruning is unsound here: adding 0, 0.5, and 1 to
    // 2^53 rounds each sum to 2^53, so the lower-valued left[0] pair wins by
    // flat index even though endpoint top-2 would discard left[0].
    let sources = 4;
    let left = [0.0, 1.0, 0.5, -1.0];
    let right = [0.0, 0.0, 0.0, 2.0f64.powi(53)];
    let valid = [true; 4];
    let (partitioned, status) = partitioned_reference(&left, &right, &valid, 1, 1, sources, 1);
    assert_eq!(partitioned[0], vec![(2.0f64.powi(53), 3)]);
    assert_eq!(status, [false]);
    assert_eq!(
        reference(&left, &right, &valid, 1, 1, sources, 1).0[0],
        Some(3)
    );

    // Overflow status covers every legal pair, even a negative overflow
    // outside top-1 while another finite candidate wins selection.
    let left = [-f64::MAX, 0.0, 1.0e200, 1.0e200];
    let right = [0.0, -f64::MAX, 1.0e200, 1.0e200];
    let (partitioned, status) = partitioned_reference(&left, &right, &valid, 1, 1, sources, 1);
    assert_eq!(partitioned[0][0].1, 2 * sources + 3);
    assert_eq!(status, [true]);

    let left = [f64::MAX, 0.0, 1.0e200, -f64::MAX];
    let right = [0.0, f64::MAX, -1.0e200, -f64::MAX];
    let (_, status) = partitioned_reference(&left, &right, &valid, 1, 1, sources, 1);
    assert_eq!(status, [true]);
}

#[test]
fn exact_partitioned_topk_matches_full_sort_for_random_caps_and_masks() {
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }
    fn random_f64(state: &mut u64) -> f64 {
        match next(state) % 8 {
            0 => 0.0,
            1 => -0.0,
            2 => 1.0,
            3 => -1.0,
            4 => f64::from_bits(1.0f64.to_bits() + (next(state) % 32)),
            5 => f64::from_bits((1023u64 << 52) | (next(state) & ((1u64 << 52) - 1))),
            6 => f64::from_bits((1022u64 << 52) | (next(state) & ((1u64 << 52) - 1))),
            _ => {
                let exponent = next(state) % 1100;
                let mantissa = next(state) & ((1u64 << 52) - 1);
                let sign = if next(state) & 1 == 0 { 0 } else { 1u64 << 63 };
                f64::from_bits(sign | (exponent << 52) | mantissa)
            }
        }
    }

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for _case in 0..160 {
        let sources = 2 + (next(&mut state) % 19) as usize;
        let rows = 4;
        let groups = 2;
        let cap = 1 + (next(&mut state) % (sources * sources) as u64) as usize;
        let left = (0..rows * sources)
            .map(|_| random_f64(&mut state))
            .collect::<Vec<_>>();
        let right = (0..rows * sources)
            .map(|_| random_f64(&mut state))
            .collect::<Vec<_>>();
        let valid = (0..groups * sources)
            .map(|_| next(&mut state) & 3 != 0)
            .collect::<Vec<_>>();
        let (partitioned, partitioned_status) =
            partitioned_reference(&left, &right, &valid, rows, groups, sources, cap);
        let expected = reference(&left, &right, &valid, rows, groups, sources, cap);

        for row in 0..rows {
            let start = row * cap.min(sources * sources);
            let expected_row = (0..cap.min(sources * sources))
                .filter_map(|rank| {
                    expected.1[start + rank]
                        .then_some((expected.2[start + rank], expected.0[start + rank]?))
                })
                .collect::<Vec<_>>();
            assert_eq!(partitioned[row], expected_row, "case row {row}");
        }
        assert!(partitioned_status.iter().all(|status| !status));
    }
}

#[test]
#[ignore = "requires Linux CUDA and trusted FP64 pair-selection PTX"]
fn device_grouped_f64_selection_matches_reference_near_ties_and_signed_zero() {
    let device = Device::open_with_budget(0, 64 << 20).expect("CUDA device");
    let ptx = load_ptx();
    let mut select = GlobalPairSelectF64::load_trusted(&device, &ptx).expect("load kernel");
    let delta = 2.0f64.powi(-40);
    let (rows, groups, sources, cap) = (4, 2, 4, 6);
    let left = [
        1.0,
        1.0 + delta,
        0.0,
        -0.0,
        0.0,
        -0.0,
        0.0,
        -0.0,
        -1.0,
        -1.0 + delta,
        0.5,
        -0.5,
        0.25,
        0.25,
        -0.25,
        -0.25,
    ];
    let right = [
        0.0, 0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0, 0.5, 0.5, -0.5, -0.5, -0.25, 0.25, 0.25, -0.25,
    ];
    let source_valid = [true, true, true, false, true, false, true, true];
    let expected = reference(&left, &right, &source_valid, rows, groups, sources, cap);
    let actual = select
        .select_grouped(&left, &right, &source_valid, rows, groups, sources, cap)
        .expect("select");
    assert_eq!(actual.indices, expected.0);
    assert_eq!(actual.valid, expected.1);
    for (actual, expected) in actual.scores.iter().zip(expected.2) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    for (actual, expected) in actual.weights.iter().zip(expected.3) {
        assert!((actual - expected).abs() <= 2e-15, "{actual} != {expected}");
    }
    // FP32 would collapse this f64 gap and select flat index 1 by tie order.
    assert_eq!(actual.indices[0], Some(4));
}

#[test]
#[ignore = "requires Linux CUDA and trusted FP64 pair-selection PTX"]
fn device_reports_f64_pair_sum_overflow_and_rejects_bad_shapes() {
    let device = Device::open_with_budget(0, 32 << 20).expect("CUDA device");
    let ptx = load_ptx();
    let mut select = GlobalPairSelectF64::load_trusted(&device, &ptx).expect("load kernel");
    assert!(matches!(
        select.select_grouped(&[0.0; 4], &[0.0; 4], &[true; 2], 2, 1, 2, 1),
        Err(cra_gpu::Error::Invalid(
            "global pair selection input extent"
        ))
    ));
    assert!(matches!(
        select.select_grouped(&[0.0; 2], &[0.0; 2], &[true; 2], 1, 1, 2, 0),
        Err(cra_gpu::Error::Invalid(
            "empty global pair selection dimension"
        ))
    ));
    let error = select
        .select_grouped(
            &[f64::MAX, 0.0],
            &[f64::MAX, 0.0],
            &[true, true],
            1,
            1,
            2,
            1,
        )
        .expect_err("every non-finite legal f64 sum must fail");
    assert!(matches!(
        error,
        cra_gpu::Error::Invalid("non-finite legal pair score")
    ));
}

#[test]
#[ignore = "requires Linux CUDA and trusted experimental partitioned FP64 selector PTX"]
fn device_partitioned_selector_matches_full_sort_for_small_and_fallback_caps() {
    let device = Device::open_with_budget(0, 128 << 20).expect("CUDA device");
    let ptx = load_partitioned_ptx();
    let mut select = GlobalPairSelectF64::load_partitioned_trusted(&device, &ptx)
        .expect("load experimental selector");
    let (rows, groups, sources) = (4, 2, 257);
    let left = (0..rows * sources)
        .map(|index| {
            let token = index % sources;
            if token % 29 == 0 {
                0.5
            } else if token % 17 == 0 {
                -0.0
            } else {
                (token % 13) as f64 / 4.0 - 1.0
            }
        })
        .collect::<Vec<_>>();
    let right = (0..rows * sources)
        .map(|index| {
            let token = index % sources;
            if token % 31 == 0 {
                2.0f64.powi(53)
            } else if token % 19 == 0 {
                2.0f64.powi(-52)
            } else {
                (token % 11) as f64 / 3.0 - 1.0
            }
        })
        .collect::<Vec<_>>();
    let source_valid = (0..groups * sources)
        .map(|index| index % 23 != 0)
        .collect::<Vec<_>>();

    for cap in [4, 9] {
        let expected = reference(&left, &right, &source_valid, rows, groups, sources, cap);
        let actual = select
            .select_grouped(&left, &right, &source_valid, rows, groups, sources, cap)
            .expect("select");
        assert_eq!(actual.indices, expected.0, "cap={cap}");
        assert_eq!(actual.valid, expected.1, "cap={cap}");
        for (actual, expected) in actual.scores.iter().zip(expected.2) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "cap={cap}");
        }
        for (actual, expected) in actual.weights.iter().zip(expected.3) {
            assert!(
                (actual - expected).abs() <= 2e-15,
                "cap={cap}: {actual} != {expected}"
            );
        }
    }
}
