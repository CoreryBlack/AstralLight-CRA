#![cfg(unix)]

use std::ffi::CString;

use cra_gpu::{Device, GlobalPairSelect};

fn load_ptx() -> CString {
    let path = std::env::var_os("CRA_GPU_GENERAL_PAIR_SELECT_PTX")
        .expect("set CRA_GPU_GENERAL_PAIR_SELECT_PTX to trusted compiled PTX");
    CString::new(std::fs::read(path).expect("read PTX")).expect("PTX has no NUL byte")
}

fn reference(
    left: &[f32],
    right: &[f32],
    valid: &[bool],
    rows: usize,
    sources: usize,
    cap: usize,
) -> (Vec<Option<usize>>, Vec<f32>, Vec<f32>) {
    let mut indices = vec![None; rows * cap];
    let mut scores = vec![0.0; rows * cap];
    let mut weights = vec![0.0; rows * cap];
    for row in 0..rows {
        let base = row * sources;
        let mut candidates = Vec::new();
        for l in 0..sources {
            for r in 0..sources {
                if l != r && valid[base + l] && valid[base + r] {
                    candidates.push((left[base + l] + right[base + r], l * sources + r));
                }
            }
        }
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let count = cap.min(candidates.len());
        for rank in 0..count {
            indices[row * cap + rank] = Some(candidates[rank].1);
            scores[row * cap + rank] = candidates[rank].0;
        }
        if count > 0 {
            let max = candidates[0].0;
            let partition: f32 = candidates[..count].iter().map(|p| (p.0 - max).exp()).sum();
            for rank in 0..count {
                weights[row * cap + rank] = (candidates[rank].0 - max).exp() / partition;
            }
        }
    }
    (indices, scores, weights)
}

#[test]
#[ignore = "requires Linux CUDA and trusted general-pair-selection PTX"]
fn device_global_pair_selection_matches_stable_reference_without_dense_pair_scores() {
    let device = Device::open_with_budget(0, 64 << 20).expect("CUDA device");
    let ptx = load_ptx();
    // SAFETY: this opt-in test accepts only PTX compiled from the source shipped
    // with this crate by the caller's hash-checked GPU runner.
    let mut select = unsafe { GlobalPairSelect::load(&device, &ptx) }.expect("load kernel");
    let (rows, sources, cap) = (3, 5, 7);
    let left = vec![
        1.0, 1.0, -2.0, 0.5, 3.0, 0.0, 2.0, 2.0, 2.0, -1.0, 8.0, -8.0, 1.0, 3.0, -3.0,
    ];
    let right = vec![
        2.0, 2.0, 4.0, -1.0, 0.0, 1.0, -1.0, -1.0, -1.0, 2.0, -3.0, 7.0, 0.0, -2.0, 4.0,
    ];
    let valid = vec![
        true, true, true, true, false, true, false, true, true, false, false, false, false, false,
        false,
    ];
    let (expected_indices, expected_scores, expected_weights) =
        reference(&left, &right, &valid, rows, sources, cap);
    let actual = select
        .select(&left, &right, &valid, rows, sources, cap)
        .expect("select");
    assert_eq!(actual.indices, expected_indices);
    assert_eq!(
        actual.valid,
        expected_indices
            .iter()
            .map(Option::is_some)
            .collect::<Vec<_>>()
    );
    for (a, e) in actual.scores.iter().zip(expected_scores) {
        assert!((a - e).abs() <= 1e-6, "score {a} != {e}");
    }
    for (a, e) in actual.weights.iter().zip(expected_weights) {
        assert!((a - e).abs() <= 1e-6, "weight {a} != {e}");
    }
}

#[test]
#[ignore = "requires Linux CUDA and trusted general-pair-selection PTX"]
fn device_reports_pair_sum_overflow_instead_of_returning_invalid_selection() {
    let device = Device::open_with_budget(0, 16 << 20).expect("CUDA device");
    let ptx = load_ptx();
    // SAFETY: this opt-in test accepts only PTX compiled from the source shipped
    // with this crate by the caller's hash-checked GPU runner.
    let mut select = unsafe { GlobalPairSelect::load(&device, &ptx) }.expect("load kernel");
    let error = select
        .select(
            &[f32::MAX, f32::MAX],
            &[f32::MAX, f32::MAX],
            &[true; 2],
            1,
            2,
            1,
        )
        .expect_err("non-finite valid candidate must fail");
    assert!(matches!(
        error,
        cra_gpu::Error::Invalid("non-finite legal pair score")
    ));
}
