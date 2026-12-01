const MISSING: i32 = -1;
const OK: i32 = 0;
const BAD_SEGMENT: i32 = 2;
const NONFINITE: i32 = 3;

struct Case {
    context: usize,
    width: usize,
    shortlist: usize,
    pair_cap: usize,
    segments: Vec<i32>,
    query: Vec<f32>,
    left: Vec<f32>,
    right: Vec<f32>,
}

#[derive(Debug, PartialEq, Eq)]
struct Row {
    status: i32,
    left: Vec<i32>,
    right: Vec<i32>,
    pairs: Vec<[i32; 2]>,
}

fn dot(query: &[f32], endpoint: &[f32]) -> f32 {
    // Separate FP32 product and addition, in increasing dimension order.
    query.iter().zip(endpoint).fold(0.0, |sum, (q, e)| {
        let product = q * e;
        sum + product
    })
}

fn oracle(case: &Case, row: usize) -> Row {
    let mut result = Row {
        status: OK,
        left: Vec::new(),
        right: Vec::new(),
        pairs: Vec::new(),
    };
    let segment = case.segments[row];
    if segment < 0 {
        if segment < MISSING {
            result.status = BAD_SEGMENT;
        }
        return result;
    }
    let range = |row| row * case.width..(row + 1) * case.width;
    let q = &case.query[range(row)];
    let start = row - row % case.context;
    for (input, ranks) in [
        (&case.left, &mut result.left),
        (&case.right, &mut result.right),
    ] {
        let mut scored: Vec<_> = (start..=row)
            .filter(|&i| case.segments[i] == segment)
            .map(|i| ((i - start) as i32, dot(q, &input[range(i)])))
            .collect();
        if scored.iter().any(|(_, score)| !score.is_finite()) {
            return Row {
                status: NONFINITE,
                left: vec![],
                right: vec![],
                pairs: vec![],
            };
        }
        scored.sort_unstable_by(
            |(i, a), (j, b)| {
                if a == b { i.cmp(j) } else { b.total_cmp(a) }
            },
        );
        ranks.extend(scored.into_iter().take(case.shortlist).map(|(i, _)| i));
    }
    // Deliberately use a Cartesian product and sort its rank keys, not the
    // kernel's diagonal traversal or top-K reduction.
    let mut crossed = Vec::new();
    for (l, &i) in result.left.iter().enumerate() {
        for (r, &j) in result.right.iter().enumerate() {
            if i != j {
                crossed.push(((l + r, l), [i, j]));
            }
        }
    }
    crossed.sort_unstable_by_key(|&(key, _)| key);
    result.pairs.extend(
        crossed
            .into_iter()
            .take(case.pair_cap)
            .map(|(_, pair)| pair),
    );
    result
}

fn packed() -> Case {
    let nan = f32::NAN;
    Case {
        context: 6,
        width: 1,
        shortlist: 4,
        pair_cap: 3,
        segments: vec![7, 3, 7, -1, 7, 7, 7, 7, -1, 3, 3, 7],
        query: vec![1., 1., 1., nan, 1., 1., 1., 1., nan, 1., 1., 1.],
        left: vec![2., nan, 2., nan, 5., nan, 1., 4., nan, nan, 5., 9.],
        right: vec![5., nan, 5., nan, 1., nan, 1., 9., nan, nan, 6., 7.],
    }
}

fn precision() -> Case {
    let a = f32::from_bits(0x3f80_0001); // 1 + 2^-23
    let b = f32::from_bits(0x3f7f_fffe); // 1 - 2^-23
    let tiny = f32::from_bits(1);
    let endpoints = [
        [0., -1., b, 0.],                    // Zero only without contraction.
        [16_777_216., 1., 0., -16_777_216.], // Zero in serial dimension order.
        [0., 0., 0., -tiny],
        [-0.; 4],
        [0., 0., 0., tiny],
    ];
    Case {
        context: 5,
        width: 4,
        shortlist: 5,
        pair_cap: 32,
        segments: vec![0; 5],
        query: [[1., 1., a, 1.]; 5].into_iter().flatten().collect(),
        left: endpoints.into_iter().flatten().collect(),
        right: endpoints.into_iter().rev().flatten().collect(),
    }
}

fn invalid_rows() -> Case {
    Case {
        context: 8,
        width: 1,
        shortlist: 1,
        pair_cap: 2,
        segments: vec![0, 0, -2, 1, 1, -1, 2, 2],
        query: vec![1., f32::MAX, 1., 1., f32::NAN, f32::NAN, 1., 1.],
        left: vec![2., 0., 0., 2., 0., f32::NAN, 1., 2.],
        right: vec![0., 0., 0., 2., 0., f32::NAN, 1., f32::INFINITY],
    }
}

fn tiled_ties() -> Case {
    let context = 260;
    let mut left = vec![-3.; context];
    let mut right = vec![-3.; context];
    for i in [3, 4, 131, 132, 259] {
        left[i] = -1.;
    }
    for i in [31, 32, 127, 128, 255, 256] {
        right[i] = -1.;
    }
    Case {
        context,
        width: 1,
        shortlist: 8,
        pair_cap: 16,
        segments: vec![0; context],
        query: vec![1.; context],
        left,
        right,
    }
}

#[test]
fn equal_scores_across_lanes_and_tiles_keep_prefix_order() {
    let case = tiled_ties();
    let row = oracle(&case, 259);
    assert_eq!(row.left, [3, 4, 131, 132, 259, 0, 1, 2]);
    assert_eq!(row.right, [31, 32, 127, 128, 255, 256, 0, 1]);
    assert_eq!(&row.pairs[..3], [[3, 31], [3, 32], [4, 31]]);
    assert_eq!(row.pairs.len(), 16);
}

#[test]
fn packed_contract_includes_current_and_ignores_unreachable_scores() {
    let case = packed();
    let first = oracle(&case, 0);
    assert_eq!(first.left, [0]);
    assert_eq!(first.right, [0]);
    assert!(first.pairs.is_empty());
    let tied = oracle(&case, 2);
    assert_eq!(tied.status, OK);
    assert_eq!(tied.left, [0, 2]);
    assert_eq!(tied.right, [0, 2]);
    assert_eq!(tied.pairs, [[0, 2], [2, 0]]);
    let padded = oracle(&case, 3);
    assert_eq!(padded.status, OK);
    assert!(padded.left.is_empty() && padded.right.is_empty() && padded.pairs.is_empty());
    let capped = oracle(&case, 4);
    assert_eq!(capped.status, OK);
    assert_eq!(capped.left, [4, 0, 2]);
    assert_eq!(capped.right, [0, 2, 4]);
    assert_eq!(capped.pairs, [[4, 0], [4, 2], [0, 2]]);
    assert_eq!(oracle(&case, 5).status, NONFINITE);
    assert_eq!(oracle(&case, 11).pairs, [[5, 1], [5, 0], [1, 5]]);
}

#[test]
fn fp32_contract_distinguishes_contraction_reordering_and_ftz() {
    let case = precision();
    let final_row = oracle(&case, 4);
    assert_eq!(final_row.left, [4, 0, 1, 3, 2]);
    assert_eq!(final_row.right, [0, 1, 3, 4, 2]);
    assert_eq!(final_row.pairs.len(), 20);
    assert_eq!(&final_row.pairs[..4], [[4, 0], [4, 1], [4, 3], [0, 1]]);
}

#[test]
fn invalid_queries_never_publish_partial_lists() {
    let case = invalid_rows();
    for (row, status) in [OK, NONFINITE, BAD_SEGMENT, OK, NONFINITE, OK, OK, NONFINITE]
        .into_iter()
        .enumerate()
    {
        let observed = oracle(&case, row);
        assert_eq!(observed.status, status, "row {row}");
        if status != OK || case.segments[row] == MISSING {
            assert!(
                observed.left.is_empty() && observed.right.is_empty() && observed.pairs.is_empty()
            );
        }
    }
}

#[cfg(unix)]
mod device {
    use super::*;
    use cra_gpu::{Device, PairKernel, PairOutput, PairShape};
    use std::ffi::CString;

    fn maximum() -> Case {
        let (context, width) = (1024, 128);
        let projection = |s: usize| {
            (0..context * width)
                .map(|i| {
                    let (position, d) = (i / width, i % width);
                    (((position * (s + 7) + d * s + (position * d) % 251) % 37) as f32 - 18.) / 64.
                })
                .collect()
        };
        Case {
            context,
            width,
            shortlist: 32,
            pair_cap: 128,
            segments: vec![1; context],
            query: projection(2),
            left: projection(3),
            right: projection(5),
        }
    }

    fn verify(
        device: &Device,
        kernel: &PairKernel,
        label: &str,
        case: &Case,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let rows = case.segments.len();
        let shape = PairShape {
            batch: rows / case.context,
            context: case.context,
            width: case.width,
            shortlist: case.shortlist,
            pair_cap: case.pair_cap,
        };
        let query = device.upload(&case.query)?;
        let left = device.upload(&case.left)?;
        let right = device.upload(&case.right)?;
        let segments = device.upload(&case.segments)?;
        let mut stream = device.stream()?;
        let mut output = PairOutput::allocate(device, shape)?;
        let mut left_indices = vec![i32::MIN; rows * case.shortlist];
        let mut right_indices = vec![i32::MIN; rows * case.shortlist];
        let mut pairs = vec![i32::MIN; rows * case.pair_cap * 2];
        let mut counts = vec![i32::MIN; rows];
        let mut status = vec![i32::MIN; rows];
        // Poison every output slot to verify that padding and errors still write.
        output.left_indices.copy_from(&left_indices)?;
        output.right_indices.copy_from(&right_indices)?;
        output.pairs.copy_from(&pairs)?;
        output.pair_counts.copy_from(&counts)?;
        output.status.copy_from(&status)?;
        kernel.launch(
            &mut stream,
            shape,
            &query,
            &left,
            &right,
            &segments,
            &mut output,
        )?;
        stream.synchronize()?;
        output.left_indices.download(&mut left_indices)?;
        output.right_indices.download(&mut right_indices)?;
        output.pairs.download(&mut pairs)?;
        output.pair_counts.download(&mut counts)?;
        output.status.download(&mut status)?;
        for row in 0..rows {
            let mut want = oracle(case, row);
            assert_eq!(status[row], want.status, "{label}: status at row {row}");
            assert_eq!(
                counts[row],
                want.pairs.len() as i32,
                "{label}: pair count at row {row}"
            );
            want.left.resize(case.shortlist, MISSING);
            want.right.resize(case.shortlist, MISSING);
            want.pairs.resize(case.pair_cap, [MISSING; 2]);
            let rank_range = row * case.shortlist..(row + 1) * case.shortlist;
            let pair_range = row * case.pair_cap * 2..(row + 1) * case.pair_cap * 2;
            assert_eq!(
                &left_indices[rank_range.clone()],
                &want.left,
                "{label}: left at row {row}"
            );
            assert_eq!(
                &right_indices[rank_range], &want.right,
                "{label}: right at row {row}"
            );
            assert_eq!(
                &pairs[pair_range],
                want.pairs.as_flattened(),
                "{label}: pairs at row {row}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and audited CRA_GPU_PAIR_PTX compiled with --fmad=false --ftz=false"]
    fn cuda_pair_proposal_matches_fp32_oracle() -> Result<(), Box<dyn std::error::Error>> {
        let path = std::env::var_os("CRA_GPU_PAIR_PTX").ok_or("set CRA_GPU_PAIR_PTX")?;
        let ptx = CString::new(std::fs::read(path)?)?;
        let ordinal = std::env::var("CRA_GPU_DEVICE").map_or(Ok(0), |value| value.parse())?;
        let device = Device::open(ordinal)?;
        // SAFETY: Run this opt-in fixture only with PTX built from this crate's
        // audited kernels/pair_proposal.cu (no untrusted PTX input).
        let kernel = unsafe { PairKernel::load(&device, &ptx) }?;
        for (label, case) in [
            ("packed", packed()),
            ("precision", precision()),
            ("invalid", invalid_rows()),
            ("tiled-ties", tiled_ties()),
            ("limits", maximum()),
        ] {
            verify(&device, &kernel, label, &case)?;
        }
        Ok(())
    }
}
