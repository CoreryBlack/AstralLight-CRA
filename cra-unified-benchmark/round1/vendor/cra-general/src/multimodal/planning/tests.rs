use super::*;

fn reader() -> CompiledReader {
    CompiledReader::from_json(include_str!(
        "../../../../../experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json"
    ))
    .unwrap()
}

// The first two operations do not commute. On state 0, 0 then 1
// produces state 2, whereas 1 then 0 produces state 3.
const TABLE: [[usize; 4]; 3] = [[1, 2, 3, 0], [2, 2, 1, 0], [3, 0, 0, 1]];
fn example(start: usize, end: usize) -> Example {
    let mut keys = Tensor::zeros(vec![12, 7]).unwrap();
    let mut values = Tensor::zeros(vec![12, 4]).unwrap();
    for i in 0..12 {
        keys.data_mut()[i * 7 + i / 3] = 1.;
        keys.data_mut()[i * 7 + 4 + i % 3] = 1.;
        values.data_mut()[i * 4 + TABLE[i % 3][i / 3]] = 1.;
    }
    Example {
        keys,
        values,
        start,
        end,
    }
}

fn fit(reader: &CompiledReader, width: usize) -> Planner<'_> {
    let mut p = Planner::new(reader, width).unwrap();
    for i in 0..4 {
        for (cue, row) in b"abc".iter().zip(TABLE) {
            p.observe(*cue, &example(i, row[i])).unwrap();
        }
        p.observe(b'-', &example(i, i)).unwrap();
    }
    p
}
const B: Budget = Budget {
    trials: 40,
    hops: 192,
};

#[test]
fn learned_proposals_need_feedback_to_fix_order() -> Result<()> {
    let reader = reader();
    let p = fit(&reader, 3);
    assert_eq!(p.first_proposal(b"-ba")?, [0, 1]);
    let support = [example(0, 3), example(2, 2)];
    for cues in [b"-ba", b"ab-", b"b-a"] {
        let result = p.search(cues, &support, Search::Recover(B))?;
        assert_eq!(
            (result.proposals, result.trials, result.checks, result.hops),
            (2, 2, 3, 6)
        );
        assert!(!result.widened);
        let plan = result.plan.unwrap();
        assert_eq!(plan.relations(), [1, 0]);
        let query = example(3, 0);
        let mut scores = vec![-20.; 256];
        scores[b'3' as usize] = 1.;
        assert_eq!(
            plan.merge(&reader, b"0123", &query.keys, &query.values, &mut scores)?,
            2
        );
        assert!(scores[b'1' as usize] > scores[b'3' as usize]);
    }
    Ok(())
}

#[test]
fn strict_budgets_never_commit_partial_evidence() -> Result<()> {
    let reader = reader();
    let p = fit(&reader, 3);
    let support = [example(0, 3), example(2, 2)];
    for trials in 0..=2 {
        for hops in 0..6 {
            let result = p.search(b"ab-", &support, Search::Plausible(Budget { hops, trials }))?;
            assert!(result.trials <= trials && result.hops <= hops);
            assert!(result.exhausted && result.plan.is_none());
        }
    }
    let conflict = [example(0, 2), example(0, 3)];
    let result = p.search(b"ab-", &conflict, Search::Recover(B))?;
    assert!(result.widened && result.plan.is_none());
    assert_eq!(result.trials, 40);
    Ok(())
}

#[test]
fn corrupt_cue_can_be_repaired_and_identity_costs_zero_hops() -> Result<()> {
    let reader = reader();
    let p = fit(&reader, 1);
    let support = [example(0, 2), example(1, 2)];
    assert!(
        p.search(b"a", &support, Search::Plausible(B))?
            .plan
            .is_none()
    );
    let result = p.search(b"a", &support, Search::Recover(B))?;
    assert!(result.widened);
    assert_eq!(result.plan.unwrap().relations(), [1]);
    let same = example(0, 0);
    let result = p.search(
        b"-",
        std::slice::from_ref(&same),
        Search::Recover(Budget { trials: 1, hops: 0 }),
    )?;
    assert_eq!(result.hops, 0);
    let mut logits = vec![1.; 256];
    assert_eq!(
        result
            .plan
            .unwrap()
            .merge(&reader, b"0123", &same.keys, &same.values, &mut logits)?,
        0
    );
    assert_eq!(logits, vec![1.; 256]);
    Ok(())
}

#[test]
fn tied_and_unknown_cues_match_full_ranking_prefix() {
    let reader = reader();
    for width in 1..=4 {
        let mut p = fit(&reader, width);
        p.scores.insert(b'x', vec![2, 2, 0, 2]);
        for mut code in 0..4usize.pow(width as u32) {
            let cues: Vec<_> = (0..width)
                .map(|_| {
                    let tag = b"ax-?"[code % 4];
                    code /= 4;
                    tag
                })
                .collect();
            let proposals = p.plausible(&cues);
            assert_eq!(proposals, p.rank(&cues)[..proposals.len()]);
            if cues.iter().all(|&c| c == b'?') {
                assert_eq!(proposals.len(), p.catalog_size());
            }
        }
    }
}

#[test]
fn reject_empty_or_corrupted_examples_before_verification() {
    let reader = reader();
    assert!(Planner::new(&reader, 0).is_err());
    assert!(Planner::new(&reader, 5).is_err());
    let mut p = fit(&reader, 1);
    assert!(p.search(b"-", &[], Search::Exhaustive).is_err());
    assert!(
        p.search(b"aa", &[example(0, 0)], Search::Exhaustive)
            .is_err()
    );
    let mut bad = example(0, 0);
    bad.values.data_mut()[2] = f64::NAN;
    assert!(p.observe(b'x', &bad).is_err());
    assert!(p.search(b"-", &[bad], Search::Recover(B)).is_err());
}
