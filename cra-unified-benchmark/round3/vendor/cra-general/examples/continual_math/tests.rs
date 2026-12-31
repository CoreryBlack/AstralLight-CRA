use super::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

#[test]
fn matches_all_legacy_questions_and_labels() {
    // Independently computed from cra-primary-four-v1/demo-{part}.json, sorted
    // ASCII "a<op>b=answer\n". No old solver or archived data needed at runtime.
    for (part, count, expected) in [
        (
            Some(Part::Train),
            236,
            "5f23c6336616e40e83fc6d13fadde273e6de4100d5188b951204aefdb102ca07",
        ),
        (
            Some(Part::Dev),
            39,
            "31b4dc1614a4f2c5417f68fc276f1baec5b17b48d2eed2dd9e2f85641a756b3e",
        ),
        (
            Some(Part::Test),
            47,
            "9bff8409211ccd48ad237ccc05b7c288b5c0d8ec40040d287a58820e7da2e10b",
        ),
        (
            None,
            200,
            "58078e6efc7e5bc7c9858d07d32bb1788ffbe1c30e16730f0ad27541ab13f546",
        ),
    ] {
        let items = match part {
            Some(p) => school::single(p, false)
                .into_iter()
                .chain(school::single(p, true))
                .collect(),
            None => school::transfer(),
        };
        let mut rows = items
            .iter()
            .map(|x| format!("{}{}\n", x.prompt, x.answer))
            .collect::<Vec<_>>();
        rows.sort();
        assert_eq!(rows.len(), count);
        assert_eq!(format!("{:x}", Sha256::digest(rows.concat())), expected);
    }
}

fn path(e: &Example) -> Vec<i32> {
    let expr = e.prompt.strip_suffix('=').unwrap();
    let mut at = 0;
    let mut split = vec![];
    for i in 1..=expr.len() {
        if i == expr.len() || b"+-".contains(&expr.as_bytes()[i]) {
            split.push(split.last().copied().unwrap_or(0) + expr[at..i].parse::<i32>().unwrap());
            at = i;
        }
    }
    assert_eq!(*split.last().unwrap(), e.answer.parse::<i32>().unwrap());
    split
}

#[test]
fn no_shared_prompts_or_reverse_path_leakage() {
    let mut prompts = HashSet::new();
    let mut facts = HashMap::new();
    for part in [Part::Train, Part::Dev, Part::Test] {
        for mult in [false, true] {
            for e in school::single(part, mult) {
                assert!(prompts.insert(e.prompt.clone()));
                facts.insert(e.prompt, part);
            }
        }
    }
    for e in school::transfer() {
        assert!(prompts.insert(e.prompt));
    }
    let mut paths = HashSet::new();
    for (n, items, dev) in [
        (468, school::chains(false), None),
        (110, school::chains(true), None),
        (91, school::bridge(true), Some(0)),
        (91, school::bridge(false), Some(1)),
        (4242, school::long(), None),
    ] {
        assert_eq!(items.len(), n);
        for item in items {
            let steps = path(&item);
            for (i, pair) in steps.windows(2).enumerate() {
                let op = format!("{}{:+}=", pair[0], pair[1] - pair[0]);
                assert_eq!(
                    facts[&op],
                    if dev == Some(i) {
                        Part::Dev
                    } else {
                        Part::Train
                    }
                );
            }
            if n == 468 {
                paths.insert(steps);
            } else if n == 110 {
                assert!(!paths.contains(&steps.into_iter().rev().collect::<Vec<_>>()));
            }
            assert!(prompts.insert(item.prompt));
        }
    }
}
#[test]
fn inference_is_independent_of_batch_peers_and_never_writes() -> R<()> {
    let m = GeneralCraLm::fresh(30, 32, 8, 55)?;
    let copy = m.weights().clone();
    let queries = ["9-7=", "10-3=", "3*9=", "3*9=", "2+3+1="];
    let outcomes = generate(&m, &queries, WorkingMode::Learned)?;
    for (&q, y) in queries.iter().zip(outcomes) {
        assert_eq!(generate(&m, &[q], WorkingMode::Learned)?, vec![y]);
    }
    assert_eq!(&copy, m.weights());
    assert_eq!(feedback::prompt(" 6 ÷ 2 ")?, "6/2=");
    assert!(feedback::prompt("6/2=3").is_err());
    assert!(feedback::prompt("").is_err());
    assert!(generate(&m, &["x="], WorkingMode::Learned).is_err());
    Ok(())
}
#[test]
fn no_history_when_learning_and_no_regression_means_uniform_sampling() -> R<()> {
    let mut a = start(101, true)?;
    let mut b = start(101, true)?;
    let train = school::single(Part::Train, false);
    let (review, lost) = learner::Review::watch(a.model(), &train, Some(&[]))?;
    assert_eq!(lost, 0);
    let (mut x, mut y) = (SplitMix64::new(10), SplitMix64::new(10));
    for _ in 0..4 {
        assert_eq!(
            review.update(&mut a, &mut x, 0.001, true)?,
            review.update(&mut b, &mut y, 0.001, false)?
        );
    }
    assert_eq!(a.model().weights(), b.model().weights());
    Ok(())
}
#[test]
fn review_targets_only_previously_correct_examples() -> R<()> {
    let a = start(87, true)?;
    let bank = school::single(Part::Train, true);
    let prompts = bank.iter().map(|q| q.prompt.as_str()).collect::<Vec<_>>();
    let mut baseline = generate(a.model(), &prompts, WorkingMode::Learned)?;
    let i = bank
        .iter()
        .zip(&baseline)
        .position(|(e, y)| &e.answer != y)
        .unwrap();
    baseline[i] = bank[i].answer.clone();
    assert_eq!(
        learner::Review::watch(a.model(), &bank, Some(&baseline))?.1,
        1
    );
    Ok(())
}
