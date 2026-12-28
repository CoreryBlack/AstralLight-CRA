use super::*;
use crate::discovery::operations::End;

fn book() -> Result<Book> {
    Book::decode(include_bytes!(
        "../../../../../../experiments/verification/cra-math-strategy-v3/methods.json"
    ))
}
fn archive(file: &str) -> Result<Archive> {
    Archive::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../experiments/verification/cra-math-operations-v4")
            .join(file),
    )
}

#[test]
fn no_method_from_missing_censored_or_duplicated_evidence() -> Result<()> {
    let b = book()?;
    let mut history = History::new(&b)?;
    assert!(history.propose().is_none());
    let mut blank = World::new("weave", 200, 0)?;
    let (library, log) = history.record(&mut blank, 0)?;
    assert!(log.probes.is_empty() && library.symbols(0)?.is_empty());
    assert!(history.propose().is_none());
    let mut task = World::new("weave", 201, 48)?;
    history.record(&mut task, 48)?;
    assert!(history.propose().is_none());
    let mut duplicate = World::new("weave", 201, 28)?;
    assert!(history.record(&mut duplicate, 28).is_err());
    assert_eq!(duplicate.counts(), (0, 0));
    assert!(
        history
            .review(
                &worlds("weave", 201..202, 48)?,
                &worlds("skew", 202..204, 28)?
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn live_history_is_sufficient_without_replaying_the_teacher() -> Result<()> {
    let b = book()?;
    let mut history = History::new(&b)?;
    for mut t in mixed(72..80)? {
        let (mem, report) = history.record(&mut t.0, t.1)?;
        assert_eq!(mem.symbols(0)?.len(), report.proof_calls);
    }
    let expected = archive("operations.json")?;
    assert_eq!(history.propose(), expected.0.proposal);
    let mut replay = history.review(&mixed(80..88)?, &mixed(88..100)?)?;
    assert_eq!(replay.0.protocol, Protocol::External);
    replay.0.protocol = Protocol::Mixed;
    assert_eq!(replay, expected);
    Ok(())
}

#[test]
fn contradictory_plans_stop_and_short_budgets_are_censored() -> Result<()> {
    let b = book()?;
    let ops = archive("operations.json")?;
    let m = b.current();
    let t = Task::new("mixed", 80, 68)?;
    let (_, audit, _) = observe(&t, 68, &m, ops.0.proposal.as_ref(), false)?;
    let failed = audit
        .attempts
        .iter()
        .find(|a| a.outcome == End::PredictionFailed)
        .unwrap();
    assert_eq!(failed.executed, 1);
    assert!(failed.inputs.len() > 1);
    let (_, working, _) = observe(&t, 68, &m, ops.active(), false)?;
    assert_eq!(working.counts.contradicted, 0);
    assert!(working.counts.completed > 0 && working.counts.prevented > 0);
    let n = working.attempts[0].start + 1;
    let (score, short, _) = observe(&Task::new("mixed", 80, n)?, n, &m, ops.active(), false)?;
    assert_eq!(score.questions, n);
    assert!(short.attempts.iter().any(|a| a.outcome == End::Interrupted));
    assert_eq!(short.counts.contradicted, 0);
    Ok(())
}

#[test]
fn sibling_exposed_after_repair_needs_fresh_adjudication() -> Result<()> {
    let first = archive("once.json")?;
    let full = archive("joint.json")?;
    assert!(first.active().is_none());
    assert!(first.0.confirmation.iter().all(Trial::harm));
    assert_eq!(full.0.rounds.first(), first.0.rounds.first());
    assert_eq!(full.0.rounds.len(), 3);
    let errors = full
        .0
        .rounds
        .iter()
        .map(|round| {
            round
                .contexts
                .iter()
                .filter(|e| e.outcome == End::PredictionFailed)
                .map(|e| full.0.proposal.as_ref().unwrap().recipes[e.recipe].keys)
                .collect::<BTreeSet<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        errors,
        vec![
            BTreeSet::from([[3, 3, 5]]),
            BTreeSet::from([[3, 5, 6]]),
            BTreeSet::new()
        ]
    );
    assert_eq!(full.active().unwrap().recipes.len(), 2);
    for t in &full.0.confirmation {
        assert!(!t.harm());
        assert!(
            !first
                .0
                .confirmation
                .iter()
                .any(|old| old.case.identity == t.case.identity)
        );
    }
    let mut regression = full.clone();
    regression.0.confirmation[0].parent.verified.insert(255);
    assert!(regression.active().is_none());
    let mut inactive = full.clone();
    for t in &mut inactive.0.confirmation {
        t.revised.operations.changed = 0;
    }
    assert!(inactive.active().is_none());
    Ok(())
}

#[test]
fn checksum_does_not_substitute_for_review_or_reproduction() -> Result<()> {
    let b = book()?;
    let mut a = archive("operations.json")?;
    let bytes = a.encode()?;
    assert_eq!(Archive::decode(&bytes)?, a);
    let mut corrupt = bytes;
    corrupt[5] ^= 1;
    assert!(Archive::decode(&corrupt).is_err());
    let mut altered = a.clone();
    altered.0.revision.as_mut().unwrap().recipes[0]
        .require
        .clear();
    assert!(altered.encode().is_err());
    let mut stale = a.clone();
    stale.0.discovery[0].trace.clear();
    assert!(stale.audit(&b).is_err());
    let mut t = Task::new("mixed", 72, 68)?;
    assert!(
        Library::default()
            .experiment(&mut t, 68, &Book::default(), &a)
            .is_err()
    );
    assert_eq!(t.counts(), (0, 0));
    a.revoke()?;
    assert!(a.revoke().is_err());
    assert!(Archive::decode(&a.encode()?)?.active().is_none());
    Ok(())
}
