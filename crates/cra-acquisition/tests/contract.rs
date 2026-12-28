//! Deterministic logic/inference fixtures. No language-model fitting or backward pass.
use anyhow::Result;
use cra_acquisition::{Archive, Equation, Executor, Status, Strategy, Verdict, World};
use std::collections::BTreeSet;

fn fixture() -> Result<(World, Archive)> {
    let a = World::new(0, 17)?;
    let mut archive = Archive::default();
    let journal = archive.inspect(&a, Strategy::Disagreement, 16)?;
    assert!(
        journal
            .decisions
            .iter()
            .all(|d| d.outcome == Status::Verified)
    );
    assert_eq!(journal.proof_calls, 5);
    assert_eq!(journal.prior_audits, 0);
    assert!(journal.probes.iter().all(|p| p.after < p.before));
    let rows = journal.transcript();
    assert_eq!(rows.len(), 5 + journal.probes.len());
    assert!(rows.len() <= 21);
    assert!(rows.iter().all(|r| r.world == 0 && r.input % 4 != 3));
    assert_eq!(
        rows.iter()
            .map(|r| (r.op, r.input))
            .collect::<BTreeSet<_>>()
            .len(),
        rows.len()
    );
    Ok((a, archive))
}

#[test]
fn no_information_no_assertion() -> Result<()> {
    let a = World::new(0, 17)?;
    let mut m = Archive::default();
    let empty = m.clone();
    let log = m.inspect(&a, Strategy::Disagreement, 0)?;
    assert!(log.probes.is_empty());
    assert_eq!(log.decisions[0].outcome, Status::Ambiguous);
    assert_eq!(log.decisions[4].outcome, Status::MissingParents);
    assert_eq!(m, empty);
    assert_eq!(m.reason(0, 31, &[0, 4])?, None);
    assert_eq!(
        m.prove(
            0,
            &Equation {
                left: vec![1, 1],
                right: vec![]
            }
        )?,
        Verdict::Unknown
    );
    assert_eq!(m.review(0, 31, &[0], &[5])?, None);
    assert!(m.inspect(&a, Strategy::Disagreement, 17).is_err());
    assert_eq!(m, empty);
    for limit in [1, 2, 4, 8, 16] {
        let mut fresh = Archive::default();
        let log = fresh.inspect(&a, Strategy::Random(99), limit)?;
        assert!(log.probes.len() <= usize::from(limit));
        assert!(log.proof_calls <= 5);
    }
    Ok(())
}

#[test]
fn unchanged_world_needs_no_more_labels() -> Result<()> {
    let (a, mut m) = fixture()?;
    let before = m.clone();
    let audit = m.inspect(&a, Strategy::Disagreement, 0)?;
    assert_eq!(audit.proof_calls, 0);
    assert_eq!(audit.prior_audits, 5);
    assert!(audit.probes.is_empty());
    assert!(
        audit
            .decisions
            .iter()
            .all(|d| d.outcome == Status::Reconfirmed)
    );
    assert_eq!(before, m);
    Ok(())
}

#[test]
fn replacement_invalidates_dependents_and_limits_damage() -> Result<()> {
    let (a, mut m) = fixture()?;
    let mut starved = m.clone();
    let b = a.revised();
    let log = m.inspect(&b, Strategy::Disagreement, 16)?;
    assert!(
        log.decisions
            .iter()
            .filter(|d| d.outcome == Status::Reconfirmed)
            .count()
            == 2
    );
    assert!(
        log.decisions
            .iter()
            .any(|d| d.symbol < 3 && d.revoked.contains(&3) && d.revoked.contains(&4))
    );
    assert_ne!(starved, m);
    assert_eq!(log.proof_calls, 3);
    starved.inspect(&b, Strategy::Disagreement, 0)?;
    assert!(starved.bindings(0)?[3..].iter().all(Option::is_none));
    assert_eq!(starved.bindings(0)?[..3].iter().flatten().count(), 2);
    assert_eq!(starved.reason(0, 10, &[4])?, None);
    let out = m.inspect(&b.nonlocal(), Strategy::Disagreement, 16)?;
    assert!(matches!(
        out.decisions[0].outcome,
        Status::Contradicted | Status::Rejected
    ));
    assert!(m.bindings(0)?[0].is_none());
    assert_eq!(m.reason(0, 19, &[0])?, None);
    Ok(())
}

#[test]
fn persisted_rules_only_and_damaged_state_rejected() -> Result<()> {
    let (_, m) = fixture()?;
    let bytes = m.encode()?;
    let raw = String::from_utf8(bytes.clone())?;
    for forbidden in [
        "examples",
        "probes",
        "seed",
        "transcript",
        "outputs",
        "tables",
        "answers",
    ] {
        assert!(!raw.contains(forbidden));
    }
    assert_eq!(Archive::decode(&bytes)?, m);
    let mut data: serde_json::Value = serde_json::from_slice(&bytes)?;
    data["rules"]["chapters"][0][0] = serde_json::Value::Null;
    assert!(Archive::decode(&serde_json::to_vec(&data)?).is_err());
    assert!(Archive::decode(&bytes[..bytes.len() - 1]).is_err());
    assert!(m.reason(1, 64, &[0]).is_err());
    assert!(m.reason(0, 0, &[5]).is_err());
    assert!(m.reason(0, 0, &[0; 9]).is_err());
    Ok(())
}

#[test]
fn alternate_namespaces_survive_identical_symbols() -> Result<()> {
    let (a, m) = fixture()?;
    let reader = Executor::frozen()?;
    let r = a.score(&m, &reader)?;
    let totals = &r.groups["all"];
    assert_eq!(totals.cases, 320);
    assert_eq!(totals.correct, 320);
    assert_eq!(totals.exact_prefixes, 320);
    assert_eq!(totals.clean_accepted, 320);
    assert_eq!(totals.wrong_last_repaired, 320);
    assert!(totals.factored_correct > 0);
    assert_eq!(r.factored_requests, 1200);
    let mut fresh = Archive::decode(&m.encode()?)?;
    assert!(reader.infer(&fresh, 1, 55, &[4, 0])?.is_none());
    let b = World::new(1, 29)?;
    fresh.inspect(&b, Strategy::Disagreement, 16)?;
    let b_result = b.score(&fresh, &reader)?;
    assert_eq!(b_result.groups["all"].correct, 320);
    assert!(r.compare(&b_result).is_err());
    assert_ne!(fresh.bindings(0)?, fresh.bindings(1)?);
    assert_eq!(fresh.bindings(0)?, m.bindings(0)?);
    let after = a.score(&Archive::decode(&fresh.encode()?)?, &reader)?;
    let delta = r.compare(&after)?;
    assert_eq!(
        (delta.forgotten, delta.recovered, delta.prediction_changed),
        (0, 0, 0)
    );
    assert!(r.compare(&a.revised().score(&fresh, &reader)?).is_err());
    Ok(())
}

#[test]
fn check_unseen_derivations_and_do_not_echo_the_last_line() -> Result<()> {
    let (_, m) = fixture()?;
    let mut fake = vec![0; 3];
    let trace = m.review(0, 39, &[0, 1, 4], &fake)?.unwrap().trace;
    fake.clone_from(&trace);
    fake[0] = (fake[0] + 1) % 64;
    fake[2] = (fake[2] + 1) % 64;
    let fixed = m.review(0, 39, &[0, 1, 4], &fake)?.unwrap();
    assert_eq!(fixed.first_bad_line, Some(1));
    assert_eq!(fixed.trace, trace);
    let found = m.discover(0)?;
    assert!(!found.identities.is_empty());
    assert!(!found.refutations.is_empty());
    for eq in found.identities {
        assert_eq!(m.prove(0, &eq)?, Verdict::Equal { checked: 64 });
    }
    for (eq, x) in found.refutations {
        assert!(matches!(m.prove(0,&eq)?,Verdict::Counterexample{input,..} if input==x));
    }
    assert!(matches!(
        m.prove(
            0,
            &Equation {
                left: vec![0],
                right: vec![]
            }
        )?,
        Verdict::Counterexample { .. }
    ));
    Ok(())
}

#[test]
fn indistinguishable_transcripts_do_not_substitute_for_proof() -> Result<()> {
    let a = World::new(0, 17)?;
    let mut regular = Archive::default();
    let mut exceptional = Archive::default();
    let good = regular.inspect(&a, Strategy::Disagreement, 16)?;
    let bad = exceptional.inspect(&a.hidden_exception(), Strategy::Disagreement, 16)?;
    assert_eq!(good.transcript(), bad.transcript());
    assert_eq!(good.proof_calls, bad.proof_calls);
    assert_eq!(bad.decisions[4].retained, 1);
    assert_eq!(bad.decisions[4].outcome, Status::Rejected);
    let unchecked = a.hidden_exception().unverified_control(&bad.transcript())?;
    assert!(unchecked["wrong"].as_u64().unwrap() >= 16);
    let verified = a
        .hidden_exception()
        .score(&exceptional, &Executor::frozen()?)?;
    let summary = &verified.groups["all"];
    assert_eq!(summary.attempted, summary.correct);
    assert!(summary.attempted < summary.cases);
    assert_eq!(regular.bindings(0)?[..4], exceptional.bindings(0)?[..4]);
    assert!(regular.reason(0, 39, &[4, 3, 1, 2])?.is_some());
    assert!(exceptional.reason(0, 39, &[4, 3, 1, 2])?.is_none());
    assert!(
        Executor::frozen()?
            .infer(&exceptional, 0, 39, &[4, 3, 1, 2])?
            .is_none()
    );
    Ok(())
}

#[test]
fn fixed_budget_controls_share_the_ordered_exposures() -> Result<()> {
    use cra_acquisition::baselines::Memory;
    use cra_acquisition::protocol::{Protocol, transcript_id};
    let plan = Protocol {
        seed_a: 17,
        seed_b: 29,
        questions: 5,
        strategy: Strategy::Disagreement,
    };
    let rows = plan.contacts()?;
    let mut mem = Memory::default();
    let mut result = plan.symbolic()?;
    for (k, id) in ["journal_a", "journal_b"].iter().enumerate() {
        mem.ingest(&rows[k])?;
        assert_eq!(result[id]["transcript_sha256"], transcript_id(&rows[k])?);
        assert_eq!(result[id]["contact_count"], rows[k].len());
    }
    assert_eq!(result["optimizer_steps"], 0);
    assert_eq!(result["retention"]["forgotten"], 0);
    assert!(
        result["conflicts"]["different_answers"]
            .take()
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(Protocol { seed_b: 17, ..plan }.pair().is_err());
    Ok(())
}

#[test]
fn released_fixture_is_reproducible_without_training() -> Result<()> {
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../experiments/verification/cra-math-acquisition-v1/fixture.json"
    ))?;
    let actual = cra_acquisition::protocol::fixture()?;
    assert_eq!(actual["optimizer_steps"], 0);
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn reconstruction_does_not_turn_rejection_into_a_label_channel() -> Result<()> {
    let world = World::new(0, 17)?;
    let mut memory = Archive::default();
    let denied = memory.reconstruct(&world.hidden_exception(), 16)?;
    assert_eq!(denied.decisions[4].outcome, Status::Rejected);
    assert!(denied.expansions.is_empty());
    assert_eq!(denied.proof_calls, 5);
    assert!(memory.bindings(0)?[4].is_none());
    let mut other = Archive::default();
    let failed = other.reconstruct(&world.nonlocal(), 16)?;
    assert!(failed.probes.len() <= 16);
    assert!(other.bindings(0)?[0].is_none());
    assert!(
        failed
            .expansions
            .iter()
            .any(|e| e.symbol == 0 && e.origin == "all_pairs" && e.observations_reused >= 2)
    );
    assert_eq!(other.reason(0, 39, &[0])?, None);
    Ok(())
}
