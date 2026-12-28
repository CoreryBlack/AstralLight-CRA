use super::*;
use crate::discovery::representation::execution::Intervention;
fn archive(name: &str) -> Result<Archive> {
    Archive::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../experiments/verification/cra-math-representation-v5")
            .join(name),
    )
}

#[test]
fn prefix_witness_is_required_and_prior_costs_are_charged() -> Result<()> {
    let mut h = History::new()?;
    assert!(h.propose().is_none());
    let mut task = World::new("loom", 0, 48)?;
    assert!(h.record(&mut task)?);
    assert_eq!(task.counts(), (48, 0));
    assert!(h.propose().is_none());
    let mut repeated = World::new("loom", 0, 48)?;
    assert!(h.record(&mut repeated).is_err());
    assert_eq!(repeated.counts(), (0, 0));
    assert!(h.review(&tasks("loom", 0..1, 8)?).is_err());
    let mut model = archive("loom.json")?;
    assert_eq!(model.defects().count(), model.0.source.len());
    let l = &mut model.0.source[0];
    l.prefix = 1;
    assert!(model.encode().is_err());
    Ok(())
}

#[test]
fn one_observation_cannot_be_promoted_into_certainty() -> Result<()> {
    let a = archive("veil.json")?;
    let r = a.active().unwrap();
    assert_eq!(a.0.search.partial_cells, 48);
    let t = World::new("veil", 56, 12)?;
    let (log, values) = trial(&t, 12, Some(r))?;
    assert!(values.is_some());
    assert_eq!(
        (log.partial_writes, log.initialized, log.challenges),
        (4, 12, 4)
    );
    let partial = log.probes[0]
        .proposed
        .iter()
        .find(|e| e.after_mask.count_ones() == 2)
        .unwrap();
    assert_eq!(partial.before_mask, 15);
    assert!(
        log.probes
            .iter()
            .skip(1)
            .flat_map(|p| &p.proposed)
            .any(|e| {
                e.slot == partial.slot
                    && e.before_mask == partial.after_mask
                    && e.after_mask.is_power_of_two()
            })
    );
    let (wrong, none) = r.intervene(&mut t.clone(), 12, Intervention::ForceSingle)?;
    assert_eq!(wrong.status, Status::Conflict);
    assert!(none.is_none());
    assert!(!wrong.probes.last().unwrap().committed);
    let mut m = Memory::default();
    let short = m.acquire(&mut t.clone(), 11, &a)?;
    assert_eq!(
        (short.status, short.submissions, short.challenges),
        (Status::Budget, 0, 3)
    );
    assert_eq!(short.commitment, log.commitment);
    assert_eq!(m.chapters(), 0);
    Ok(())
}

#[test]
fn hidden_rejection_cannot_generate_a_new_sensor_or_a_binding() -> Result<()> {
    let a = archive("loom.json")?;
    let rejected = archive("trap.json")?;
    assert_eq!(a.0.proposal, rejected.0.proposal);
    assert!(rejected.active().is_none());
    let mut h = History::after(&a)?;
    let mut t = World::new("trap", 76, 48)?;
    assert!(!h.record(&mut t)?);
    assert_eq!(t.counts(), (8, 1));
    assert!(h.propose().is_none());
    let mut m = Memory::default();
    let mut withheld = World::new("trap", 56, 8)?;
    let fail = m.acquire(&mut withheld, 8, &a)?;
    let ok = Memory::default().acquire(&mut World::new("loom", 56, 8)?, 8, &a)?;
    assert_eq!(fail.status, Status::Rejected);
    assert_eq!(ok.commitment, fail.commitment);
    assert_eq!(
        serde_json::to_vec(&ok.probes)?,
        serde_json::to_vec(&fail.probes)?
    );
    assert_eq!(m, Memory::default());
    Ok(())
}

#[test]
fn challenge_old_writes_and_preserve_prior_chapters() -> Result<()> {
    let old = archive("loom.json")?;
    let new = archive("drift.json")?;
    let mut h = History::after(&old)?;
    assert!(h.record(&mut World::new("loom", 0, 48)?).is_err());
    assert!(h.record(&mut World::new("drift", 80, 48)?)?);
    assert!(matches!(
        h.lessons[0].defect,
        Some(Evidence::IncompatibleWrites { .. })
    ));
    assert!(new.audit(None).is_err());
    new.audit(Some(&old))?;
    let mut memory = Memory::default();
    let mut task = World::new("drift", 136, 8)?;
    let r = memory.acquire(&mut task, 8, &old)?;
    assert_eq!(
        (r.status, r.submissions, memory.chapters()),
        (Status::Conflict, 0, 0)
    );
    memory.acquire(&mut World::new("loom", 56, 8)?, 8, &old)?;
    memory.acquire(&mut World::new("drift", 136, 8)?, 8, &new)?;
    let reader = Executor::frozen()?;
    let restored = Memory::decode(&memory.encode()?)?;
    assert_eq!(restored.infer(0, 0, Some(&reader))?, Some(39));
    assert_eq!(restored.infer(1, 0, Some(&reader))?, Some(58));
    Ok(())
}

#[test]
fn rederive_even_if_storage_checksum_was_recomputed() -> Result<()> {
    let mut a = archive("turn.json")?;
    let mut changed = a.0.clone();
    changed.proposal.as_mut().unwrap().channels[0].write[1] = 0;
    assert!(Archive::decode(&encode(SCHEMA, &changed)?).is_err());
    let mut duplicate = a.0.clone();
    duplicate.checks.push(duplicate.checks[0].clone());
    assert!(Archive::decode(&encode(SCHEMA, &duplicate)?).is_err());
    let mut invalid = a.0.clone();
    invalid.source[0].public_answers[0].0 = 0;
    assert!(Archive::decode(&encode(SCHEMA, &invalid)?).is_err());
    a.revoke()?;
    assert!(a.revoke().is_err());
    let mut task = World::new("turn", 56, 8)?;
    let disabled = Archive::decode(&a.encode()?)?;
    let log = Memory::default().acquire(&mut task, 8, &disabled)?;
    assert_eq!(log.status, Status::NoRepresentation);
    assert_eq!(task.counts(), (0, 0));
    Ok(())
}
