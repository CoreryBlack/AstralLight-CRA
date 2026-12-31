//! Same observations, different conventions. Never reveal the convention
//! when a pending question is constructed.
#[path = "../examples/presentation/language.rs"]
mod language;
#[path = "../examples/reassociation/world.rs"]
mod world;
use cra_general::{
    Mask, Result, Tensor,
    core::{
        Batch, GeneralCra,
        evolution::{Discovery, Finding, ReadMode, Source, Transfer},
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use world::{D, OBS, World, batch, correct};

type Layout = [usize; 6];
const BASE: Layout = [0, 1, 2, 3, 4, 5];
const SWAP: Layout = [0, 4, 2, 3, 1, 5];
const MOVED: Layout = [1, 2, 0, 3, 4, 5];
const STRONG: [(f64, f64); 2] = [(0.79, 0.15), (-0.85, 0.91)];
fn input(w: &World, p: Layout, (x, v): (f64, f64)) -> Batch {
    let xs = w.query(x, v);
    batch(&p.map(|i| xs[i]))
}
fn setup(w: &World) -> Result<GeneralCra> {
    let mut m = w.individual(Discovery::Hnsw, None)?;
    for (x, v) in OBS {
        m.observe(m.forward(&input(w, BASE, (x, v)), true)?, &w.goal(x, v, 1.))?;
    }
    assert_eq!(m.evolution().discoveries().retained, 1);
    Ok(m)
}
fn verify(m: &mut GeneralCra, w: &World, p: Layout) -> Result<()> {
    for ((x, v), finding) in STRONG
        .into_iter()
        .zip([Finding::Tentative, Finding::Transferred])
    {
        let r = m.observe(m.forward(&input(w, p, (x, v)), true)?, &w.goal(x, v, 1.))?;
        assert_eq!(r.finding, Some(finding));
    }
    Ok(())
}
fn status(m: &GeneralCra, w: &World, p: Layout) -> Result<Transfer> {
    let f = m.forward(&input(w, p, (0.69, 0.41)), true)?;
    Ok(f.circuit(0, 5)
        .unwrap()
        .survey
        .as_ref()
        .unwrap()
        .transfer
        .unwrap())
}

#[test]
fn coincident_correct_predictions_lead_to_a_question_not_a_vote() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    let weak = input(&w, BASE, (0., 0.));
    let pool = [weak, input(&w, BASE, STRONG[0]), input(&w, BASE, STRONG[1])];
    assert!(m.challenge(&pool, 3)?.is_none());
    let c = input(&w, SWAP, (0., 0.));
    let p = m.forward(&c, true)?;
    assert!(!p.circuit(0, 5).unwrap().survey.as_ref().unwrap().applied);
    assert_eq!(
        m.observe(p, &w.original(0.))?.finding,
        Some(Finding::Ambiguous)
    );
    let snap = m.snapshot()?;
    let mut direct = m.clone();
    assert_eq!(m.evolution().transfers().open, 1);
    for budget in [0, 1] {
        assert!(m.challenge(&pool, budget)?.is_none());
    }
    let q = m.challenge(&pool, 3)?.unwrap();
    assert_eq!(q.probes, 3);
    assert_eq!(q.pending.transfer_gap(), Some(q.gap));
    assert_eq!(q.input, input(&w, SWAP, STRONG[0]));
    assert_eq!(m.snapshot()?, snap);
    let stale = m.challenge(&pool, 3)?.unwrap();
    let y = w.goal(0.79, 0.15, 1.);
    assert!(
        direct
            .settle(m.challenge(&pool, 3)?.unwrap().pending, &y)
            .is_err()
    );
    direct.observe(direct.forward(&q.input, true)?, &y)?;
    assert_eq!(m.settle(q.pending, &y)?.finding, Some(Finding::Tentative));
    assert!(m.settle(stale.pending, &y).is_err());
    assert_eq!(m.snapshot()?, direct.snapshot()?);
    assert_eq!(
        m.observe(m.forward(&q.input, true)?, &y)?.finding,
        Some(Finding::Repeated)
    );
    assert!(m.challenge(&pool[..2], 3)?.is_none());
    let mut copy = w.empty()?;
    copy.restore(&m.snapshot()?)?;
    let q = copy.challenge(&pool, 3)?.unwrap();
    assert_eq!(q.input, input(&w, SWAP, STRONG[1]));
    assert_eq!(
        copy.settle(q.pending, &w.goal(-0.85, 0.91, 1.))?.finding,
        Some(Finding::Transferred)
    );
    assert!(copy.challenge(&pool, 3)?.is_none());
    assert_eq!(status(&copy, &w, SWAP)?, Transfer::Observed);
    assert_eq!(copy.weights(), m.weights());
    assert_eq!(copy.evolution().units(), m.evolution().units());
    Ok(())
}

#[test]
fn a_counterexample_stops_extrapolation_but_preserves_direct_evidence() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    let a = [0, 4, 3, 2, 1, 5];
    verify(&mut m, &w, a)?;
    verify(&mut m, &w, MOVED)?;
    let p = [2, 1, 0, 3, 4, 5];
    assert_eq!(status(&m, &w, p)?, Transfer::Inferred);
    assert_eq!(status(&m, &w, SWAP)?, Transfer::Inferred);
    let q = input(&w, p, STRONG[0]);
    let only = m.forward_controlled(&q, true, ReadMode::ObservedOnly)?;
    assert!(correct(&only.output().data()[5 * D..], &w.original(0.79)));
    assert!(m.observe(only, &w.original(0.79)).is_err());
    let prior = m.forward(&input(&w, p, (0., 0.)), true)?;
    assert_eq!(
        m.observe(prior, &w.original(0.))?.finding,
        Some(Finding::Ambiguous)
    );
    let check = m.challenge(&[input(&w, BASE, STRONG[0])], 1)?.unwrap();
    assert_eq!(check.input, q);
    assert_eq!(
        m.settle(check.pending, &w.original(0.79))?.finding,
        Some(Finding::Restricted)
    );
    assert_eq!(status(&m, &w, p)?, Transfer::Blocked);
    assert_eq!(status(&m, &w, SWAP)?, Transfer::Conflict);
    assert_eq!(m.evolution().transfers().blocked, 1);
    for l in [BASE, a, MOVED] {
        assert!(correct(
            &m.forward(&input(&w, l, STRONG[0]), true)?.output().data()[5 * D..],
            &w.goal(0.79, 0.15, 1.)
        ));
    }
    assert!(correct(
        &m.forward(&q, true)?.output().data()[5 * D..],
        &w.original(0.79)
    ));
    let forced = m.forward_controlled(&q, true, ReadMode::ForceTransfer)?;
    assert!(!correct(
        &forced.output().data()[5 * D..],
        &w.original(0.79)
    ));
    assert!(m.observe(forced, &w.original(0.79)).is_err());
    Ok(())
}

#[test]
fn object_address_moves_across_padding_and_supplies_a_later_unit() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    verify(&mut m, &w, MOVED)?;
    let (xs, y) = w.continuation(0.62, 0.24, 1.);
    let mut pad = MOVED.map(|i| xs[i]).to_vec();
    pad.extend_from_slice(&xs[6..]);
    pad.insert(1, [f64::NAN; D]);
    let mut mask = vec![true; pad.len()];
    mask[1] = false;
    let grid = Batch::new(
        Tensor::from_vec(vec![1, pad.len(), D], pad.concat())?,
        Some(Mask::new(vec![1, pad.len()], mask)?),
    );
    let p = m.forward(&grid, true)?;
    for step in &p.circuit(0, 6).unwrap().firings[..2] {
        assert_eq!(step.inputs[0].1, Source::Input(3));
    }
    assert!(correct(&p.output().data()[10 * D..], &y));
    let cut = m.forward_controlled(&grid, true, ReadMode::NoContinuation)?;
    assert!(!correct(&cut.output().data()[10 * D..], &y));
    Ok(())
}

#[test]
fn invalid_correspondence_and_repeated_witness_cannot_be_restored() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    verify(&mut m, &w, MOVED)?;
    let bytes = m.snapshot()?;
    for i in 0..4 {
        let mut doc: Value = serde_json::from_slice(&bytes[40..bytes.len() - 32]).unwrap();
        let row = &mut doc["inquiry"]["cases"][0]["orders"][0];
        match i {
            0 => row["layout"] = json!([0, 0, 2, 3, 4, 5]),
            1 => row["layout"] = json!([0, 1, 2, 3, 4, 6]),
            2 => row["confirmed"][1] = row["confirmed"][0].clone(),
            _ => row["blocked"] = json!(true),
        }
        let mut bad = bytes[..40].to_vec();
        serde_json::to_writer(&mut bad, &doc).unwrap();
        bad.extend(Sha256::digest(&bad));
        assert!(m.restore(&bad).is_err());
        assert_eq!(m.snapshot()?, bytes);
    }
    Ok(())
}
#[test]
fn token_model_uses_the_same_question_and_consequence_path() -> Result<()> {
    let row = language::run(73, 0)?;
    assert_eq!(row["first"], "Tentative");
    assert_eq!(row["second"], "Transferred");
    assert_eq!(row["motor"], 4);
    assert_eq!(row["applied"], 4);
    assert!(row["correct"].as_u64().unwrap() > row["before"].as_u64().unwrap());
    Ok(())
}

#[test]
fn a_failure_and_a_success_generate_a_never_presented_order() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    verify(&mut m, &w, SWAP)?;
    let rejected = [2, 0, 1, 3, 4, 5];
    let p = m.forward(&input(&w, rejected, STRONG[0]), true)?;
    assert_eq!(
        m.observe(p, &w.original(0.79))?.finding,
        Some(Finding::Restricted)
    );
    assert_eq!(m.evolution().transfers().open, 0);
    let b = m.snapshot()?;
    let variation = [0, 2, 1, 3, 4, 5];
    let q = m.challenge(&[input(&w, BASE, STRONG[0])], 1)?.unwrap();
    assert_eq!(q.input, input(&w, variation, STRONG[0]));
    assert_eq!(m.snapshot()?, b);
    assert_eq!(status(&m, &w, variation)?, Transfer::Inferred);
    assert_eq!(
        m.settle(q.pending, &w.original(0.79))?.finding,
        Some(Finding::Restricted)
    );
    assert_eq!(status(&m, &w, variation)?, Transfer::Blocked);
    assert_eq!(status(&m, &w, SWAP)?, Transfer::Observed);
    assert_eq!(status(&m, &w, [0, 1, 2, 4, 3, 5])?, Transfer::Conflict);
    Ok(())
}

#[test]
fn a_third_outcome_opens_a_separate_case_instead_of_confirming_either_method() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    let p = m.forward(&input(&w, SWAP, STRONG[0]), true)?;
    let r = m.observe(p, &w.original(-0.92))?;
    assert_eq!(r.finding, Some(Finding::Opened));
    assert_eq!(m.evolution().discoveries().cases, 2);
    assert_eq!(m.evolution().discoveries().retained, 1);
    assert_eq!(m.evolution().transfers().verified, 0);
    assert_eq!(m.evolution().transfers().blocked, 0);
    Ok(())
}
