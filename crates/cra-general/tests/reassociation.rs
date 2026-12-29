//! The core gets sensory signals and consequences only. These tests manipulate
//! independent causes and compare ordinary tape outputs, not just graph counts.
#[path = "../examples/reassociation/world.rs"]
mod world;
use cra_general::{
    Mask, Result, Tensor,
    core::{
        Batch, GeneralCra,
        evolution::{Discovery, Finding, ReadMode, Source},
    },
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use world::{D, OBS, World, batch, correct};
fn grow(w: &World, m: &mut GeneralCra) -> Result<()> {
    for (i, (x, v)) in OBS.into_iter().enumerate() {
        let f = m.forward(&batch(&w.query(x, v)), true)?;
        let c = f.circuit(0, 5).unwrap();
        assert_eq!(c.competing, 2);
        assert!(c.survey.as_ref().is_none_or(|r| !r.applied));
        if i == 1 {
            let r = c.survey.as_ref().unwrap();
            assert_eq!(r.indexed, 96);
            assert_eq!(r.retrieved, 6);
            assert!(r.candidates > r.seeds && r.revisited > 0);
        }
        assert_eq!(
            m.observe(f, &w.goal(x, v, 1.))?.finding,
            Some(
                [
                    Finding::Opened,
                    Finding::Proposed,
                    Finding::Confirmed,
                    Finding::Retained
                ][i]
            )
        );
    }
    Ok(())
}

#[test]
fn an_aliased_value_splits_only_after_prospective_evidence() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, None)?;
    let old = m.clone();
    grow(&w, &mut m)?;
    assert_eq!(m.evolution().discoveries().collisions, 1);
    assert_eq!(m.evolution().discoveries().retained, 1);
    assert_eq!(m.weights(), old.weights());
    assert_eq!(m.evolution().units(), old.evolution().units());
    let bytes = m.snapshot()?;
    let mut copy = w.empty()?;
    copy.restore(&bytes)?;
    let mut original = None;
    for v in [0.12, 0.92] {
        let b = batch(&w.query(0.32, v));
        let prior = m.forward_controlled(&b, true, ReadMode::NoDiscovery)?;
        let y = w.goal(0.32, v, 1.);
        let raw = &prior.value("population_value").unwrap().data()[5 * D..];
        if let Some(ref first) = original {
            assert!(correct(raw, first))
        }
        original = Some(raw.try_into().unwrap());
        let p = m.forward(&b, true)?;
        assert_eq!(copy.forward_low_memory(&b, true)?.output(), p.output());
        assert!(correct(&p.output().data()[5 * D..], &y));
        let c = p.circuit(0, 5).unwrap();
        assert!(c.survey.as_ref().unwrap().applied);
        assert_eq!(c.firings.len(), 3);
        for step in &c.firings[..2] {
            assert_eq!(step.inputs[0].1, Source::Input(0));
            assert!(!step.recalled.is_empty());
        }
        for edge in c.edges() {
            let cut = m.forward_controlled(&b, true, ReadMode::WithoutEdge(edge))?;
            assert_eq!(cut.output(), prior.output());
        }
    }
    assert_eq!(bytes, m.snapshot()?);
    let f = m.forward(&batch(&w.query(0.3, 0.55)), true)?;
    let edges = f.circuit(0, 5).unwrap().edges();
    let r = m.observe(f, &w.goal(0.3, 0.55, 1.))?;
    assert_eq!(r.credited, edges.into_iter().collect::<Vec<_>>());
    assert!(r.agreement.unwrap() > 0.99);
    Ok(())
}

#[test]
fn confirmed_prefix_can_be_consumed_without_crossing_padding_or_rows() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, None)?;
    grow(&w, &mut m)?;
    let (xs, y) = w.continuation(0.62, 0.24, 1.);
    let f = m.forward(&batch(&xs), true)?;
    let stop = m.forward_controlled(&batch(&xs), true, ReadMode::NoContinuation)?;
    assert_eq!(&f.output().data()[..6 * D], &stop.output().data()[..6 * D]);
    assert!(correct(&f.output().data()[9 * D..], &y));
    assert!(!correct(&stop.output().data()[9 * D..], &y));
    assert_eq!(f.circuit(0, 9).unwrap().firings[2].prior_position, Some(5));
    let mut pad = xs.clone();
    pad.insert(2, [f64::NAN; D]);
    let mut mask = vec![true; 11];
    mask[2] = false;
    let mut next = xs[6..].to_vec();
    next.resize(11, [f64::NAN; D]);
    mask.extend((0..11).map(|i| i < 4));
    let grid = Batch::new(
        Tensor::from_vec(vec![2, 11, D], [pad.concat(), next.concat()].concat())?,
        Some(Mask::new(vec![2, 11], mask)?),
    );
    let g = m.forward(&grid, true)?;
    assert_eq!(
        &g.output().data()[10 * D..11 * D],
        &f.output().data()[9 * D..]
    );
    assert_eq!(
        &g.output().data()[11 * D..15 * D],
        m.forward(&batch(&xs[6..]), true)?.output().data()
    );
    Ok(())
}

#[test]
fn no_self_confirmation_no_duplicate_checks_and_real_rebuttal() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, None)?;
    assert!(m.set_discovery(Discovery::Disabled).is_err());
    let [(x, v), (a, b), ..] = OBS;
    let first = batch(&w.query(x, v));
    let r = m.observe(m.forward(&first, true)?, &w.original(x))?;
    assert!(r.finding.is_none());
    m.observe(m.forward(&first, true)?, &w.goal(x, v, 1.))?;
    let q = batch(&w.query(a, b));
    let snap = m.snapshot()?;
    for _ in 0..3 {
        let _ = m.forward(&q, true)?;
    }
    assert_eq!(snap, m.snapshot()?);
    let p = m.forward_controlled(&q, true, ReadMode::NoDiscovery)?;
    assert!(m.observe(p, &w.goal(a, b, 1.)).is_err());
    let r = m.observe(m.forward(&q, true)?, &w.goal(a, b, 1.))?;
    assert_eq!(r.finding, Some(Finding::Proposed));
    for _ in 0..3 {
        let r = m.observe(m.forward(&q, true)?, &w.goal(a, b, 1.))?;
        assert_eq!(r.finding, Some(Finding::Repeated));
    }
    assert_eq!(m.evolution().discoveries().retained, 0);
    let r = m.observe(m.forward(&first, true)?, &w.original(x))?;
    assert_eq!(r.finding, Some(Finding::Rejected));
    assert_eq!(m.evolution().discoveries().cases, 0);
    Ok(())
}

#[test]
fn immediate_and_deferred_discovery_agree_and_stale_receipts_cannot_vote() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, None)?;
    let mut direct = m.clone();
    grow(&w, &mut direct)?;
    for (i, (x, v)) in OBS.into_iter().enumerate() {
        let q = batch(&w.query(x, v));
        let issue = || m.defer(m.forward(&q, true)?);
        let pending = issue()?;
        let stale = issue()?;
        let r = m.settle(pending, &w.goal(x, v, 1.))?;
        if i == 3 {
            assert_eq!(r.finding, Some(Finding::Retained));
        }
        let bytes = m.snapshot()?;
        assert!(m.settle(stale, &w.goal(x, v, 1.)).is_err());
        assert_eq!(bytes, m.snapshot()?);
        let mut restored = w.empty()?;
        restored.restore(&bytes)?;
        m = restored;
    }
    assert_eq!(direct.snapshot()?, m.snapshot()?);
    let b = batch(&w.query(0.2, 0.83));
    let p = m.forward(&b, true)?;
    let edges = p.circuit(0, 5).unwrap().edges();
    let pending = m.defer(p)?;
    let r = m.settle(pending, &w.goal(0.2, 0.83, 1.))?;
    assert_eq!(r.winning_edges, edges);
    let pending = m.defer(m.forward(&b, true)?)?;
    let (xs, y) = w.old(0.1, -0.4)[2].clone();
    m.observe(m.forward(&batch(&xs), true)?, &y)?;
    assert_eq!(m.evolution().discoveries().cases, 0);
    assert!(m.settle(pending, &w.goal(0.2, 0.83, 1.)).is_err());
    Ok(())
}

#[test]
fn restore_rejects_orphaned_forward_references_and_duplicate_evidence() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, None)?;
    grow(&w, &mut m)?;
    let bytes = m.snapshot()?;
    for n in 0..4 {
        let mut doc: Value = serde_json::from_slice(&bytes[40..bytes.len() - 32]).unwrap();
        let case = &mut doc["inquiry"]["cases"][0];
        match n {
            0 => case["route"][2]["sources"][0] = json!({"Internal":2}),
            1 => case["route"][0]["unit"] = json!(999),
            2 => case["seen"][1] = case["seen"][0].clone(),
            _ => {
                case["stimulus"].as_array_mut().unwrap().pop();
            }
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
fn missing_view_can_arrive_after_the_unresolved_collision() -> Result<()> {
    let w = World::new(73);
    let mut m = w.individual(Discovery::Hnsw, Some(3))?;
    for (j, (x, v)) in OBS[..2].iter().copied().enumerate() {
        let f = m.forward(&batch(&w.query(x, v)), true)?;
        assert_eq!(
            m.observe(f, &w.goal(x, v, 1.))?.finding,
            Some([Finding::Opened, Finding::Unresolved][j])
        );
    }
    let before = m.snapshot()?;
    let mut restored = w.empty()?;
    restored.restore(&before)?;
    assert_eq!(restored.evolution().discoveries().collisions, 1);
    assert_eq!(restored.evolution().discoveries().retained, 0);
    // No composite questions during this period. Only the missing sensor.
    for j in 0..25 {
        let i = j * 7 % 25;
        let (xs, y) = w.old((i % 5) as f64 * 0.55 - 1.1, (i / 5) as f64 * 0.55 - 1.1)[3].clone();
        for a in [&mut m, &mut restored] {
            a.observe(a.forward(&batch(&xs), true)?, &y)?;
        }
    }
    for (x, v) in [OBS[2], OBS[3], (0.24, 0.84)] {
        for a in [&mut m, &mut restored] {
            a.observe(a.forward(&batch(&w.query(x, v)), true)?, &w.goal(x, v, 1.))?;
        }
    }
    assert_eq!(m.snapshot()?, restored.snapshot()?);
    assert_eq!(m.evolution().discoveries().retained, 1);
    for (x, v) in [OBS[0], OBS[1], (0.25, -0.73)] {
        let p = m.forward(&batch(&w.query(x, v)), true)?;
        assert!(correct(&p.output().data()[5 * D..], &w.goal(x, v, 1.)));
    }
    Ok(())
}
