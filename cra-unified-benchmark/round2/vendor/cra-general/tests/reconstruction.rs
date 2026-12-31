//! The model never sees the predicate used by the environment. In particular
//! the first four presentations cannot distinguish a single dependency from
//! the conjunction introduced later.
#[path = "../examples/reassociation/world.rs"]
mod world;
use cra_general::{
    Result,
    core::{
        Batch, GeneralCra,
        evolution::{ContextReport, Discovery, Finding, ReadMode, Relation, Transfer},
    },
    lm::{GeneralCraLm, TokenBatch},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use world::{D, OBS, World, batch, correct};

type P = [usize; 6];
const A: P = [5, 0, 1, 2, 3, 4];
const B: P = [5, 0, 2, 1, 3, 4];
const C: P = [0, 5, 1, 2, 3, 4];
const E: P = [0, 5, 2, 1, 3, 4];
const COUNTER: P = [5, 0, 1, 2, 4, 3];
const STRONG: [(f64, f64); 2] = [(0.79, 0.15), (-0.85, 0.91)];

fn input(w: &World, p: P, (x, v): (f64, f64)) -> Batch {
    let rows = w.query(x, v);
    batch(&p.map(|i| rows[i]))
}
fn setup(w: &World) -> Result<GeneralCra> {
    let mut m = w.individual(Discovery::Hnsw, None)?;
    for (x, v) in OBS {
        m.observe(m.forward(&batch(&w.query(x, v)), true)?, &w.goal(x, v, 1.))?;
    }
    Ok(m)
}
fn issue(m: &mut GeneralCra, w: &World, p: P, yes: bool) -> Result<()> {
    for (i, &(x, v)) in STRONG.iter().take(if yes { 2 } else { 1 }).enumerate() {
        let f = m.forward(&input(w, p, (x, v)), true)?;
        let y = if yes { w.goal(x, v, 1.) } else { w.original(x) };
        let got = m.observe(f, &y)?.finding;
        assert_eq!(
            got,
            Some(if yes {
                [Finding::Tentative, Finding::Transferred][i]
            } else {
                Finding::Restricted
            })
        );
    }
    Ok(())
}
fn status(m: &GeneralCra, w: &World, p: P) -> Result<Transfer> {
    let f = m.forward(&input(w, p, (0.72, 0.22)), true)?;
    Ok(f.circuit(0, 5)
        .unwrap()
        .survey
        .as_ref()
        .unwrap()
        .transfer
        .unwrap())
}
fn contexts(m: &GeneralCra) -> Vec<ContextReport> {
    m.evolution().representations().remove(0).contexts
}

#[test]
fn only_the_refuted_context_is_refined_and_rechecked() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    let weights = m.weights().clone();
    let units = m.evolution().units();
    let prior = m.clone();
    issue(&mut m, &w, A, true)?;
    issue(&mut m, &w, B, false)?;
    assert_eq!(contexts(&m).len(), 2);
    assert!(
        contexts(&m)
            .iter()
            .all(|c| !c.validated && c.conditions[0].relation == Relation(1, 2))
    );
    // Neither a repeated exposure nor reading an unfamiliar stimulus can vote.
    let replay = m.forward(&input(&w, A, STRONG[0]), true)?;
    let (x, v) = STRONG[0];
    assert_eq!(
        m.observe(replay, &w.goal(x, v, 1.))?.finding,
        Some(Finding::Transferred)
    );
    let _ = m.forward(&input(&w, C, STRONG[0]), true)?;
    assert!(contexts(&m).iter().all(|c| !c.validated));
    issue(&mut m, &w, C, true)?;
    issue(&mut m, &w, E, false)?;
    let stable = contexts(&m).remove(0);
    assert!(stable.validated && !stable.conditions[0].before);
    let other = [1, 5, 2, 0, 3, 4];
    let unaffected = [2, 5, 1, 0, 4, 3];
    let old = m.forward(&input(&w, unaffected, STRONG[0]), true)?;
    assert_eq!(status(&m, &w, unaffected)?, Transfer::Excluded);
    assert_eq!(status(&m, &w, COUNTER)?, Transfer::Local);
    let stale = m.defer(m.forward(&input(&w, other, STRONG[0]), true)?)?;
    let pending = m.defer(m.forward(&input(&w, COUNTER, STRONG[0]), true)?)?;
    let mut direct = m.clone();
    issue(&mut direct, &w, COUNTER, false)?;
    let r = m.settle(pending, &w.original(0.79))?;
    assert_eq!(r.finding, Some(Finding::Restricted));
    assert_eq!(direct.snapshot()?, m.snapshot()?);
    assert!(m.settle(stale, &w.goal(0.79, 0.15, 1.)).is_err());
    let cells = contexts(&m);
    assert_eq!(cells.len(), 3);
    assert_eq!(cells[0], stable);
    for c in &cells[1..] {
        assert!(!c.validated);
        assert_eq!(c.conditions[1].relation, Relation(3, 4));
    }
    assert_eq!(status(&m, &w, COUNTER)?, Transfer::Blocked);
    assert_eq!(
        m.forward(&input(&w, unaffected, STRONG[0]), true)?.output(),
        old.output()
    );
    issue(&mut m, &w, [0, 1, 2, 4, 3, 5], false)?;
    issue(&mut m, &w, [0, 1, 2, 3, 5, 4], true)?;
    assert_eq!(contexts(&m)[0], stable);
    assert!(contexts(&m).iter().all(|c| c.validated));
    assert_eq!(status(&m, &w, other)?, Transfer::Local);
    assert_eq!(status(&m, &w, [0, 1, 5, 2, 4, 3])?, Transfer::Excluded);
    let q = input(&w, other, STRONG[0]);
    let full = m.forward(&q, true)?;
    assert!(correct(
        &full.output().data()[5 * D..],
        &w.goal(0.79, 0.15, 1.)
    ));
    let pair = m.forward_controlled(&q, true, ReadMode::Pairwise)?;
    assert_ne!(pair.output(), full.output());
    for r in [Relation(1, 2), Relation(3, 4)] {
        let cut = m.forward_controlled(&q, true, ReadMode::WithoutRelation(r))?;
        assert_eq!(cut.output(), pair.output());
        assert!(m.observe(cut, &w.original(0.79)).is_err());
    }
    let sham = m.forward_controlled(&q, true, ReadMode::WithoutRelation(Relation(0, 5)))?;
    assert_eq!(sham.output(), full.output());
    let (mut xs, y) = w.continuation(0.79, 0.15, 1.);
    let prefix = other.map(|i| xs[i]);
    xs[..6].copy_from_slice(&prefix);
    let f = m.forward(&batch(&xs), true)?;
    assert!(correct(&f.output().data()[9 * D..], &y));
    assert_eq!(m.evolution().units(), units);
    for edge in prior.evolution().edges() {
        assert_eq!(m.evolution().credit(edge), prior.evolution().credit(edge));
    }
    assert_eq!(m.weights(), &weights);
    Ok(())
}

#[test]
fn mismatched_material_many_differences_and_disputed_outcomes_cannot_localize() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    issue(&mut m, &w, A, true)?;
    let p = m.forward(&input(&w, B, (0.71, 0.23)), true)?;
    m.observe(p, &w.original(0.71))?;
    assert_eq!(contexts(&m).len(), 1);
    issue(&mut m, &w, [5, 0, 4, 3, 2, 1], false)?;
    assert_eq!(contexts(&m).len(), 1);
    let mut m = setup(&w)?;
    issue(&mut m, &w, A, true)?;
    issue(&mut m, &w, B, false)?;
    assert_eq!(contexts(&m).len(), 2);
    issue(&mut m, &w, A, false)?;
    assert_eq!(contexts(&m).len(), 1);
    assert!(contexts(&m)[0].conditions.is_empty());
    Ok(())
}

#[test]
fn the_cache_is_regenerated_and_duplicate_witness_times_are_invalid() -> Result<()> {
    let w = World::new(73);
    let mut m = setup(&w)?;
    for (p, y) in [(A, true), (B, false), (C, true), (E, false)] {
        issue(&mut m, &w, p, y)?;
    }
    let bytes = m.snapshot()?;
    let mut copy = w.empty()?;
    copy.restore(&bytes)?;
    assert_eq!(contexts(&copy), contexts(&m));
    assert_eq!(bytes, copy.snapshot()?);
    for k in 0..3 {
        let mut doc: Value = serde_json::from_slice(&bytes[40..bytes.len() - 32]).unwrap();
        let rows = &mut doc["inquiry"]["cases"][0]["orders"];
        match k {
            0 => rows[2]["witness"]["started"] = rows[0]["witness"]["completed"].clone(),
            1 => rows[0]["witness"]["completed"] = json!(0),
            _ => rows[0]["disputed"] = json!(true),
        }
        let mut bad = bytes[..40].to_vec();
        serde_json::to_writer(&mut bad, &doc).unwrap();
        bad.extend(Sha256::digest(&bad));
        assert!(copy.restore(&bad).is_err());
        assert_eq!(bytes, copy.snapshot()?);
    }
    Ok(())
}

#[test]
fn a_token_individual_also_reuses_the_verified_contrast() -> Result<()> {
    let mut m = GeneralCraLm::fresh(30, 32, 8, 73)?;
    let seq = |ids: Vec<i64>| TokenBatch::from_i64(vec![1, ids.len()], ids, None);
    let mid = |i| 8 + (5 * i + 1) % 8;
    let new = |i| (3 * i + 6) % 8;
    for _ in 0..2 {
        for i in 0..8i64 {
            for (xs, y) in [
                (vec![i, 16], (i + 1) % 8),
                (vec![i, 17, 18], (i + 2) % 8),
                (vec![i, 19, 20, 21, 22], mid(i)),
                (vec![mid(i), 23, 24, 25, 26, 27], new(i)),
            ] {
                m.observe(m.forward(&seq(xs)?)?, y)?;
            }
        }
    }
    let q = |p: [usize; 4], i: i64| seq(p.map(|j| [i, 16, 17, 18][j]).to_vec());
    for i in 0..4 {
        m.observe(m.forward(&q([0, 1, 2, 3], i)?)?, new(i))?;
    }
    for (p, yes) in [
        ([3, 0, 1, 2], true),
        ([3, 0, 2, 1], false),
        ([0, 3, 1, 2], true),
        ([0, 3, 2, 1], false),
    ] {
        for i in 0..if yes { 2 } else { 1 } {
            let pending = m.defer(m.forward(&q(p, i)?)?)?;
            m.settle(pending, if yes { new(i) } else { (i + 3) % 8 })?;
        }
    }
    let contexts = &m.evolution().representations()[0].contexts;
    assert_eq!(contexts.len(), 2);
    assert!(
        contexts
            .iter()
            .all(|c| c.validated && c.conditions[0].relation == Relation(1, 2))
    );
    for i in 4..8 {
        for (p, yes) in [([0, 1, 3, 2], true), ([0, 2, 3, 1], false)] {
            let f = m.forward(&q(p, i)?)?;
            let s = f.circuit(0, 3).unwrap().survey.as_ref().unwrap();
            assert_eq!(
                s.transfer,
                Some(if yes {
                    Transfer::Local
                } else {
                    Transfer::Excluded
                })
            );
            let y = if yes { new(i) } else { (i + 3) % 8 } as usize;
            let row = &m.weights().tensor("lm_head.weight").unwrap().data()[32 * y..32 * (y + 1)];
            assert!(
                f.value("core.population_value").unwrap().data()[96..]
                    .iter()
                    .zip(row)
                    .all(|(x, y)| (x - y).abs() < 1e-7)
            );
        }
    }
    Ok(())
}
