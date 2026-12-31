//! Every branch starts from the same individual. Only the evaluator knows
//! which opportunities actually contradict a proposed explanation.
use super::*;
use cra_general::core::evolution::Pending;
use cra_general::rng::SplitMix64;

const START: [f64; 6] = [-0.95, 0.95, -0.64, 0.64, -0.37, 0.37];
const OFFERS: [f64; 12] = [
    -0.91, 0.91, -0.79, 0.79, -0.59, 0.59, -0.54, 0.54, -0.24, 0.24, -0.11, 0.11,
];

fn receipt(m: &mut GeneralCra, x: f64, first: bool) -> Result<()> {
    let p = m.forward(&World::Band.prompt(x, false, false), true)?;
    let r = m.observe(p, &signal(0, answer(x, first)))?;
    assert_eq!(r.compared, 2, "x={x} first={first} {r:?}");
    Ok(())
}

fn score(m: &GeneralCra, mode: ReadMode, relay: bool, rule: impl Fn(f64) -> bool) -> Result<usize> {
    let mut correct = 0;
    for j in 0..32 {
        let x = (j as f64 - 15.5) / 16.;
        let b = World::Band.prompt(x, false, relay);
        let p = if mode == ReadMode::Full {
            m.forward(&b, true)?
        } else {
            m.forward_controlled(&b, true, mode)?
        };
        let y = answer(x, rule(x));
        let expected = if relay { third(y) } else { signal(0, y) };
        let pred = &p.output().data()[(if relay { 4 } else { 2 }) * D..];
        correct += usize::from(pred.iter().zip(expected).all(|(p, y)| (p - y).abs() < 0.04));
    }
    Ok(correct)
}

fn opportunities(m: &GeneralCra) -> Result<Vec<Pending>> {
    OFFERS
        .iter()
        .map(|&x| m.defer(m.forward(&World::Band.prompt(x, false, false), true)?))
        .collect()
}

// A direct receipt for an unrelated third unit intervenes before settlement.
fn intervening(m: &mut GeneralCra) -> Result<()> {
    let x = 0.17;
    let p = m.forward(&batch(&[signal(0, x), signal(6, 0.), signal(7, 0.)]), true)?;
    m.observe(p, &third(x))?;
    Ok(())
}

pub fn run(base: &GeneralCra, seed: u64, invert: bool) -> Result<Value> {
    let rule = |x: f64| (x.abs() < 0.5) ^ invert;
    let mut m = base.clone();
    for x in START {
        receipt(&mut m, x, rule(x))?;
    }
    assert_eq!(m.evolution().units(), base.evolution().units());
    let snapshot = m.snapshot()?;
    let mut restored = GeneralCra::fresh(D, 16, 8, seed)?;
    restored.restore(&snapshot)?;
    let mut offers = opportunities(&restored)?;
    let selected = Pending::select_review(&offers);
    let question = selected.and_then(|i| offers[i].question());
    assert_eq!(snapshot, restored.snapshot()?);
    let before = score(&restored, ReadMode::Full, false, rule)?;
    intervening(&mut restored)?;
    let mut lag = None;
    if let Some(i) = selected {
        let x = OFFERS[i];
        let r = restored.settle(offers.swap_remove(i), &signal(0, answer(x, rule(x))))?;
        lag = Some(r.event - r.issued_after - 1);
    }
    let after = score(&restored, ReadMode::Full, false, rule)?;
    let relay = score(&restored, ReadMode::Full, true, rule)?;
    let no_recall = score(&restored, ReadMode::NoRecall, false, rule)?;
    let mut all = vec![];
    // Uniform selection expectation, evaluated after the choice is sealed.
    for (i, x) in OFFERS.into_iter().enumerate() {
        let mut control = m.clone();
        let pending = opportunities(&control)?.swap_remove(i);
        intervening(&mut control)?;
        if selected.is_some() {
            control.settle(pending, &signal(0, answer(x, rule(x))))?;
        }
        all.push(score(&control, ReadMode::Full, false, rule)?);
    }
    if let Some(i) = selected {
        assert_eq!(all[i], after);
    }
    assert_eq!(restored.weights(), base.weights());
    let stats = restored
        .evolution()
        .edges()
        .filter_map(|e| {
            let s = restored.evolution().recall(e)?;
            (s.retained > 0).then_some((e, s))
        })
        .collect::<Vec<_>>();

    // A single misleading outcome should not become a policy.
    let mut noise = base.clone();
    for (i, x) in START.into_iter().enumerate() {
        receipt(&mut noise, x, (i == 4) ^ invert)?;
    }
    let stable = |_: f64| invert;
    let mut perturb = serde_json::Map::new();
    for &(k, mode) in super::super::REVIEW_MODES {
        perturb.insert(k.to_owned(), json!(score(&noise, mode, false, stable)?));
    }
    // Change time order and the location of the two boundaries. The new
    // cases are scored verbatim even when the observations are uninformative.
    let mut rng = SplitMix64::new(seed ^ 0xcf91);
    let mut shuffled = vec![];
    for shift in [0., 0.19, -0.19] {
        let label = |x: f64| ((x - shift).abs() < 0.5) ^ invert;
        let mut cases = [-0.95, 0.95, -0.64, 0.64, -0.37, 0.37, -0.16, 0.16];
        for j in (1..cases.len()).rev() {
            cases.swap(j, rng.next_u64() as usize % (j + 1));
        }
        let mut alt = base.clone();
        let mut suppressed = 0;
        for x in cases {
            let q = World::Band.prompt(x, false, false);
            let old = alt.forward_controlled(&q, true, ReadMode::GreedyBinding)?;
            suppressed += usize::from(old.circuit(0, 2).is_none_or(|p| p.competing < 2));
            receipt(&mut alt, x, label(x))?;
        }
        let mut metrics = json!({"shift":shift,"order":cases,"greedy_suppressed":suppressed});
        for &(name, mode) in super::super::REVIEW_MODES {
            metrics[name] = json!(score(&alt, mode, false, label)?);
        }
        shuffled.push(metrics);
    }
    Ok(
        json!({"seed":seed,"invert":invert,"selected":selected.map(|i|OFFERS[i]),
        "event":question.map(|q|q.event),"lag":lag,"before":before,"after":after,"third":relay,
        "no_recall":no_recall,"uniform_branches":all,"n":32,"edges":stats,"noise":perturb,
        "shuffled":shuffled,"recall_scalars":restored.evolution().recall_scalars()}),
    )
}
