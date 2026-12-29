//! Independent discrete domain. Two commuting transitions give the same
//! wrong symbol. A different pair, demonstrated only in isolation, crosses
//! a disjoint alphabet. No scalar decoder or vector task labels are used.
use cra_general::{
    Result,
    core::evolution::{Discovery, ReadMode},
    lm::{GeneralCraLm, TokenBatch},
    rng::SplitMix64,
};
use serde_json::{Value, json};
const V: usize = 30;
fn batch(x: Vec<i64>) -> Result<TokenBatch> {
    TokenBatch::from_i64(vec![1, x.len()], x, None)
}
pub fn run(seed: u64, alphabet: u64, policy: Discovery) -> Result<Value> {
    let mut rng = SplitMix64::new(seed ^ (alphabet << 32) ^ 0x5a6c);
    let mut symbols = (0..V as i64).collect::<Vec<_>>();
    for i in (1..V).rev() {
        symbols.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let mut m = GeneralCraLm::fresh(V, 32, 8, seed)?;
    m.set_discovery(policy)?;
    let init = m.clone();
    let with = |i: usize, range: std::ops::Range<usize>| {
        let mut v = vec![symbols[i]];
        v.extend_from_slice(&symbols[range]);
        batch(v)
    };
    let mid = |i| 8 + (5 * i + 1) % 8;
    let target = |i| (3 * i + 6) % 8;
    for _ in 0..2 {
        for i in 0..8usize {
            for (b, j) in [
                (with(i, 16..17)?, (i + 1) % 8),
                (with(i, 17..19)?, (i + 2) % 8),
                (with(i, 19..23)?, mid(i)),
                (with(mid(i), 23..28)?, target(i)),
            ] {
                let f = m.forward(&b)?;
                m.observe(f, symbols[j])?;
            }
        }
    }
    let mut history = vec![];
    for i in 0..4 {
        let f = m.forward(&with(i, 16..19)?)?;
        let c = f.circuit(0, 3).cloned();
        let y = symbols[target(i)];
        let r = m.observe(f, y)?;
        history.push(json!([r.compared, r.finding, c.and_then(|c| c.survey)]));
    }
    let bytes = m.snapshot()?;
    let mut other = init;
    other.restore(&bytes)?;
    assert_eq!(m.weights(), other.weights());
    let mut correct = 0;
    let mut baseline = 0;
    let mut active = 0;
    let mut motor = 0;
    let mut regression = 0;
    let mut route = None;
    for i in 4..8 {
        let b = with(i, 16..19)?;
        let p = m.forward(&b)?;
        let q = other.forward_low_memory(&b)?;
        assert_eq!(p.logits(), q.logits());
        assert_eq!(p.circuit(0, 3), q.circuit(0, 3));
        let top = |l: &[f64]| {
            (0..V)
                .max_by(|&i, &j| l[3 * V + i].total_cmp(&l[3 * V + j]))
                .unwrap() as i64
        };
        let y = symbols[target(i)];
        let hit = top(p.logits().data()) == y;
        let old = top(m
            .forward_controlled(&b, ReadMode::NoDiscovery)?
            .logits()
            .data())
            == y;
        let target = &m.weights().tensor("lm_head.weight").unwrap().data()
            [y as usize * 32..(y as usize + 1) * 32];
        motor += usize::from(
            p.value("core.population_value").unwrap().data()[3 * 32..]
                .iter()
                .zip(target)
                .all(|(a, b)| (a - b).abs() < 1e-7),
        );
        correct += usize::from(hit);
        baseline += usize::from(old);
        regression += usize::from(old && !hit);
        active += usize::from(
            p.circuit(0, 3)
                .is_some_and(|c| c.survey.as_ref().is_some_and(|s| s.applied)),
        );
        if route.is_none() {
            route = p
                .circuit(0, 3)
                .map(|c| c.firings.iter().map(|f| f.unit).collect::<Vec<_>>())
        }
    }
    Ok(
        json!({"seed":seed,"alphabet":alphabet,"policy":format!("{policy:?}"),"feedback":history,"correct":correct,"without_discovery":baseline,"active":active,"n":4,"route":route,"motor":motor,"lost":regression}),
    )
}
