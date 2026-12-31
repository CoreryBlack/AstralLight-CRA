//! A separate discrete test with the same shuffled alphabets as V5.
use cra_general::{
    Result,
    core::evolution::ReadMode,
    lm::{GeneralCraLm, TokenBatch},
    rng::SplitMix64,
};
use serde_json::{Value, json};
const V: usize = 30;
pub fn run(seed: u64, alphabet: u64) -> Result<Value> {
    let mut rng = SplitMix64::new(seed ^ (alphabet << 32) ^ 0x5a6c);
    let mut symbols: [i64; V] = std::array::from_fn(|i| i as i64);
    for i in (1..V).rev() {
        symbols.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let mut m = GeneralCraLm::fresh(V, 32, 8, seed)?;
    let init = m.clone();
    let input = |i: usize, range: std::ops::Range<usize>, moved: bool| {
        let mut ids = vec![symbols[i]];
        ids.extend_from_slice(&symbols[range]);
        if moved {
            ids.swap(0, 1);
        }
        TokenBatch::from_i64(vec![1, ids.len()], ids, None)
    };
    let mid = |i| 8 + (5 * i + 1) % 8;
    let target = |i: usize| symbols[(3 * i + 6) % 8];
    for _ in 0..2 {
        for i in 0..8usize {
            for (range, obj, y) in [
                (16..17, i, symbols[(i + 1) % 8]),
                (17..19, i, symbols[(i + 2) % 8]),
                (19..23, i, symbols[mid(i)]),
                (23..28, mid(i), target(i)),
            ] {
                m.observe(m.forward(&input(obj, range, false)?)?, y)?;
            }
        }
    }
    let query = |i, moved| input(i, 16..19, moved);
    let pool = (0..4)
        .map(|i| query(i, false))
        .collect::<Result<Vec<_>>>()?;
    for (i, b) in pool.iter().enumerate() {
        m.observe(m.forward(b)?, target(i))?;
    }
    // The discrete alternatives never coincide. One direct encounter
    // with a moved object precedes the self-constructed second question.
    let first = m.observe(m.forward(&query(0, true)?)?, target(0))?.finding;
    let mut second = None;
    let mut asked = None;
    let prior = m.snapshot()?;
    if let Some(q) = m.challenge(&pool, 4)? {
        assert_eq!(prior, m.snapshot()?);
        let i = (0..4).find(|&i| q.input.ids[1] == symbols[i]).unwrap();
        assert_ne!(i, 0);
        assert_eq!(q.input, query(i, true)?);
        asked = Some(i);
        second = m.settle(q.pending, target(i))?.finding;
    }
    let mut restored = init.clone();
    restored.restore(&m.snapshot()?)?;
    assert_eq!(m.weights(), init.weights());
    let top = |l: &[f64]| {
        (0..V)
            .max_by(|&i, &j| l[3 * V + i].total_cmp(&l[3 * V + j]))
            .unwrap() as i64
    };
    let (mut before, mut correct, mut motor, mut applied, mut lost) = (0, 0, 0, 0, 0);
    for i in 4..8 {
        let b = query(i, true)?;
        let p = m.forward(&b)?;
        assert_eq!(p.logits(), restored.forward_low_memory(&b)?.logits());
        let y = target(i);
        let old = top(m
            .forward_controlled(&b, ReadMode::ExactScope)?
            .logits()
            .data())
            == y;
        let hit = top(p.logits().data()) == y;
        before += usize::from(old);
        correct += usize::from(hit);
        lost += usize::from(old && !hit);
        applied += usize::from(
            p.circuit(0, 3)
                .and_then(|c| c.survey.as_ref())
                .is_some_and(|s| s.applied),
        );
        let row = &m.weights().tensor("lm_head.weight").unwrap().data()
            [y as usize * 32..(y as usize + 1) * 32];
        motor += usize::from(
            p.value("core.population_value").unwrap().data()[3 * 32..]
                .iter()
                .zip(row)
                .all(|(a, b)| (a - b).abs() < 1e-7),
        );
    }
    Ok(
        json!({"seed":seed,"alphabet":alphabet,"first":first,"asked":asked,"second":second,
        "n":4,"before":before,"correct":correct,"motor":motor,"applied":applied,"lost":lost}),
    )
}
