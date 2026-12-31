//! Transfer after real single-step token observations. No checkpoint or corpus.
use super::{Events, shuffle, structure};
use cra_general::{
    core::evolution::ReadMode,
    lm::{GeneralCraLm, TokenBatch},
    rng::SplitMix64,
};
use serde_json::{Value, json};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Case = (Vec<i64>, i64);

fn argmax(y: &[f64]) -> i64 {
    let mut best = 0;
    for i in 1..y.len() {
        if y[i] > y[best] {
            best = i;
        }
    }
    best as i64
}

fn predict(m: &GeneralCraLm, x: &[i64], mode: ReadMode) -> Result<(i64, usize)> {
    let b = TokenBatch::from_i64(vec![1, x.len()], x.to_vec(), None)?;
    let p = if mode == ReadMode::Full {
        m.forward(&b)?
    } else {
        m.forward_controlled(&b, mode)?
    };
    let s = &p.logits().data()[(x.len() - 1) * m.config().vocab_size..];
    Ok((
        argmax(s),
        p.circuit(0, x.len() - 1).map_or(0, |p| p.firings.len()),
    ))
}
fn score(m: &GeneralCraLm, cases: &[Case], mode: ReadMode) -> Result<Value> {
    let mut correct = 0;
    let mut composed = 0;
    for (xs, y) in cases {
        let (z, depth) = predict(m, xs, mode)?;
        correct += usize::from(z == *y);
        composed += usize::from(depth > 1);
    }
    Ok(json!({"n":cases.len(),"correct":correct,"composed":composed}))
}

pub fn run(seed: u64, world: u64) -> Result<Value> {
    let cold = GeneralCraLm::fresh(18, 32, 12, seed)?;
    let mut m = cold.clone();
    let mut rng = SplitMix64::new(seed ^ 0x15f0_b1ef ^ (world << 32));
    let mut vocab = (0..m.config().vocab_size as i64).collect::<Vec<_>>();
    shuffle(&mut vocab, &mut rng);
    let (a, b, c) = (vocab[12], vocab[13], vocab[14]);
    let mut basic = vec![];
    let mut test = vec![];
    for j in 0..4 {
        let (x, y, z) = (vocab[j], vocab[4 + j], vocab[8 + j]);
        basic.extend([(vec![x, a], y), (vec![y, b, c], z)]);
        // Each novel chain is evaluated in all 24 orders, never observed.
        for u in [x, a, b, c] {
            for v in [x, a, b, c] {
                for w in [x, a, b, c] {
                    if u == v || v == w || u == w {
                        continue;
                    }
                    let last = [x, a, b, c]
                        .into_iter()
                        .find(|i| ![u, v, w].contains(i))
                        .unwrap();
                    test.push((vec![u, v, w, last], z));
                }
            }
        }
    }
    let mut events = Events::default();
    let mut first = Value::Null;
    for pass in 0..5 {
        for (x, y) in &basic {
            let batch = TokenBatch::from_i64(vec![1, x.len()], x.clone(), None)?;
            let prediction = m.forward(&batch)?;
            events.count(m.observe(prediction, *y)?);
        }
        if pass == 0 {
            first = score(&m, &test, ReadMode::Full)?;
        }
    }
    let state = m.snapshot()?;
    let mut restored = cold.clone();
    restored.restore(&state)?;
    let mut chains = vec![];
    for cases in test.chunks_exact(24) {
        let mut right = 0;
        for (x, y) in cases {
            let prediction = predict(&m, x, ReadMode::Full)?;
            right += usize::from(prediction.0 == *y);
            assert_eq!(prediction, predict(&restored, x, ReadMode::Full)?);
            assert_eq!(
                predict(&m, x, ReadMode::Off)?,
                predict(&cold, x, ReadMode::Full)?
            );
        }
        chains.push(right);
    }
    // A supported prefix followed by an unfamiliar cue should not produce
    // a full-context memory write. Separately measure carry into the next step.
    let mut direct = 0;
    let mut carried = 0;
    let mut decisions_changed = 0;
    for (x, _) in &basic {
        let mut input = x.clone();
        input.push(vocab[15]);
        let batch = TokenBatch::from_i64(vec![1, input.len()], input, None)?;
        let full = m.forward(&batch)?;
        let without_carry = m.forward_controlled(&batch, ReadMode::ValueOnly)?;
        let offset = x.len() * m.config().vocab_size;
        let a = &full.logits().data()[offset..];
        let b = &without_carry.logits().data()[offset..];
        if full.circuit(0, x.len()).is_some() {
            direct += 1;
        } else {
            carried += usize::from(a != b);
            decisions_changed += usize::from(argmax(a) != argmax(b));
        }
    }
    let result = json!({"seed":seed,"world":world,"observed":events,"state":structure(m.evolution()),
        "after_one_pass":first,"chain_correct":chains,
        "seen":score(&m,&basic,ReadMode::Full)?,"novel":score(&m,&test,ReadMode::Full)?,
        "isolated":score(&m,&test,ReadMode::NoLinks)?,"off":score(&m,&test,ReadMode::Off)?,
        "address_only":score(&m,&test,ReadMode::AddressOnly)?,
        "value_only":score(&m,&test,ReadMode::ValueOnly)?,
        "unfamiliar":{"n":basic.len(),"direct":direct,"carry_changed_logits":carried,"carry_changed_top1":decisions_changed}});
    assert_eq!(state, m.snapshot()?);
    assert_eq!(cold.weights(), m.weights());
    Ok(result)
}
