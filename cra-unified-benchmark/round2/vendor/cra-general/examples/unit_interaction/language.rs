//! Same interventions through the actual vocabulary head. Symbol assignment
//! changes independently of the fresh network. No token identifies a world.
use cra_general::{
    Result,
    core::evolution::ReadMode,
    lm::{GeneralCraLm, TokenBatch},
    rng::SplitMix64,
};
use serde_json::{Value, json};
const VOCAB: usize = 18;
const N: usize = 6;
fn batch(xs: &[i64]) -> Result<TokenBatch> {
    TokenBatch::from_i64(vec![1, xs.len()], xs.to_vec(), None)
}

pub fn run(seed: u64, alphabet: u64, modes: &[(&str, ReadMode)]) -> Result<Vec<Value>> {
    let mut vocab = (0..VOCAB as i64).collect::<Vec<_>>();
    let mut rng = SplitMix64::new(seed ^ (alphabet << 32) ^ 0x123a_8444);
    for i in (1..vocab.len()).rev() {
        let j = rng.next_u64() as usize % (i + 1);
        vocab.swap(i, j);
    }
    let (a, b, c) = (vocab[N], vocab[N + 1], vocab[N + 2]);
    let f = |i: usize| (i + 1) % N;
    let g = |i: usize| (N - i) % N;
    let mut base = GeneralCraLm::fresh(VOCAB, 32, 8, seed)?;
    for _ in 0..4 {
        for i in 0..N {
            let x = vocab[i];
            for (xs, y) in [(vec![x, a], f(i)), (vec![x, b, c], g(i))] {
                let p = base.forward(&batch(&xs)?)?;
                base.observe(p, vocab[y])?;
            }
        }
    }
    let prior = base.evolution().units();
    let a_id = base
        .forward(&batch(&[vocab[0], a])?)?
        .circuit(0, 1)
        .unwrap()
        .firings[0]
        .unit;
    let b_id = base
        .forward(&batch(&[vocab[0], b, c])?)?
        .circuit(0, 2)
        .unwrap()
        .firings[0]
        .unit;
    assert_ne!(a_id, b_id);
    let mut results = vec![];
    for prefix in [false, true] {
        for invert in [false, true] {
            let prompt = |i: usize, swap: bool| {
                let x = vocab[i];
                let xs = match (swap, prefix) {
                    (false, _) => [x, a, b, c],
                    (true, false) => [x, b, c, a],
                    (true, true) => [a, x, b, c],
                };
                batch(&xs)
            };
            let target =
                |i: usize, swap: bool| vocab[if swap == invert { g(f(i)) } else { f(g(i)) }];
            let mut m = base.clone();
            let mut comparable = 0;
            for i in 0..N / 2 {
                for swap in [false, true] {
                    let p = m.forward(&prompt(i, swap)?)?;
                    let r = m.observe(p, target(i, swap))?;
                    comparable += usize::from(r.compared == 2);
                }
            }
            assert_eq!(m.weights(), base.weights());
            let state = m.snapshot()?;
            let mut restored = GeneralCraLm::fresh(VOCAB, 32, 8, seed)?;
            restored.restore(&state)?;
            let mut result = json!({"seed":seed,"alphabet":alphabet,"prefix":prefix,"invert":invert,
            "unchanged_units":prior==m.evolution().units(),"comparable":comparable});
            for &(name, mode) in modes {
                let mut score = super::Score::default();
                for i in N / 2..N {
                    for swap in [false, true] {
                        let input = prompt(i, swap)?;
                        let p = if mode == ReadMode::Full {
                            let p = m.forward(&input)?;
                            let q = restored.forward_low_memory(&input)?;
                            assert_eq!(p.logits(), q.logits());
                            assert_eq!(p.circuit(0, 3), q.circuit(0, 3));
                            p
                        } else {
                            m.forward_controlled(&input, mode)?
                        };
                        let logits = &p.logits().data()[3 * VOCAB..];
                        let pred = (0..VOCAB)
                            .max_by(|&i, &j| logits[i].total_cmp(&logits[j]))
                            .unwrap();
                        let route = if swap == invert {
                            [a_id, b_id]
                        } else {
                            [b_id, a_id]
                        };
                        score.record(p.circuit(0, 3), &route, pred as i64 == target(i, swap));
                    }
                }
                result[name] = score.counts();
            }
            assert_eq!(state, m.snapshot()?);
            results.push(result);
        }
    }
    Ok(results)
}
