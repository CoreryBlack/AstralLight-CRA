//! Domain-neutral sequence training and greedy generation on the native event scan.
use super::R;
use cra_general::{
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    rng::SplitMix64,
    train::{StepReport, Trainer},
};
use std::collections::BTreeMap;

const VOCAB: usize = 30;
const ALPHABET: &[u8] = b"0123456789+-*/=";
const STOP: u32 = 15;
const BATCH: usize = 32;
const LIMIT: usize = 4;

#[derive(Clone)]
pub struct Example {
    pub prompt: String,
    pub answer: String,
}
impl Example {
    pub fn new(prompt: String, answer: impl ToString) -> Self {
        Self {
            prompt,
            answer: answer.to_string(),
        }
    }
}
pub struct Lesson {
    pub name: &'static str,
    pub questions: Vec<Example>,
    pub updates: usize,
}

fn encode(s: &str) -> R<Vec<u32>> {
    s.bytes()
        .map(|ch| {
            ALPHABET
                .iter()
                .position(|&c| c == ch)
                .map(|v| v as u32)
                .ok_or_else(|| format!("unsupported symbol in {s}").into())
        })
        .collect()
}
fn batch(rows: &[&[u32]]) -> cra_general::Result<EventBatch> {
    let n = rows[0].len();
    assert!(n > 0 && rows.iter().all(|x| x.len() == n));
    let events = TokenBatch::from_i64(vec![VOCAB, 1], (0..VOCAB as i64).collect(), None)?;
    let steps = (0..n)
        .map(|j| rows.iter().map(|r| r[j]).collect())
        .collect();
    Ok(EventBatch { events, steps })
}

// No arithmetic, correct output length or labels are available here. Invalid
// vocabulary entries remain in the competition and in the returned transcript.
pub fn generate(model: &GeneralCraLm, prompts: &[&str], mode: WorkingMode) -> R<Vec<String>> {
    let mut tokens = prompts.iter().map(|p| encode(p)).collect::<R<Vec<_>>>()?;
    let mut out = vec![String::new(); tokens.len()];
    let mut live: Vec<_> = (0..prompts.len()).collect();
    for _ in 0..LIMIT {
        let mut groups = BTreeMap::<usize, Vec<usize>>::new();
        for i in live.drain(..) {
            groups.entry(tokens[i].len()).or_default().push(i);
        }
        for group in groups.values() {
            for ids in group.chunks(128) {
                let rows = ids
                    .iter()
                    .map(|&i| tokens[i].as_slice())
                    .collect::<Vec<_>>();
                let f = model.forward_events(&batch(&rows)?, ReadMode::Full, mode)?;
                for (&i, z) in ids.iter().zip(f.logits().data().chunks_exact(VOCAB)) {
                    let v = (0..VOCAB).max_by(|&a, &b| z[a].total_cmp(&z[b])).unwrap() as u32;
                    if v == STOP {
                        continue;
                    }
                    match ALPHABET.get(v as usize) {
                        Some(&c) => out[i].push(c as char),
                        None => out[i].push_str(&format!("<{v}>")),
                    }
                    tokens[i].push(v);
                    live.push(i);
                }
            }
        }
        if live.is_empty() {
            break;
        }
    }
    for i in live {
        out[i].push_str("<limit>");
    }
    Ok(out)
}

pub struct Pool(BTreeMap<usize, Vec<(Vec<u32>, i64)>>);
impl Pool {
    pub fn new(items: &[Example]) -> R<Self> {
        let mut by_len = BTreeMap::<usize, Vec<_>>::new();
        for item in items {
            let mut prefix = encode(&item.prompt)?;
            for target in encode(&item.answer)?.into_iter().chain([STOP]) {
                by_len
                    .entry(prefix.len())
                    .or_default()
                    .push((prefix.clone(), i64::from(target)));
                prefix.push(target);
            }
        }
        Ok(Self(by_len))
    }
    pub fn update(&self, t: &mut Trainer, r: &mut SplitMix64, lr: f64) -> R<StepReport> {
        self.update_with_mode(t, r, lr, WorkingMode::Learned)
    }
    pub fn update_with_mode(
        &self,
        t: &mut Trainer,
        r: &mut SplitMix64,
        lr: f64,
        mode: WorkingMode,
    ) -> R<StepReport> {
        self.sample(t, r, lr, None, mode)
    }
    fn sample(
        &self,
        t: &mut Trainer,
        r: &mut SplitMix64,
        lr: f64,
        missed: Option<&Pool>,
        mode: WorkingMode,
    ) -> R<StepReport> {
        let n: usize = self.0.values().map(Vec::len).sum();
        let mut pick = r.next_u64() as usize % n;
        let group = self
            .0
            .values()
            .find(|g| {
                if pick < g.len() {
                    true
                } else {
                    pick -= g.len();
                    false
                }
            })
            .unwrap();
        let mut rows = Vec::new();
        let mut y = Vec::new();
        let hard = missed
            .and_then(|pool| pool.0.get(&group[0].0.len()))
            .unwrap_or(group);
        for i in 0..BATCH {
            let group = if i % 2 == 0 { hard } else { group };
            let (p, label) = &group[r.next_u64() as usize % group.len()];
            rows.push(p.as_slice());
            y.push(*label);
        }
        Ok(t.train_events(&[], &batch(&rows)?, &y, mode, lr)?)
    }
}

// Rehearsal runs on labelled past examples only. The two arms use identical
// budgets and prompt-length samples. Only within-length sampling changes.
pub struct Review {
    all: Pool,
    missed: Pool,
}
impl Review {
    pub fn measure(model: &GeneralCraLm, bank: &[Example]) -> R<(Self, usize)> {
        Self::watch(model, bank, None)
    }
    // Optional baseline restricts priority to previously correct answers.
    pub fn watch(
        model: &GeneralCraLm,
        bank: &[Example],
        baseline: Option<&[String]>,
    ) -> R<(Self, usize)> {
        let prompts = bank.iter().map(|x| x.prompt.as_str()).collect::<Vec<_>>();
        let guesses = generate(model, &prompts, WorkingMode::Learned)?;
        let misses = bank
            .iter()
            .zip(guesses)
            .enumerate()
            .filter(|(i, (item, guess))| {
                item.answer != *guess && baseline.is_none_or(|b| b.get(*i) == Some(&item.answer))
            })
            .map(|(_, (item, _))| item.clone())
            .collect::<Vec<_>>();
        Ok((
            Self {
                all: Pool::new(bank)?,
                missed: Pool::new(&misses)?,
            },
            misses.len(),
        ))
    }
    pub fn update(
        &self,
        t: &mut Trainer,
        r: &mut SplitMix64,
        lr: f64,
        focus: bool,
    ) -> R<StepReport> {
        self.all.sample(
            t,
            r,
            lr,
            focus.then_some(&self.missed),
            WorkingMode::Learned,
        )
    }
}
