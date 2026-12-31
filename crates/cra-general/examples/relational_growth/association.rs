//! Learn to continue one anonymous trace with another. All logits come from
//! GeneralCraLm, using the same weights and optimizer as literal recall.
use super::{
    Example, Pool, R, earlier,
    experience::{END, Experience, Pair, Record, V, unpack},
};
use cra_general::{
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn batch(rows: &[&[u32]]) -> cra_general::Result<EventBatch> {
    let events = TokenBatch::from_i64(vec![V, 1], (0..V as i64).collect(), None)?;
    let steps = (0..rows[0].len())
        .map(|j| rows.iter().map(|x| x[j]).collect())
        .collect();
    Ok(EventBatch { events, steps })
}

type Prefix = (Vec<u32>, i64);
pub struct Trajectories {
    groups: Vec<Vec<Prefix>>,
    lengths: Vec<Vec<usize>>,
}
impl Trajectories {
    pub fn new(pairs: &[Pair]) -> R<Self> {
        let mut groups = BTreeMap::<(usize, usize), Vec<(Vec<u32>, i64)>>::new();
        for (x, y) in pairs {
            let mut row = x.clone();
            for token in y.iter().copied().chain([END]) {
                groups
                    .entry((x.len(), row.len()))
                    .or_default()
                    .push((row.clone(), token as i64));
                row.push(token);
            }
        }
        if groups.is_empty() {
            return Err("no aligned experiences".into());
        }
        // Equal exposure across source lengths, independent of cluster size.
        let mut sizes = BTreeMap::<usize, Vec<usize>>::new();
        let mut rows = vec![];
        for ((len, _), g) in groups {
            sizes
                .entry(len)
                .or_default()
                .extend(std::iter::repeat_n(rows.len(), g.len()));
            rows.push(g);
        }
        Ok(Self {
            groups: rows,
            lengths: sizes.into_values().collect(),
        })
    }
    pub fn update(
        &self,
        t: &mut Trainer,
        rng: &mut SplitMix64,
        lr: f64,
    ) -> R<cra_general::train::StepReport> {
        let keys = &self.lengths[rng.next_u64() as usize % self.lengths.len()];
        let g = &self.groups[keys[rng.next_u64() as usize % keys.len()]];
        let mut prefix = vec![];
        let mut labels = vec![];
        for _ in 0..32 {
            let (x, y) = &g[rng.next_u64() as usize % g.len()];
            prefix.push(x.as_slice());
            labels.push(*y);
        }
        Ok(t.train_events(&[], &batch(&prefix)?, &labels, WorkingMode::Learned, lr)?)
    }
}

pub fn fit(t: &mut Trainer, pairs: &[Pair], old: &Pool, seed: u64) -> R<Value> {
    let mix = Trajectories::new(pairs)?;
    let mut rng = SplitMix64::new(seed + 0x101);
    let mut review = SplitMix64::new(seed + 0x102);
    let mut losses = vec![];
    let mut avg = [0.; 2];
    for step in 0..3600 {
        let lr = 0.0015 * (1. - 0.8 * step as f64 / 3600.);
        avg[0] += mix.update(t, &mut rng, lr)?.loss / 200.;
        avg[1] += old.update(t, &mut review, lr)?.loss / 200.;
        if step % 8 == 7 {
            let (w, b, y) = earlier::train(0x65500000 + step / 8, 40, true)?;
            t.train_events(&w.support, &b, &y, WorkingMode::Learned, lr)?;
        }
        if step % 200 == 199 {
            losses.push(avg);
            avg = [0.; 2];
        }
    }
    Ok(json!(losses))
}

pub(super) fn decode(m: &GeneralCraLm, source: &Record) -> R<Vec<(Vec<u32>, f64)>> {
    let input = source.prefix();
    let mut beam = vec![(input.clone(), 0.)];
    let mut completed = vec![];
    const WIDTH: usize = 16;
    for _ in 0..10 {
        let rows = beam.iter().map(|(p, _)| p.as_slice()).collect::<Vec<_>>();
        let f = m.forward_events(&batch(&rows)?, ReadMode::Full, WorkingMode::Learned)?;
        let mut next = vec![];
        for ((p, total), z) in beam.iter().zip(f.logits().data().chunks_exact(V)) {
            let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_sum = max + z.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
            for (i, logit) in z.iter().enumerate() {
                let score = total + logit - log_sum;
                if i == END as usize {
                    completed.push((p[input.len()..].to_vec(), score));
                } else {
                    let mut x = p.clone();
                    x.push(i as u32);
                    next.push((x, score));
                }
            }
        }
        next.sort_by(|a, b| b.1.total_cmp(&a.1));
        next.truncate(WIDTH);
        beam = next;
    }
    completed.sort_by(|a, b| b.1.total_cmp(&a.1));
    completed.truncate(WIDTH);
    Ok(completed)
}

// Validate model-generated continuations only. Never edit, reorder, repair
// or complete one. Never allow a hypothesis to override a real observation.
pub fn imagine(
    m: &GeneralCraLm,
    history: &Experience,
    old: &[Example],
    lessons: &[Example],
) -> R<(Vec<Example>, Value)> {
    let seen = old
        .iter()
        .chain(lessons)
        .map(|e| e.prompt.as_str())
        .collect::<BTreeSet<_>>();
    let mut pending = BTreeMap::<String, BTreeSet<String>>::new();
    let mut logs = vec![];
    for e in lessons {
        let text = format!("{}{}", e.prompt, e.answer);
        let source = Record::parse(&text)?;
        let outputs = decode(m, &source)?;
        let mut traces = vec![];
        for (symbols, score) in outputs {
            let raw = source.render(&symbols);
            let (confirm, conflict) = history.check(&source, &symbols);
            let mut pass = false;
            if let Some(s) = &raw {
                if let Ok(c) = unpack(s) {
                    if !seen.contains(c.prompt.as_str()) && confirm >= 2 && conflict == 0 {
                        pass = true;
                        pending.entry(c.prompt).or_default().insert(c.answer);
                    }
                }
            }
            traces.push(json!({"text":raw,"symbols":symbols,"logp":score,"support":confirm,"conflicts":conflict,"pass":pass}));
        }
        logs.push(json!({"source":text,"candidates":traces}));
    }
    let inferred = pending
        .into_iter()
        .filter_map(|(p, y)| {
            if y.len() == 1 {
                Some(Example::new(p, y.into_iter().next().unwrap()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    let promoted = inferred
        .iter()
        .map(|e| format!("{}{}", e.prompt, e.answer))
        .collect::<Vec<_>>();
    Ok((inferred, json!({"proposals":logs,"promoted":promoted})))
}
