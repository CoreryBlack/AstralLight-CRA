//! Episodic self-review using the same adaptive event scan and weights.
//! The world supplies event boundaries and observed outcomes, never masks.
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    rng::SplitMix64,
};
use std::collections::BTreeMap;
type Gradient = BTreeMap<String, Vec<f64>>;
const KEY: &str = "position_embedding.weight";
const D: usize = 16;
type Features = [f64; D];
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn norm(g: &Gradient) -> f64 {
    g.values().flatten().map(|v| v * v).sum::<f64>().sqrt()
}
fn input(m: &GeneralCraLm, rows: &[Vec<u32>]) -> Result<EventBatch> {
    let n = m.config().vocab_size;
    if rows.is_empty()
        || rows[0].is_empty()
        || rows
            .iter()
            .any(|r| r.len() != rows[0].len() || r.iter().any(|x| *x as usize > n))
    {
        return Err(Error::Shape("invalid review rows".into()));
    }
    // A hole is a separate two-token event. Every vocabulary ID, including
    // the last, remains a legal one-token observation and prediction.
    let events = if rows.iter().flatten().any(|&x| x as usize == n) {
        let mut ids: Vec<i64> = (0..n as i64).flat_map(|x| [x, -1]).collect();
        ids.extend([0, 0]);
        let valid = crate::Mask::new(vec![n + 1, 2], ids.iter().map(|x| *x >= 0).collect())?;
        TokenBatch::from_i64(vec![n + 1, 2], ids, Some(valid))?
    } else {
        TokenBatch::from_i64(vec![n, 1], (0..n as i64).collect(), None)?
    };
    Ok(EventBatch {
        events,
        steps: (0..rows[0].len())
            .map(|i| rows.iter().map(|r| r[i]).collect())
            .collect(),
    })
}
fn read(m: &GeneralCraLm, rows: &[Vec<u32>]) -> Result<crate::lm::working::WorkingForward> {
    m.forward_events(&input(m, rows)?, ReadMode::Full, WorkingMode::Adaptive)
}
/// Each missing event sees the same incomplete record, cyclically ordered
/// from after the query up to its predecessor so the native next-event readout
/// sees both sides. No predicted or target symbol is fed to other queries.
fn queries(visible: &[Option<u32>], blank: u32) -> Vec<Vec<u32>> {
    (0..visible.len())
        .filter(|&i| visible[i].is_none())
        .map(|i| {
            (1..visible.len())
                .map(|j| visible[(i + j) % visible.len()].unwrap_or(blank))
                .collect()
        })
        .collect()
}
pub fn restore(m: &GeneralCraLm, visible: &[Option<u32>]) -> Result<Vec<u32>> {
    let n = m.config().vocab_size;
    if visible.len() < 2 || visible.iter().flatten().any(|x| *x as usize >= n) {
        return Err(Error::Value("bad visible record".into()));
    }
    let rows = queries(visible, n as u32);
    let mut restored = visible
        .iter()
        .map(|v| v.unwrap_or_default())
        .collect::<Vec<_>>();
    if !rows.is_empty() {
        let f = read(m, &rows)?;
        let mut outputs = f.logits().data().chunks_exact(n);
        for (i, v) in visible.iter().enumerate() {
            if v.is_none() {
                restored[i] = argmax(outputs.next().unwrap());
            }
        }
    }
    Ok(restored)
}
fn argmax(v: &[f64]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}
fn apply(m: &mut GeneralCraLm, g: &Gradient, scale: f64) -> Result<()> {
    if !scale.is_finite()
        || g.iter().any(|(k, row)| {
            m.weights().tensor(k).is_none_or(|v| {
                v.numel() != row.len()
                    || v.data()
                        .iter()
                        .zip(row)
                        .any(|(x, y)| !(x + scale * y).is_finite())
            })
        })
    {
        return Err(Error::Value("invalid review update".into()));
    }
    for (k, row) in g {
        for (x, y) in m
            .weights_mut()
            .tensor_mut(k)
            .unwrap()
            .data_mut()
            .iter_mut()
            .zip(row)
        {
            *x += scale * y;
        }
    }
    Ok(())
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Learn,
    Fixed,
    Random,
    Reverse,
    Off,
}
struct Episode {
    tokens: Vec<u32>,
    features: Vec<Features>,
}
pub struct Pending {
    score: [Features; 4],
    change: Gradient,
}
pub struct Review {
    episodes: Vec<Episode>,
    pending: Option<Pending>,
    mode: Mode,
    gated: bool,
    rng: SplitMix64,
    rate: f64,
    meta: f64,
}
#[derive(Debug, Default, serde::Serialize)]
pub struct Decision {
    pub index: Option<usize>,
    pub probability: f64,
    pub mask: Vec<bool>,
    pub predictions: Vec<u32>,
    pub mismatch: usize,
    pub eligible: bool,
    pub write_probability: Option<f64>,
}
impl Review {
    pub fn new(mode: Mode, seed: u64, rate: f64, meta: f64) -> Result<Self> {
        if !rate.is_finite() || rate <= 0. || !meta.is_finite() || meta < 0. {
            return Err(Error::Value("invalid review rates".into()));
        }
        Ok(Self {
            episodes: vec![],
            pending: None,
            mode,
            gated: false,
            rng: SplitMix64::new(seed),
            rate,
            meta,
        })
    }
    pub fn gated(mut self) -> Self {
        self.gated = true;
        self
    }
    pub fn defer(&mut self) -> Option<Pending> {
        self.pending.take()
    }
    pub fn resolve(
        &mut self,
        m: &mut GeneralCraLm,
        p: Pending,
        score: impl Fn(&GeneralCraLm) -> Result<f64>,
    ) -> Result<f64> {
        if self.pending.is_some() {
            return Err(Error::Value("unsettled review".into()));
        }
        self.pending = Some(p);
        Ok(self.settle(m, score)?.unwrap())
    }
    /// Store observations and activity summaries. Outcome is an external
    /// receipt for each event, not a target for selecting that event.
    pub fn remember(&mut self, m: &GeneralCraLm, tokens: &[u32], outcome: &[f64]) -> Result<()> {
        let w = m.config().width;
        if tokens.len() < 2
            || tokens.len() != outcome.len()
            || tokens.iter().any(|x| *x as usize >= m.config().vocab_size)
            || outcome.iter().any(|x| !(-1.0..=1.0).contains(x))
            || m.config().max_tokens < 4
            || w * 4 < 4 * D
        {
            return Err(Error::Value("invalid review episode".into()));
        }
        let f = read(m, &[tokens.to_vec()])?;
        let mut features = vec![];
        for (t, &r) in outcome.iter().enumerate() {
            let mut x = [0.; D];
            x[0] = 1.;
            x[1] = r;
            for (j, v) in [f.state(t).unwrap(), f.trace(t).unwrap()]
                .iter()
                .enumerate()
            {
                for (i, &y) in v.data().iter().enumerate() {
                    x[2 + 7 * j + i % 7] += y * 7. / w as f64;
                }
            }
            features.push(x);
        }
        self.episodes.push(Episode {
            tokens: tokens.to_vec(),
            features,
        });
        Ok(())
    }
    /// Credit a previous review only after the next external interaction.
    /// The callback scores the already observed outcome on the two policies.
    pub fn settle(
        &mut self,
        m: &mut GeneralCraLm,
        score: impl Fn(&GeneralCraLm) -> Result<f64>,
    ) -> Result<Option<f64>> {
        let Some(p) = self.pending.as_ref() else {
            return Ok(None);
        };
        let mut shadow = m.clone();
        apply(&mut shadow, &p.change, -1.)?;
        let gain = score(m)? - score(&shadow)?;
        if !gain.is_finite() {
            return Err(Error::Value("nonfinite delayed evidence".into()));
        }
        let scale = match self.mode {
            Mode::Learn => self.meta,
            Mode::Reverse => -self.meta,
            _ => 0.,
        } * (gain / self.rate).tanh();
        if m.config().max_tokens < 4 || m.config().width * 4 < 4 * D {
            return Err(Error::Shape("incompatible review model".into()));
        }
        let k = (m.config().max_tokens - 4) * m.config().width;
        let tensor = m.weights_mut().tensor_mut(KEY).unwrap();
        let slice = &mut tensor.data_mut()[k..k + 4 * D];
        let next: Vec<_> = slice
            .iter()
            .zip(p.score.iter().flatten())
            .map(|(x, s)| x + scale * s)
            .collect();
        if next.iter().any(|x| !x.is_finite()) {
            return Err(Error::Value("bad policy update".into()));
        }
        slice.copy_from_slice(&next);
        self.pending = None;
        Ok(Some(gain))
    }
    pub fn consider(&mut self, m: &mut GeneralCraLm) -> Result<Decision> {
        if self.pending.is_some() {
            return Err(Error::Value("missing delayed evaluation".into()));
        }
        if self.episodes.is_empty() || self.mode == Mode::Off {
            return Ok(Decision::default());
        }
        if m.config().max_tokens < 4 || m.config().width * 4 < 4 * D {
            return Err(Error::Shape("incompatible review model".into()));
        }
        let k = (m.config().max_tokens - 4) * m.config().width;
        let weights = &m.weights().tensor(KEY).unwrap().data()[k..];
        let random = self.mode == Mode::Random;
        let logit = |i: usize, x: &Features| {
            if random {
                0.
            } else {
                weights[i * D..(i + 1) * D]
                    .iter()
                    .zip(x)
                    .map(|(w, x)| w * x)
                    .sum()
            }
        };
        let last = |e: &Episode| *e.features.last().unwrap();
        let current = last(self.episodes.last().unwrap());
        let probability = sigmoid(logit(0, &current));
        let mut d = Decision {
            probability,
            ..Default::default()
        };
        if self.rng.unit() >= probability {
            return Ok(d);
        }
        let mut score = [[0.; D]; 4];
        score[0] = current.map(|x| x * (1. - probability));
        let key = |e: &Episode| {
            let mut x = last(e);
            for i in 0..D {
                x[i] *= current[i];
            }
            x[1] = e.features.iter().map(|v| v[1]).sum::<f64>() / e.features.len() as f64;
            x
        };
        let mut probs: Vec<_> = self.episodes.iter().map(|e| logit(1, &key(e))).collect();
        let max = probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut probs {
            *x = (*x - max).exp();
        }
        let sum = probs.iter().sum::<f64>();
        let mut u = self.rng.unit() * sum;
        let idx = probs
            .iter()
            .position(|v| {
                u -= v;
                u < 0.
            })
            .unwrap_or(probs.len() - 1);
        d.index = Some(idx);
        let e = &self.episodes[idx];
        score[1] = key(e);
        for (ep, p) in self.episodes.iter().zip(probs) {
            for (v, z) in score[1].iter_mut().zip(key(ep)) {
                *v -= p / sum * z;
            }
        }
        let mut visible = vec![];
        let mut labels = vec![];
        for (&token, x) in e.tokens.iter().zip(&e.features) {
            let p = sigmoid(logit(2, x));
            let hide = self.rng.unit() < p;
            for (v, z) in score[2].iter_mut().zip(x) {
                *v += (f64::from(hide) - p) * z;
            }
            d.mask.push(hide);
            visible.push((!hide).then_some(token));
            if hide {
                labels.push(token as i64);
            }
        }
        if labels.is_empty() {
            return Ok(d);
        }
        let n = m.config().vocab_size;
        let f = read(m, &queries(&visible, n as u32))?;
        d.predictions = f.logits().data().chunks_exact(n).map(argmax).collect();
        d.mismatch = d
            .predictions
            .iter()
            .zip(&labels)
            .filter(|(x, y)| **x as i64 != **y)
            .count();
        if self.gated {
            // The fourth shared readout sees the attempted retrieval and
            // original receipts, without any hand-set trust or error cutoff.
            let mut info = [0.; D];
            for (j, x) in e.features.iter().enumerate() {
                if d.mask[j] {
                    for (v, z) in info.iter_mut().zip(x) {
                        *v += z / labels.len() as f64;
                    }
                }
            }
            info[2] = d.mismatch as f64 / labels.len() as f64;
            let probability = sigmoid(logit(3, &info));
            d.write_probability = Some(probability);
            if self.rng.unit() >= probability {
                return Ok(d);
            }
            score[3] = info.map(|x| x * (1. - probability));
        }
        let (_, mut g) = f.backward(&labels)?;
        let length = norm(&g).max(1e-12);
        for x in g.values_mut().flatten() {
            *x *= -self.rate / length;
        }
        apply(m, &g, 1.)?;
        self.pending = Some(Pending { score, change: g });
        d.eligible = true;
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_last_token_is_not_a_hole_and_queries_do_not_leak() -> Result<()> {
        let m = GeneralCraLm::fresh(30, 32, 8, 12)?;
        let v = [Some(29), None, Some(0), None];
        assert_eq!(queries(&v, 30), vec![vec![0, 30, 29], vec![29, 30, 0]]);
        let restored = restore(&m, &v)?;
        assert_eq!(restored[0], 29);
        assert_eq!(restored[2], 0);
        let mut r = Review::new(Mode::Learn, 14, 0.001, 0.01)?;
        r.remember(&m, &[29, 29], &[-1., 1.])?;
        assert!(r.remember(&m, &[30, 0], &[0., 1.]).is_err());
        assert_eq!(r.episodes.len(), 1);
        Ok(())
    }
    #[test]
    fn shadow_removes_only_the_write_and_credit_changes_shared_weights() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 54)?;
        let init = m.clone();
        let mut r = Review::new(Mode::Learn, 52, 0.001, 0.01)?.gated();
        r.remember(&m, &[2, 29, 4, 7], &[0., -1., 0., 1.])?;
        for _ in 0..100 {
            if r.consider(&mut m)?.eligible {
                break;
            }
        }
        assert!(r.pending.is_some());
        assert!(r.consider(&mut m).is_err());
        let distance = |x: &GeneralCraLm| -> Result<f64> {
            Ok(x.weights()
                .iter()
                .map(|(k, v)| {
                    v.data()
                        .iter()
                        .zip(init.weights().tensor(k).unwrap().data())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f64>()
                })
                .sum::<f64>()
                .sqrt())
        };
        let p = r.defer().unwrap();
        let gain = r.resolve(&mut m, p, distance)?;
        assert!((gain - 0.001).abs() < 1e-10);
        assert!(distance(&m)? > gain);
        assert!(r.settle(&mut m, |_| panic!())?.is_none());
        Ok(())
    }
    #[test]
    fn off_never_writes_and_missing_targets_cannot_affect_visible_inputs() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 54)?;
        let mut r = Review::new(Mode::Off, 1, 0.001, 0.01)?;
        let mut rows = vec![];
        for x in [1, 2] {
            let ep = [2, x, 3, 4];
            r.remember(&m, &ep, &[0.; 4])?;
            assert!(!r.consider(&mut m)?.eligible);
            let mut v = ep.map(Some);
            v[1] = None;
            rows.push(restore(&m, &v)?);
        }
        assert_eq!(rows[0], rows[1]);
        Ok(())
    }
}
