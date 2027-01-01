//! First-order online hypergradients for the event policy. Eligibility is
//! transient optimizer state. The controller reuses existing model weights.
mod fork;
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm,
        working::{EventBatch, WorkingMode},
    },
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Allocation {
    /// Re-evaluate each proposed block against a null write on later events.
    Fork {
        draw: f64,
        reverse: bool,
    },
    /// Score the sampled previous write using the next actual reward.
    Outcome {
        draw: f64,
    },
    Uniform,
    StateOnly,
    Delayed,
    /// Sample one parameter block or a null action from the same readout.
    Select {
        draw: f64,
        learn: bool,
    },
}

pub struct Eligibility {
    fork_rate: Option<f64>,
    direction: BTreeMap<String, Vec<f64>>,
    features: Vec<f64>,
    slope: Vec<f64>,
    choice: Option<Vec<f64>>,
    chosen: Option<usize>,
}
pub struct Update {
    pub actions: Vec<u32>,
    pub selected: Option<usize>,
    pub gain: Vec<f64>,
    pub alignment: Vec<f64>,
    pub norm: f64,
    pub ticket: Eligibility,
}
pub struct Reuse {
    pub actions: [u32; 2],
    pub allocation: Allocation,
    pub rate: f64,
    pub meta_rate: f64,
}
const SHARED: &str = "position_embedding.weight";
const FEATURES: usize = 9;
fn norm(g: &BTreeMap<String, Vec<f64>>) -> f64 {
    g.values().flatten().map(|x| x * x).sum::<f64>().sqrt()
}
fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Reuse {
    /// The caller supplies a previous ticket when a new consequence arrives.
    /// No device identifier, old reward, correct answer or task type enters
    /// the controller. Derivatives through past gradients/features are stopped.
    pub fn step(
        &self,
        m: &mut GeneralCraLm,
        batch: &EventBatch,
        draws: &[f64],
        previous: Option<&Eligibility>,
        feedback: impl FnOnce(&[u32]) -> Vec<f64>,
    ) -> Result<Update> {
        let fork_rate = matches!(self.allocation, Allocation::Fork { .. }).then_some(self.rate);
        let n = m.config().vocab_size;
        let w = m.config().width;
        let groups = m.weights().iter().count();
        let [a, b] = self.actions.map(|x| x as usize);
        let count = draws.len();
        let select = if let Allocation::Select { draw, .. }
        | Allocation::Fork { draw, .. }
        | Allocation::Outcome { draw } = self.allocation
        {
            let learn = !matches!(self.allocation, Allocation::Select { learn: false, .. });
            if !(0.0..1.).contains(&draw) {
                return Err(Error::Value("invalid write draw".into()));
            }
            Some((draw, learn))
        } else {
            None
        };
        if fork_rate == Some(0.)
            || m.evolution().active()
            || m.config().max_tokens < 4
            || 4 * w < FEATURES * (groups + usize::from(select.is_some()))
            || a == b
            || a >= n
            || b >= n
            || draws.is_empty()
            || batch.steps.first().map(Vec::len) != Some(count)
            || draws.iter().any(|u| !(0.0..1.).contains(u))
            || [self.rate, self.meta_rate]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(Error::Value("invalid reuse configuration or input".into()));
        }
        if let Some(p) = previous {
            if p.fork_rate != fork_rate
                || p.choice.is_some() != select.is_some()
                || p.slope.len() != groups
                || m.weights()
                    .iter()
                    .any(|(k, v)| p.direction.get(k).map(Vec::len) != Some(v.numel()))
            {
                return Err(Error::Shape("incompatible eligibility".into()));
            }
        }
        let f = m.forward_events(batch, ReadMode::Full, WorkingMode::Adaptive)?;
        let t = batch.steps.len() - 1;
        let mut features = vec![0.; FEATURES];
        features[0] = 1.;
        // Pool hidden activity and association coordinates by channel.
        for (j, v) in [f.state(t).unwrap(), f.trace(t).unwrap()]
            .iter()
            .enumerate()
        {
            for (i, x) in v.data().iter().enumerate() {
                features[1 + 4 * j + (i % w) % 4] += x * 4. / (count * w) as f64;
            }
        }
        let ps = f
            .logits()
            .data()
            .chunks_exact(n)
            .map(|r| sigmoid(r[a] - r[b]))
            .collect::<Vec<_>>();
        let actions = ps
            .iter()
            .zip(draws)
            .map(|(p, u)| self.actions[usize::from(u >= p)])
            .collect::<Vec<_>>();
        let rewards = feedback(&actions);
        if (fork_rate.is_some() && rewards.iter().any(|x| x.abs() != 1.))
            || rewards.len() != count
            || rewards.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Value("invalid action feedback".into()));
        }
        let mut cot = vec![0.; count * n];
        for i in 0..count {
            let d = (ps[i] - f64::from(actions[i] == self.actions[0])) * rewards[i] / count as f64;
            cot[n * i + a] = d;
            cot[n * i + b] = -d;
        }
        let mut direction = f.action_gradient(cot)?;
        let length = norm(&direction);
        if !length.is_finite() {
            return Err(Error::Value("nonfinite update".into()));
        }
        for g in direction.values_mut().flatten() {
            *g /= length.max(1e-12);
        }
        let offset = (m.config().max_tokens - 4) * w;
        let coefficients = &m.weights().tensor(SHARED).unwrap().data()[offset..];
        let score = |j: usize| dot(&coefficients[j * FEATURES..], &features);
        let mut selected = None;
        let mut choice = None;
        let gain = if let Some((draw, learn)) = select {
            let logits = (0..=groups)
                .map(|j| if learn { score(j) } else { 0. })
                .collect::<Vec<_>>();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut probs = logits.iter().map(|x| (x - max).exp()).collect::<Vec<_>>();
            let total = probs.iter().sum::<f64>();
            for x in &mut probs {
                *x /= total;
            }
            let mut u = draw;
            selected = Some(
                probs
                    .iter()
                    .position(|p| {
                        u -= p;
                        u < 0.
                    })
                    .unwrap_or(groups),
            );
            choice = Some(probs.clone());
            // Every nonzero proposal has the same norm. A null write is
            // represented by a zero direction, never an answer label.
            for row in direction.values_mut() {
                let scale = dot(row, row).sqrt().max(1e-12);
                for x in row {
                    *x /= scale;
                }
            }
            probs
        } else {
            (0..groups)
                .map(|j| {
                    if self.allocation == Allocation::Uniform {
                        0.5
                    } else {
                        sigmoid(score(j))
                    }
                })
                .collect()
        };
        let slope = gain.iter().take(groups).map(|p| p * (1. - p)).collect();
        let mut delta = direction.clone();
        let mut alignment = vec![0.; groups];
        for (j, (name, row)) in delta.iter_mut().enumerate() {
            if let Some(p) = previous {
                alignment[j] = dot(&p.direction[name], row);
            }
            let scale = selected.map_or(gain[j], |s| f64::from(j == s));
            for x in row {
                *x *= -self.rate * scale;
            }
        }
        if let Some(p) = previous.filter(|_| {
            self.allocation == Allocation::Delayed || select.is_some_and(|(_, learn)| learn)
        }) {
            // First-order derivative of expected change. No extra actions
            // or counterfactual rewards are drawn for alternative writes.
            let d = delta.get_mut(SHARED).unwrap();
            let credit = if let Allocation::Fork { .. } = self.allocation {
                alignment = self.effects(m, batch, p, &actions, &rewards)?;
                self.fork_credit(p, &alignment)
            } else if matches!(self.allocation, Allocation::Outcome { .. }) {
                let r = rewards.iter().sum::<f64>() / count as f64;
                p.choice
                    .as_ref()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(j, v)| r * (f64::from(p.chosen == Some(j)) - v))
                    .collect::<Vec<_>>()
            } else if let Some(probs) = &p.choice {
                let expected = dot(probs, &alignment);
                probs
                    .iter()
                    .enumerate()
                    .map(|(j, v)| v * (alignment.get(j).copied().unwrap_or(0.) - expected))
                    .collect::<Vec<_>>()
            } else {
                alignment.iter().zip(&p.slope).map(|(a, b)| a * b).collect()
            };
            for (j, c) in credit.into_iter().enumerate() {
                for (i, x) in p.features.iter().enumerate() {
                    d[offset + j * FEATURES + i] += self.meta_rate * c * x;
                }
            }
        }
        let size = norm(&delta);
        if !size.is_finite()
            || m.weights().iter().any(|(k, v)| {
                v.data()
                    .iter()
                    .zip(&delta[k])
                    .any(|(x, y)| !(x + y).is_finite())
            })
        {
            return Err(Error::Value("invalid parameter change".into()));
        }
        for (key, row) in delta {
            for (x, y) in m
                .weights_mut()
                .tensor_mut(&key)
                .unwrap()
                .data_mut()
                .iter_mut()
                .zip(row)
            {
                *x += y;
            }
        }
        Ok(Update {
            actions,
            gain,
            selected,
            alignment,
            norm: size,
            ticket: Eligibility {
                fork_rate,
                features,
                direction,
                slope,
                choice,
                chosen: selected,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::TokenBatch;
    fn events() -> Result<EventBatch> {
        Ok(EventBatch {
            events: TokenBatch::from_i64(vec![3, 1], vec![1, 2, 3], None)?,
            steps: vec![vec![0], vec![1], vec![2]],
        })
    }
    #[test]
    fn delay_changes_future_allocation_and_bad_feedback_is_atomic() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 9)?;
        let opt = Reuse {
            actions: [6, 7],
            rate: 0.,
            meta_rate: 0.1,
            allocation: Allocation::Delayed,
        };
        let batch = events()?;
        let initial = m.clone();
        assert!(
            opt.step(&mut m, &batch, &[0.], None, |_| vec![f64::NAN])
                .is_err()
        );
        let first = opt.step(&mut m, &batch, &[0.], None, |_| vec![1.])?;
        for (k, v) in initial.weights().iter() {
            assert_eq!(v.data(), m.weights().tensor(k).unwrap().data());
        }
        let mut inverse = m.clone();
        for (model, reward) in [(&mut m, 1.), (&mut inverse, -1.)] {
            let second = opt.step(model, &batch, &[0.], Some(&first.ticket), |_| vec![reward])?;
            assert_eq!(first.gain, second.gain);
            assert!((second.alignment.iter().sum::<f64>() - reward).abs() < 1e-9);
            let third = opt.step(model, &batch, &[0.], None, |_| vec![reward])?;
            assert!(
                first
                    .gain
                    .iter()
                    .zip(third.gain)
                    .any(|(x, y)| (y - x) * reward > 1e-5)
            );
        }
        Ok(())
    }
    #[test]
    fn null_write_and_single_block_are_executable() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 11)?;
        let before = m.clone();
        let batch = events()?;
        for (draw, expected) in [(0.999999, 0), (0., 1)] {
            let opt = Reuse {
                actions: [6, 7],
                rate: 0.001,
                meta_rate: 0.,
                allocation: Allocation::Select { draw, learn: false },
            };
            let x = opt.step(&mut m, &batch, &[0.], None, |_| vec![1.])?;
            assert!((x.gain.iter().sum::<f64>() - 1.).abs() < 1e-12);
            assert_eq!(
                m.weights()
                    .iter()
                    .filter(|(k, v)| v.data() != before.weights().tensor(k).unwrap().data())
                    .count(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn later_reward_changes_the_probability_of_the_actual_earlier_choice() -> Result<()> {
        let m = GeneralCraLm::fresh(30, 32, 8, 18)?;
        let batch = events()?;
        let opt = Reuse {
            actions: [6, 7],
            rate: 0.,
            meta_rate: 0.02,
            allocation: Allocation::Outcome { draw: 0.999999 },
        };
        for reward in [-1., 1.] {
            let mut model = m.clone();
            let a = opt.step(&mut model, &batch, &[0.], None, |_| vec![1.])?;
            let selected = a.selected.unwrap();
            assert_eq!(selected, 13);
            let b = opt.step(&mut model, &batch, &[0.], Some(&a.ticket), |_| vec![reward])?;
            assert_eq!(a.gain, b.gain);
            let c = opt.step(&mut model, &batch, &[0.], None, |_| vec![reward])?;
            assert!((c.gain[selected] - b.gain[selected]) * reward > 0.);
        }
        Ok(())
    }
}
