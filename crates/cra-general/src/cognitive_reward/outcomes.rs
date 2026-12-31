//! Model-based replay for a finite event history. An observation is an opaque
//! sequence of symbols. Neither source identity nor an experiment instruction
//! is required. Only consequences of executed actions are recorded.
use crate::{Error, Result, rng::SplitMix64};
use std::collections::BTreeMap;

#[derive(Default)]
struct Effect {
    count: usize,
    net: f64,
    successors: BTreeMap<usize, usize>,
}
#[derive(Default)]
struct State {
    input: Vec<u32>,
    effects: BTreeMap<u32, Effect>,
}

/// Training-only transition counts. A successor must extend its own history.
/// This keeps the experience graph acyclic even when physical states recur.
#[derive(Default)]
pub struct Experience {
    index: BTreeMap<Vec<u32>, usize>,
    states: Vec<State>,
}
impl Experience {
    fn intern(&mut self, key: &[u32]) -> usize {
        if let Some(i) = self.index.get(key) {
            return *i;
        }
        let i = self.states.len();
        self.index.insert(key.to_vec(), i);
        self.states.push(State {
            input: key.to_vec(),
            ..Default::default()
        });
        i
    }
    pub fn record(
        &mut self,
        history: &[u32],
        action: u32,
        reward: f64,
        next: Option<&[u32]>,
    ) -> Result<()> {
        if history.is_empty()
            || !reward.is_finite()
            || next.is_some_and(|x| x.len() <= history.len() || !x.starts_with(history))
        {
            return Err(Error::Value(
                "invalid transition or incomplete history".into(),
            ));
        }
        let i = self.intern(history);
        let child = next.map(|x| self.intern(x));
        let e = self.states[i].effects.entry(action).or_default();
        e.count += 1;
        e.net += reward;
        if let Some(j) = child {
            *e.successors.entry(j).or_default() += 1;
        }
        Ok(())
    }
    /// Empirical finite-horizon return. No prior for unseen actions. Back up
    /// over measured successor frequencies, not the best single outcome.
    pub fn replay(&self) -> Result<Vec<Choice>> {
        let mut order = (0..self.states.len()).collect::<Vec<_>>();
        order.sort_by_key(|&i| std::cmp::Reverse(self.states[i].input.len()));
        let mut values = vec![0.; order.len()];
        let mut targets = vec![];
        for i in order {
            let s = &self.states[i];
            if s.effects.is_empty() {
                return Err(Error::Value("unfinished experience".into()));
            }
            let mut options = vec![];
            let mut returns = vec![];
            let mut best = f64::NEG_INFINITY;
            for (&action, e) in &s.effects {
                let later = e
                    .successors
                    .iter()
                    .map(|(&j, &n)| values[j] * n as f64)
                    .sum::<f64>();
                let ret = (e.net + later) / e.count as f64;
                returns.push((action, ret));
                if ret > best {
                    best = ret;
                    options.clear();
                }
                if ret == best {
                    options.push(action);
                }
            }
            values[i] = best;
            targets.push(Choice {
                input: s.input.clone(),
                actions: options,
                value: best,
                returns,
            });
        }
        Ok(targets)
    }
}
pub struct Choice {
    pub input: Vec<u32>,
    pub actions: Vec<u32>,
    pub value: f64,
    returns: Vec<(u32, f64)>,
}
impl Choice {
    /// Never impute an error to an action with no recorded evidence.
    pub fn regret(&self, action: u32) -> Option<f64> {
        self.returns
            .iter()
            .find(|(a, _)| *a == action)
            .map(|(_, v)| self.value - v)
    }
}

use crate::{
    lm::GeneralCraLm,
    multimodal::observation::{Attempt, Recollection, sample},
    train::Trainer,
};
/// Restrict the inherited readout only to the physical alphabet. No access to
/// the replay store, costs, expected outcome, speaker IDs or feedback semantics.
impl GeneralCraLm {
    pub fn choose_events(
        &self,
        histories: &[Vec<u32>],
        cue: u32,
        actions: &[u32],
        mut random: Option<&mut SplitMix64>,
    ) -> Result<Vec<u32>> {
        let views = histories
            .iter()
            .map(|v| (v.as_slice(), cue))
            .collect::<Vec<_>>();
        self.motor_logits(&views, actions)?
            .iter()
            .map(|scores| {
                let j = match random.as_deref_mut() {
                    Some(r) => sample(scores, r)?,
                    None => (0..scores.len())
                        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                        .unwrap(),
                };
                Ok(actions[j])
            })
            .collect()
    }
}
impl Trainer {
    /// One batch of equal-length histories. Tied observed actions remain
    /// interchangeable. The query cue is constant for every row.
    pub fn learn_choices(
        &mut self,
        rows: &[&Choice],
        cue: u32,
        r: &mut SplitMix64,
        lr: f64,
    ) -> Result<f64> {
        let batch = rows
            .iter()
            .map(|c| {
                if c.actions.is_empty() {
                    return Err(Error::Value("no observed action".into()));
                }
                let k = r.next_u64() as usize % c.actions.len();
                Ok(Recollection {
                    attempt: Attempt {
                        view: c.input.clone(),
                        action: c.actions[k],
                    },
                    outcome: cue,
                    distance: 1,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.rehearse_attempts(&batch.iter().collect::<Vec<_>>(), lr)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delayed_consequence_can_reverse_preference() -> Result<()> {
        let mut e = Experience::default();
        let x = &[1];
        let y = &[1, 5];
        let z = &[1, 6];
        for gain in [0., 1.] {
            e.record(x, 4, gain, None)?;
        }
        e.record(x, 8, -0.2, Some(y))?;
        e.record(x, 8, -0.2, Some(z))?;
        assert!(e.replay().is_err());
        e.record(y, 1, 1., None)?;
        e.record(z, 1, 0., None)?;
        assert_eq!(e.replay()?.last().unwrap().actions, [4]);
        e.record(z, 2, 1., None)?;
        let a = e.replay()?;
        assert_eq!(a.last().unwrap().actions, [8]);
        assert_eq!(a.last().unwrap().regret(8), Some(0.));
        assert_eq!(a.last().unwrap().regret(7), None);
        assert!((a.last().unwrap().regret(4).unwrap() - 0.3).abs() < 1e-12);
        assert!((a.last().unwrap().value - 0.8).abs() < 1e-12);
        assert!(e.record(x, 2, 0., Some(x)).is_err());
        assert!(e.record(x, 2, 0., Some(&[3, 4])).is_err());
        assert!(e.record(x, 2, f64::NAN, None).is_err());
        Ok(())
    }
    #[test]
    fn no_oracle_for_unattempted_actions_or_lucky_results() -> Result<()> {
        let mut e = Experience::default();
        for (a, v) in [(3, 1.), (3, 0.), (3, 0.), (9, 0.4), (7, 0.4)] {
            e.record(&[2, 9], a, v, None)?;
        }
        assert_eq!(e.replay()?[0].actions, [7, 9]);
        Ok(())
    }
}
