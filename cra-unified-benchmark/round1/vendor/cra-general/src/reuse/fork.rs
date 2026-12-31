//! Controlled direct effect with intervening updates held fixed.
use super::*;

fn add(m: &mut GeneralCraLm, name: &str, row: &[f64], scale: f64) {
    for (x, d) in m
        .weights_mut()
        .tensor_mut(name)
        .unwrap()
        .data_mut()
        .iter_mut()
        .zip(row)
    {
        *x += scale * d;
    }
}

impl Reuse {
    // The null arm removes only the past action gradient, never its meta-update.
    // In the binary +/-1 world, r*(P_new(taken)-P_null(taken)) is the
    // change in probability of success, even if the actual action failed.
    pub(super) fn effects(
        &self,
        m: &GeneralCraLm,
        batch: &EventBatch,
        p: &Eligibility,
        actions: &[u32],
        rewards: &[f64],
    ) -> Result<Vec<f64>> {
        if p.fork_rate != Some(self.rate) || rewards.iter().any(|r| r.abs() != 1.) {
            return Err(Error::Value(
                "fork requires matched rate and binary feedback".into(),
            ));
        }
        let mut base = m.clone();
        if let Some((k, row)) = p.direction.iter().nth(p.chosen.unwrap()) {
            add(&mut base, k, row, self.rate);
        }
        let [a, b] = self.actions.map(|x| x as usize);
        let predict = |model: &GeneralCraLm| -> Result<Vec<f64>> {
            let f = model.forward_events(batch, ReadMode::Full, WorkingMode::Adaptive)?;
            Ok(f.logits()
                .data()
                .chunks_exact(model.config().vocab_size)
                .map(|l| sigmoid(l[a] - l[b]))
                .collect())
        };
        let null = predict(&base)?;
        let mut effects = Vec::new();
        for (k, row) in &p.direction {
            let mut alt = base.clone();
            add(&mut alt, k, row, -self.rate);
            let q = predict(&alt)?;
            let diff = (0..actions.len())
                .map(|i| {
                    let sign = if actions[i] == self.actions[0] {
                        1.
                    } else {
                        -1.
                    };
                    sign * rewards[i] * (q[i] - null[i])
                })
                .sum::<f64>()
                / actions.len() as f64;
            effects.push(diff);
        }
        Ok(effects)
    }
}

impl Reuse {
    /// A later activity with arbitrary action space. Sample exactly once from
    /// the live policy. Replay only that action's probability on shadow copies.
    /// For binary success, E[hit * (q(a)-null(a))/live(a)] = V(q)-V(null).
    pub fn revisit(
        &self,
        m: &mut GeneralCraLm,
        p: &Eligibility,
        draws: &[f64],
        predict: impl Fn(&GeneralCraLm) -> Result<Vec<f64>>,
        feedback: impl FnOnce(&[usize]) -> Vec<bool>,
    ) -> Result<(Vec<f64>, usize)> {
        let n = m.config().vocab_size;
        if !matches!(self.allocation, Allocation::Fork { .. })
            || p.fork_rate != Some(self.rate)
            || draws.is_empty()
            || draws.iter().any(|x| !(0.0..1.).contains(x))
            || !self.meta_rate.is_finite()
            || self.meta_rate < 0.
            || p.direction.len() != m.weights().iter().count()
            || m.config().max_tokens < 4
            || m.weights()
                .iter()
                .any(|(k, v)| p.direction.get(k).map(Vec::len) != Some(v.numel()))
        {
            return Err(Error::Value("invalid revisit".into()));
        }
        let distribution = |model: &GeneralCraLm| -> Result<Vec<f64>> {
            let mut logits = predict(model)?;
            if logits.len() != draws.len() * n || logits.iter().any(|x| !x.is_finite()) {
                return Err(Error::Value("bad revisit logits".into()));
            }
            for row in logits.chunks_exact_mut(n) {
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                for x in row.iter_mut() {
                    *x = (*x - max).exp()
                }
                let sum = row.iter().sum::<f64>();
                for x in row {
                    *x /= sum
                }
            }
            Ok(logits)
        };
        let live = distribution(m)?;
        let taken = live
            .chunks_exact(n)
            .zip(draws)
            .map(|(row, &u)| {
                let mut rem = u;
                row.iter()
                    .position(|x| {
                        rem -= x;
                        rem < 0.
                    })
                    .unwrap_or_else(|| row.iter().rposition(|x| *x > 0.).unwrap())
            })
            .collect::<Vec<_>>();
        let hits = feedback(&taken);
        if hits.len() != draws.len() {
            return Err(Error::Shape("revisit feedback".into()));
        }
        let mut base = m.clone();
        if let Some((k, row)) = p.direction.iter().nth(p.chosen.unwrap()) {
            add(&mut base, k, row, self.rate);
        }
        let null = distribution(&base)?;
        let mut effects = Vec::new();
        for (k, row) in &p.direction {
            let mut alt = base.clone();
            add(&mut alt, k, row, -self.rate);
            let q = distribution(&alt)?;
            let diff = taken
                .iter()
                .enumerate()
                .filter(|(i, _)| hits[*i])
                .map(|(i, a)| {
                    let idx = i * n + a;
                    (q[idx] - null[idx]) / live[idx]
                })
                .sum::<f64>()
                / draws.len() as f64;
            effects.push(diff);
        }
        let offset = (m.config().max_tokens - 4) * m.config().width;
        let mut weights = m.weights().tensor(SHARED).unwrap().data()[offset..].to_vec();
        for (j, c) in self.fork_credit(p, &effects).iter().enumerate() {
            for (i, x) in p.features.iter().enumerate() {
                weights[j * FEATURES + i] += self.meta_rate * c * x;
            }
        }
        if weights.iter().any(|x| !x.is_finite()) {
            return Err(Error::Value("invalid revisit change".into()));
        }
        m.weights_mut().tensor_mut(SHARED).unwrap().data_mut()[offset..].copy_from_slice(&weights);
        Ok((effects, hits.iter().filter(|x| **x).count()))
    }

    pub(super) fn fork_credit(&self, p: &Eligibility, effects: &[f64]) -> Vec<f64> {
        let probs = p.choice.as_ref().unwrap();
        let expected = dot(probs, effects);
        let sign = if matches!(self.allocation, Allocation::Fork { reverse: true, .. }) {
            -1.
        } else {
            1.
        };
        probs
            .iter()
            .enumerate()
            .map(|(j, v)| {
                sign / self.rate * v * (effects.get(j).copied().unwrap_or_default() - expected)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::TokenBatch;

    fn setup(draw: f64) -> Result<(GeneralCraLm, EventBatch, Reuse)> {
        let model = GeneralCraLm::fresh(30, 32, 8, 43)?;
        let batch = EventBatch {
            events: TokenBatch::from_i64(vec![3, 1], vec![1, 2, 3], None)?,
            steps: vec![vec![0], vec![1], vec![2]],
        };
        let opt = Reuse {
            actions: [6, 7],
            allocation: Allocation::Fork {
                draw,
                reverse: false,
            },
            rate: 0.001,
            meta_rate: 0.01,
        };
        Ok((model, batch, opt))
    }

    #[test]
    fn reconstructed_branch_matches_actual_and_null_has_no_write() -> Result<()> {
        for draw in [0., 0.28, 0.66, 0.999999] {
            let (mut m, b, opt) = setup(draw)?;
            let prob = |x: &GeneralCraLm| -> Result<f64> {
                let f = x.forward_events(&b, ReadMode::Full, WorkingMode::Adaptive)?;
                let l = f.logits().data();
                Ok(sigmoid(l[6] - l[7]))
            };
            let before = prob(&m)?;
            let a = opt.step(&mut m, &b, &[0.], None, |_| vec![1.])?;
            let actual = prob(&m)? - before;
            let plus = opt.effects(&m, &b, &a.ticket, &[6], &[1.])?;
            let fail = opt.effects(&m, &b, &a.ticket, &[7], &[-1.])?;
            assert_eq!(plus, fail);
            assert!((plus.get(a.selected.unwrap()).copied().unwrap_or(0.) - actual).abs() < 1e-12);
            if draw > 0.99 {
                assert_eq!(actual, 0.);
            }
            let c = opt.fork_credit(&a.ticket, &plus);
            assert!(c.iter().sum::<f64>().abs() < 1e-10);
        }
        Ok(())
    }

    #[test]
    fn one_real_feedback_and_no_learning_from_identical_predictions() -> Result<()> {
        let (mut m, b, opt) = setup(0.4)?;
        let a = opt.step(&mut m, &b, &[0.], None, |_| vec![1.])?;
        let before = m.clone();
        let mut calls = 0;
        let (effects, hits) = opt.revisit(
            &mut m,
            &a.ticket,
            &[0.1],
            |_| Ok(vec![0.; 30]),
            |_| {
                calls += 1;
                vec![true]
            },
        )?;
        assert_eq!((calls, hits), (1, 1));
        assert_eq!(effects, vec![0.; 13]);
        assert!(
            opt.revisit(&mut m, &a.ticket, &[0.], |_| Ok(vec![0.; 29]), |_| panic!())
                .is_err()
        );
        for (k, v) in before.weights().iter() {
            assert_eq!(v.data(), m.weights().tensor(k).unwrap().data());
        }
        Ok(())
    }

    #[test]
    fn opposing_consequences_change_future_choices_in_opposite_directions() -> Result<()> {
        let (mut m, b, opt) = setup(0.2)?;
        let p = opt.step(&mut m, &b, &[0.], None, |_| vec![1.])?;
        let mut alt = m.clone();
        let r = Reuse {
            allocation: Allocation::Fork {
                draw: 0.2,
                reverse: true,
            },
            ..opt
        };
        let a = opt.step(&mut m, &b, &[0.], Some(&p.ticket), |_| vec![1.])?;
        let c = r.step(&mut alt, &b, &[0.], Some(&p.ticket), |_| vec![1.])?;
        assert_eq!(a.gain, c.gain);
        let u = opt.step(&mut m, &b, &[0.], None, |_| vec![1.])?;
        let v = opt.step(&mut alt, &b, &[0.], None, |_| vec![1.])?;
        assert!(dot(&u.gain, &a.alignment) > dot(&v.gain, &a.alignment));
        Ok(())
    }
}
