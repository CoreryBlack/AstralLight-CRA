//! General event gradient interface. All gradients enter the original adaptive
//! scan, its pair cell and its LM parameters. No extra network or leaves.
use super::*;
use crate::lm::working::{EventBatch, WorkingMode};
impl Trainer {
    pub fn update_events_with<F: FnOnce(&[f64]) -> (f64, Vec<f64>)>(
        &mut self,
        batch: &EventBatch,
        mode: WorkingMode,
        lr: f64,
        objective: F,
    ) -> Result<f64> {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let f = self
            .model
            .forward_events(batch, crate::core::evolution::ReadMode::Full, mode)?;
        let (loss, grad) = objective(f.logits().data());
        if !loss.is_finite() {
            return Err(Error::Value("nonfinite event objective".into()));
        }
        let gradients = f.action_gradient(grad)?;
        self.optimizer
            .step_linked(lr, &gradients, self.model.weights_mut())?;
        Ok(loss)
    }
}
impl Trainer {
    /// Load the parameter-only checkpoint into fresh Adam moments.
    pub fn import_ports(
        &mut self,
        values: &std::collections::BTreeMap<String, Vec<f64>>,
    ) -> Result<()> {
        if self.step_count() != 0 || values.len() != self.model.weights().iter().count() {
            return Err(Error::Shape("invalid fresh import".into()));
        }
        for (name, v) in values {
            let to = self
                .model
                .weights_mut()
                .tensor_mut(name)
                .ok_or_else(|| Error::Shape(name.clone()))?
                .data_mut();
            if v.len() != to.len() || !v.iter().all(|f| f.is_finite()) {
                return Err(Error::Shape(name.clone()));
            }
            to.copy_from_slice(v);
        }
        Ok(())
    }
}

/// Combine two different observations of the *same* parameter point.
/// No optimizer, queue, or parameter is allocated per stream.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub enum PairRule {
    Mean,
    Balance,
    Project,
}
type Tangents = BTreeMap<String, Vec<f64>>;
fn merge(a: &mut Tangents, b: &Tangents, rule: PairRule) -> Result<[f64; 3]> {
    if a.len() != b.len() {
        return Err(Error::Shape("different gradient maps".into()));
    }
    let (mut xx, mut yy, mut xy) = (0., 0., 0.);
    for (name, v) in a.iter() {
        let w = b
            .get(name)
            .filter(|w| w.len() == v.len())
            .ok_or_else(|| Error::Shape(name.to_string()))?;
        for (&x, &y) in v.iter().zip(w) {
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
    }
    if ![xx, yy, xy].iter().all(|x| x.is_finite()) {
        return Err(Error::Value("nonfinite pair gradient".into()));
    }
    let (r, s) = (xx.sqrt(), yy.sqrt());
    let cos = if r * s > 0. {
        (xy / (r * s)).clamp(-1., 1.)
    } else {
        0.
    };
    let (u, v) = match rule {
        PairRule::Mean => (1., 1.),
        // Cap the strength of an observation rather than boosting a vanishing gradient.
        PairRule::Balance => (1. / r.max(0.01), 1. / s.max(0.01)),
        // Remove the part of each update opposed to the other, before Adam.
        PairRule::Project => (
            1. - xy.min(0.) / xx.max(1e-24),
            1. - xy.min(0.) / yy.max(1e-24),
        ),
    };
    for (key, v1) in a.iter_mut() {
        for (x, &y) in v1.iter_mut().zip(&b[key]) {
            *x = 0.5 * (u * *x + v * y);
        }
    }
    Ok([r, s, cos])
}
impl Trainer {
    pub(crate) fn paired_objective<F>(
        &mut self,
        observation: &EventBatch,
        outcome: (&EventBatch, &[i64]),
        mode: WorkingMode,
        lr: f64,
        rule: PairRule,
        objective: F,
    ) -> Result<[f64; 5]>
    where
        F: FnOnce(&[f64]) -> (f64, Vec<f64>),
    {
        self.reject_cpu_update_with_device_optimizer()?;
        validate_lr(lr)?;
        let f =
            self.model
                .forward_events(observation, crate::core::evolution::ReadMode::Full, mode)?;
        let (l, delta) = objective(f.logits().data());
        if !l.is_finite() {
            return Err(Error::Value("nonfinite objective".into()));
        }
        let mut a = f.action_gradient(delta)?;
        let g =
            self.model
                .forward_events(outcome.0, crate::core::evolution::ReadMode::Full, mode)?;
        let (t, b) = g.backward(outcome.1)?;
        let [r, s, c] = merge(&mut a, &b, rule)?;
        self.optimizer
            .step_linked(lr, &a, self.model.weights_mut())?;
        Ok([l, t, r, s, c])
    }
}
#[cfg(test)]
mod paired_tests {
    use super::*;
    fn m(x: &[f64]) -> Tangents {
        BTreeMap::from([("shared".to_string(), x.to_vec())])
    }
    #[test]
    fn literal_sum_and_conflict() {
        let b = m(&[-2., 2.]);
        let mut a = m(&[1., 0.]);
        let [x, y, c] = merge(&mut a, &b, PairRule::Mean).unwrap();
        assert_eq!(a, m(&[-0.5, 1.]));
        assert_eq!((x, y, c), (1., 8f64.sqrt(), -2. / 8f64.sqrt()));
        let mut a = m(&[1., 0.]);
        merge(&mut a, &b, PairRule::Project).unwrap();
        assert_eq!(a, m(&[0.25, 1.25]));
        assert!(merge(&mut a, &m(&[1.]), PairRule::Balance).is_err());
    }
    #[test]
    fn equal_and_opposite_have_no_joint_direction() {
        for r in [PairRule::Mean, PairRule::Balance, PairRule::Project] {
            let mut g = m(&[2., -1.]);
            merge(&mut g, &m(&[-2., 1.]), r).unwrap();
            assert_eq!(g, m(&[0., 0.]));
            merge(&mut g, &m(&[0., 0.]), r).unwrap();
            assert_eq!(g, m(&[0., 0.]));
        }
    }
}
