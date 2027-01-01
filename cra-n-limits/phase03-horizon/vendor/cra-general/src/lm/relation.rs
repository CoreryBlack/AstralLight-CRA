//! Continuous observations in the native pair and position weights.
//! No discrete codec, induced program, generated target or inference cache.
use super::GeneralCraLm;
use crate::{Error, Result};

fn invalid() -> Error {
    Error::Value("invalid continuous relation".into())
}

/// Training-only square-root information trace. No examples or targets survive.
/// One trace per independently updated output direction.
#[derive(serde::Serialize,serde::Deserialize)]
pub struct DeltaTrace {
    p: Vec<f64>,
    width: usize,
    channel: usize,
    transfer: bool,
    started: bool,
}
impl DeltaTrace {
    pub fn new(width: usize, channel: usize) -> Result<Self> {
        if width == 0 || width > 4096 {
            return Err(invalid());
        }
        let mut p = vec![0.; width * width];
        for i in 0..width {
            p[i * width + i] = 1e-7;
        }
        Ok(Self {
            p,
            width,
            channel,
            transfer: false,
            started: false,
        })
    }
    /// A new output direction can also recruit every earlier direction.
    /// Collapse the update back into one neural row, never store past answers.
    pub fn with_history(width: usize, channel: usize) -> Result<Self> {
        if width == 0 {
            return Err(invalid());
        }
        let mut s = Self::new(width.checked_add(channel).ok_or_else(invalid)?, channel)?;
        s.transfer = true;
        Ok(s)
    }
    pub(crate) fn history(&self) -> usize {
        if self.transfer { self.channel } else { 0 }
    }
    pub(crate) fn learn(
        &mut self,
        h: &[f64],
        rows: &[&[f64]],
        current: &[f64],
        error: f64,
    ) -> Result<Vec<f64>> {
        if rows.len() != self.history()
            || current.len() != h.len()
            || rows.iter().any(|r| r.len() != h.len())
        {
            return Err(invalid());
        }
        let mut features = h.to_vec();
        // Favor reuse when little independent evidence is available. New
        // directions remain available to resolve contradictory evidence.
        let gain = 1e5;
        features.extend(rows.iter().map(|r| gain * dot(r, h)));
        let innovation = if self.started {
            error
        } else {
            error + dot(current, h)
        };
        let previous = self.p.clone();
        let step = self.update(&features, innovation)?;
        let mut d = step[..h.len()].to_vec();
        for (coeff, r) in step[h.len()..].iter().zip(rows) {
            for (a, b) in d.iter_mut().zip(*r) {
                *a += gain * coeff * b;
            }
        }
        if !self.started {
            for (a, b) in d.iter_mut().zip(current) {
                *a -= b;
            }
        }
        if d.iter().zip(current).any(|(d, a)| !(d + a).is_finite()) {
            self.p = previous;
            return Err(invalid());
        }
        self.started = true;
        Ok(d)
    }
    // Precondition the output gradient with the recursive rank-one update.
    pub(crate) fn update(&mut self, h: &[f64], error: f64) -> Result<Vec<f64>> {
        let w = self.width;
        if h.len() != w || !error.is_finite() {
            return Err(invalid());
        }
        // Rotate the observation into the triangular factor. This avoids
        // subtracting nearly equal covariance matrices for redundant neurons.
        let mut next = self.p.clone();
        let mut h = h.to_vec();
        let mut step = vec![0.; w];
        let mut residual = error;
        for i in 0..w {
            let row = &mut next[i * w..(i + 1) * w];
            let norm = row[i].hypot(h[i]);
            let (c, s) = (row[i] / norm, h[i] / norm);
            for j in i..w {
                (row[j], h[j]) = (c * row[j] + s * h[j], c * h[j] - s * row[j]);
            }
            step[i] = s * residual;
            residual *= c;
        }
        for i in (0..w).rev() {
            let row = &next[i * w..(i + 1) * w];
            step[i] = (step[i] - dot(&row[i + 1..], &step[i + 1..])) / row[i];
        }
        if !next.iter().chain(&step).all(|a| a.is_finite()) {
            return Err(invalid());
        }
        self.p = next;
        Ok(step)
    }
    pub(crate) fn channel(&self) -> usize {
        self.channel
    }
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl GeneralCraLm {
    fn pair_response(&self, x: &[f64]) -> Result<Vec<f64>> {
        let w = self.config().width;
        if x.is_empty() || x.len() >= w || !x.iter().all(|a| a.is_finite()) {
            return Err(invalid());
        }
        let weights = self
            .weights()
            .tensor("core.pair_value.0.weight")
            .ok_or_else(invalid)?;
        // Two receptive fields over the same observation, including a bias port.
        let project = |r: &[f64]| dot(r, x) + r[x.len()];
        Ok(weights
            .data()
            .chunks_exact(2 * w)
            .map(|r| {
                let (l, r) = r.split_at(w);
                project(l) * project(r)
            })
            .collect())
    }
    /// Continuous channels share two role offsets,
    /// then position rows in reverse order. Later rows can affect token tasks.
    pub fn predict_relation(&self, channel: usize, x: &[f64]) -> Result<f64> {
        let h = self.pair_response(x)?;
        self.read_relation(channel, &h)
    }
    fn direction(&self, c: usize) -> Result<(&'static str, usize)> {
        Ok(match c {
            0 => ("core.pair_left_role", 0),
            1 => ("core.pair_right_role", 0),

            _ => (
                "position_embedding.weight",
                self.config()
                    .max_tokens
                    .checked_sub(c - 1)
                    .ok_or_else(invalid)?,
            ),
        })
    }
    fn relation_row(&self, channel: usize) -> Result<&[f64]> {
        let (name, i) = self.direction(channel)?;
        let row = self
            .weights()
            .tensor(name)
            .ok_or_else(invalid)?
            .data()
            .chunks_exact(self.config().width)
            .nth(i)
            .ok_or_else(invalid)?;
        Ok(row)
    }
    fn read_relation(&self, channel: usize, h: &[f64]) -> Result<f64> {
        let row = self.relation_row(channel)?;
        let y = dot(row, h) * self.config().width as f64;
        if !y.is_finite() {
            return Err(invalid());
        }
        Ok(y)
    }
    /// Return the prediction made before the real outcome became available.
    /// Start a new trace only for a new relation: the first update has
    /// a zero prior. Preserve the population but invalidate old receipts.
    pub fn observe_relation(
        &mut self,
        trace: &mut DeltaTrace,
        x: &[f64],
        outcome: f64,
    ) -> Result<f64> {
        let h = self.pair_response(x)?;
        let y = self.read_relation(trace.channel, &h)?;
        let w = self.config().width;
        let past = (0..trace.history())
            .map(|j| self.relation_row(j))
            .collect::<Result<Vec<_>>>()?;
        let delta = trace.learn(
            &h,
            &past,
            self.relation_row(trace.channel)?,
            (outcome - y) / w as f64,
        )?;
        // Compensate role translations at the affine preactivation.
        let (name, i) = self.direction(trace.channel)?;
        let bias = if trace.channel < 2 {
            let matrix = self
                .weights()
                .tensor("core.pair_value.0.weight")
                .ok_or_else(invalid)?;
            Some(
                matrix
                    .data()
                    .chunks_exact(2 * w)
                    .map(|r| dot(&r[trace.channel * w..], &delta))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        // This restricted update never changes the sensory or motor codes
        // of stored observations. Fork revision identities to reject stale
        // receipts, without clearing the accumulated population.
        self.evolution = self.evolution.clone();
        let weights = &mut self.weights;
        if let Some(b) = bias {
            for (a, d) in weights
                .tensor_mut("core.pair_value.0.bias")
                .ok_or_else(invalid)?
                .data_mut()
                .iter_mut()
                .zip(b)
            {
                *a -= d;
            }
        }
        let row = weights
            .tensor_mut(name)
            .ok_or_else(invalid)?
            .data_mut()
            .chunks_exact_mut(w)
            .nth(i)
            .ok_or_else(invalid)?;
        for (a, d) in row.iter_mut().zip(&delta) {
            *a += d;
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::TokenBatch;
    #[test]
    fn relation_preserves_observations_and_invalidates_old_receipts() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 101)?;
        let b = TokenBatch::from_i64(vec![1, 2], vec![1, 2], None)?;
        m.observe(m.forward(&b)?, 3)?;
        let count = m.evolution().observations();
        assert!(count > 0);
        let stale = m.forward(&b)?;
        let logits = stale.logits().data().to_vec();
        let x = [1., -2., 0.];
        for c in 0..4 {
            let before = m.predict_relation(c, &x)?;
            let mut tr = DeltaTrace::with_history(32, c)?;
            assert_eq!(before, m.observe_relation(&mut tr, &x, 11.)?);
            assert!((m.predict_relation(c, &x)? - 11.).abs() < 1e-6);
        }
        assert_eq!(m.evolution().observations(), count);
        assert!(m.observe(stale, 3).is_err());
        let after = m.forward(&b)?;
        assert!(
            after
                .logits()
                .data()
                .iter()
                .zip(logits)
                .all(|(x, y)| (x - y).abs() < 1e-9)
        );
        Ok(())
    }

    #[test]
    fn invalid_signal_is_atomic() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 101)?;
        let mut trace = DeltaTrace::new(32, 0)?;
        let before = m.snapshot()?;
        let p = trace.p.clone();
        assert!(m.observe_relation(&mut trace, &[0.], f64::NAN).is_err());
        assert!(
            m.observe_relation(&mut trace, &[f64::INFINITY], 0.)
                .is_err()
        );
        assert!(m.predict_relation(usize::MAX, &[1.]).is_err());
        assert_eq!(m.snapshot()?, before);
        assert!(!trace.started);
        assert_eq!(p, trace.p);
        Ok(())
    }

    #[test]
    fn exact_feedback_reaches_shared_role_without_training_trace_at_inference() -> Result<()> {
        let mut m = GeneralCraLm::fresh(30, 32, 8, 8)?;
        let mut tr = DeltaTrace::new(32, 0)?;
        for a in -2..=2 {
            for b in -2..=2 {
                m.observe_relation(&mut tr, &[a as f64, b as f64], (a * b - 2 * b + 3) as f64)?;
            }
        }
        drop(tr);
        let snap = m.snapshot()?;
        assert!((m.predict_relation(0, &[27., -11.])? + 272.).abs() < 1e-5);
        assert_eq!(m.snapshot()?, snap);
        Ok(())
    }
}
