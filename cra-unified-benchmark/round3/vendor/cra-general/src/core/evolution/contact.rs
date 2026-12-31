//! A contact can transmit different evidence for the same source and
//! destination. Only completed, competing predictions change its statistics.
//! Only a bounded history of hidden activities and signed contrasts is retained.
use super::{
    ReadMode,
    recall::{Estimate, Recall},
};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Synapse {
    pub observations: u64,
    pub agreement: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    context: Option<Box<Moments>>,
    #[serde(default, skip_serializing_if = "Recall::empty")]
    pub recall: Recall,
}

#[derive(Clone, Copy)]
pub(super) struct Reaction<'a> {
    pub state: &'a [f64],
    pub forecast: Estimate,
}

pub(super) struct Budget {
    pub moments: usize,
    pub episodes: usize,
}

// Centred online moments of [presence, previous stream activity] and
// the signed difference in agreement with and without this contact.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Moments {
    count: u64,
    mean: Vec<f64>,
    scatter: f64,
    advantage: f64,
    cross: Vec<f64>,
}

fn features(state: Option<&[f64]>, width: usize) -> impl Iterator<Item = f64> {
    std::iter::once(f64::from(state.is_some()))
        .chain((0..width).map(move |i| state.map_or(0., |x| x[i])))
}

impl Synapse {
    pub fn samples(&self) -> u64 {
        self.context.as_ref().map_or(0, |m| m.count)
    }

    pub fn scalars(&self) -> usize {
        self.context.as_ref().map_or(0, |m| 2 * m.mean.len() + 2)
    }

    pub fn valid(&self, width: usize, clock: u64) -> bool {
        self.observations <= clock
            && self.recall.valid(width, clock, self.samples())
            && (0.0..=self.observations as f64).contains(&self.agreement)
            && self.context.as_ref().is_none_or(|m| {
                (1..=self.observations).contains(&m.count)
                    && m.mean.len() == width + 1
                    && m.cross.len() == m.mean.len()
                    && (0.0..=1.).contains(&m.mean[0])
                    // Both inputs to the convex mixture are tanh outputs.
                    && m.mean.iter().all(|x| x.abs() <= 1. + 1e-10)
                    && m.cross.iter().all(|x| x.abs() <= 5. * m.count as f64)
                    && (0.0..=5. * m.count as f64 * (width+1) as f64).contains(&m.scatter)
                    && m.advantage.abs() <= 1.
            })
    }

    pub fn contrast(
        &mut self,
        width: usize,
        reaction: Option<Reaction<'_>>,
        advantage: f64,
        at: u64,
        budget: &mut Budget,
    ) -> Result<()> {
        if self.context.is_none() {
            let size = 2 * (width + 1) + 2;
            if size > budget.moments {
                return Ok(());
            }
            budget.moments -= size;
            self.context = Some(Box::new(Moments {
                count: 0,
                mean: vec![0.; width + 1],
                scatter: 0.,
                advantage: 0.,
                cross: vec![0.; width + 1],
            }));
        }
        if let Some(r) = reaction {
            self.recall
                .record(at, r.state, r.forecast, advantage, &mut budget.episodes);
        }
        let state = reaction.map(|r| r.state);
        let m = self.context.as_mut().unwrap();
        m.count += 1;
        let n = m.count as f64;
        m.advantage += (advantage - m.advantage) / n;
        for ((mu, cross), x) in m
            .mean
            .iter_mut()
            .zip(&mut m.cross)
            .zip(features(state, width))
        {
            let dx = x - *mu;
            *mu += dx / n;
            m.scatter += dx * (x - *mu);
            *cross += dx * (advantage - m.advantage);
        }
        if !self.valid(width, at) {
            return Err(Error::NonFinite("contact activity".into()));
        }
        Ok(())
    }

    // This estimate must be frozen at the time of the action, even when
    // the real observation will arrive after other receipts.
    pub fn reaction<'a>(&self, state: &'a [f64]) -> Reaction<'a> {
        let linear = self.moments(ReadMode::Full, Some(state)) - 1.;
        Reaction {
            state,
            forecast: self.recall.estimate(state, linear),
        }
    }

    pub fn gain(&self, mode: ReadMode, state: Option<&[f64]>) -> f64 {
        let linear = self.moments(mode, state);
        let Some(h) = state else {
            return linear;
        };
        if matches!(
            mode,
            ReadMode::NoRecall
                | ReadMode::PresenceOnly
                | ReadMode::ValueOnly
                | ReadMode::NeutralLinks
                | ReadMode::NoContext
        ) || self.recall.empty()
        {
            return linear;
        }
        if mode != ReadMode::UncheckedRecall && !self.recall.supports(h) {
            return linear;
        }
        let evidence = self.recall.estimate(h, linear - 1.);
        if evidence.local == 0.
            || (mode != ReadMode::UncheckedRecall && !self.recall.corroborated(evidence))
        {
            return linear;
        }
        let n = self.samples() as f64;
        1. + n / (n + 2.) * evidence.local
    }

    fn moments(&self, mode: ReadMode, state: Option<&[f64]>) -> f64 {
        if mode == ReadMode::NeutralLinks {
            return 1.;
        }
        let prior = 2. * (1. + self.agreement) / (2. + self.observations as f64);
        let Some(m) = &self.context else { return prior };
        if matches!(mode, ReadMode::NoContext | ReadMode::ValueOnly) || m.scatter <= f64::EPSILON {
            return prior;
        }
        // One scalar normalization across the whole activity, never an
        // inverse covariance. Constant channels cannot drive competition.
        let dims = if mode == ReadMode::PresenceOnly {
            1
        } else {
            m.mean.len()
        };
        let response = features(state, m.mean.len() - 1)
            .zip(&m.mean)
            .zip(&m.cross)
            .take(dims)
            .map(|((x, mu), c)| (x - mu) * c)
            .sum::<f64>()
            / m.scatter;
        let n = m.count as f64;
        (prior + n / (n + 2.) * response.clamp(-1., 1.)).clamp(f64::EPSILON, 2.)
    }
}
