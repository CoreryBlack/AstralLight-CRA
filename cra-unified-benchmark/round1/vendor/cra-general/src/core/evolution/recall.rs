//! A local question is whether a past state predicts the sign of an edge's
//! contribution on a different occasion better than its running moments.
//! Forecasts precede feedback. Only real receipts add evidence.
use super::{
    geometry::{Span, distance},
    memory::{WINDOW, affinity},
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct RecallStats {
    pub retained: usize,
    pub revisited: usize,
    pub helped: usize,
    pub hurt: usize,
    pub unresolved: usize,
    pub enabled: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Estimate {
    pub linear: f64,
    pub neighbour: Option<u64>,
    pub local: f64,
    pub novel: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Episode {
    at: u64,
    state: Vec<f64>,
    forecast: Estimate,
    advantage: f64,
}

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Recall(Vec<Episode>, #[serde(skip)] Option<Arc<Span>>);

impl Recall {
    // A neighbour exists even in an entirely new direction. Require the
    // same support geometry that a sensory port requires. Never deserialize
    // a derived span or build one before validating the episode shapes.
    pub fn rebuild(&mut self) {
        self.1 = self.stats().enabled.then(|| {
            let rows = self
                .0
                .iter()
                .map(|e| e.state.as_slice())
                .collect::<Vec<_>>();
            Arc::new(Span::from_rows(&rows).0)
        });
    }

    pub fn supports(&self, state: &[f64]) -> bool {
        self.1
            .as_ref()
            .is_some_and(|span| affinity(span.variation_mismatch(state)) > 0.)
    }

    pub fn empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn scalars(&self) -> usize {
        self.0.iter().map(|e| e.state.len() + 3).sum()
    }

    pub fn valid(&self, width: usize, clock: u64, samples: u64) -> bool {
        self.0.len() <= WINDOW
            && self.0.len() as u64 <= samples
            && self.0.windows(2).all(|p| p[0].at < p[1].at)
            && self.0.iter().all(|e| {
                let f = e.forecast;
                e.at > 0
                    && e.at <= clock
                    && e.state.len() == width
                    && e.state.iter().all(|v| v.abs() <= 1. + 1e-10)
                    && e.advantage != 0.
                    && e.advantage.abs() <= 1.
                    && f.linear.abs() <= 1.
                    && f.local.abs() <= 1.
                    && match f.neighbour {
                        Some(t) => t > 0 && t < e.at,
                        None => f.local == 0. && !f.novel,
                    }
            })
    }

    pub fn estimate(&self, state: &[f64], linear: f64) -> Estimate {
        let mut best = f64::INFINITY;
        let mut nearest = None;
        let mut support = 0.;
        let mut n = 0;
        for e in &self.0 {
            let d = distance(state, &e.state);
            if d < best {
                best = d;
                nearest = Some(e.at);
                support = 0.;
                n = 0;
            }
            // Identical activity can have conflicting consequences. Include
            // all ties instead of using insertion order as evidence.
            if d == best {
                support += e.advantage;
                n += 1;
            }
        }
        Estimate {
            linear,
            neighbour: nearest,
            local: support / n.max(1) as f64,
            novel: nearest.is_some() && best > 0.,
        }
    }

    // Only a different cue can independently test an old counterexample.
    fn open(&self, index: usize) -> bool {
        let e = &self.0[index];
        e.forecast.linear * e.advantage < 0.
            && !self.0[index + 1..]
                .iter()
                .any(|later| later.forecast.novel && later.forecast.neighbour == Some(e.at))
    }

    pub fn question(&self, f: Estimate) -> Option<u64> {
        let at = f.neighbour?;
        let index = self.0.iter().position(|e| e.at == at)?;
        (f.novel && f.linear * f.local < 0. && self.open(index)).then_some(at)
    }

    pub fn corroborated(&self, f: Estimate) -> bool {
        let Some(t) = f.neighbour else {
            return false;
        };
        self.0.iter().any(|e| {
            let p = e.forecast;
            p.novel
                && (e.at == t || p.neighbour == Some(t))
                && p.local * f.local > 0.
                && e.advantage * f.local > 0.
        })
    }

    pub fn stats(&self) -> RecallStats {
        let mut s = RecallStats {
            retained: self.0.len(),
            ..Default::default()
        };
        let mut positive = false;
        let mut negative = false;
        for (i, e) in self.0.iter().enumerate() {
            let f = e.forecast;
            s.unresolved += usize::from(self.open(i));
            if !f.novel || f.local == 0. {
                continue;
            }
            s.revisited += 1;
            let local = f.local * e.advantage > 0.;
            // A single dissenting observation can pose a question, but
            // cannot by itself establish a new basis for a decision.
            positive |= local && e.advantage > 0.;
            negative |= local && e.advantage < 0.;
            let linear = f.linear * e.advantage > 0.;
            s.helped += usize::from(local && !linear);
            s.hurt += usize::from(!local && linear);
        }
        s.enabled = positive && negative && s.helped > s.hurt;
        s
    }

    pub fn record(
        &mut self,
        at: u64,
        state: &[f64],
        forecast: Estimate,
        advantage: f64,
        available: &mut usize,
    ) {
        let size = state.len() + 3;
        if self.0.len() == WINDOW {
            self.0.remove(0);
        } else if size <= *available {
            *available -= size;
        } else {
            return;
        }
        self.0.push(Episode {
            at,
            state: state.to_vec(),
            forecast,
            advantage,
        });
        self.rebuild();
    }
}
