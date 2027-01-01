//! Deferred feedback for competition among already computed paths.
//! Keep only forecasts, active contacts and the identities of their direct
//! witnesses. A pending decision is single-use and cannot authorize a new unit.
use super::{
    Edge, Evolution, History,
    contact::Reaction,
    memory::{Forecast, MAX_CONTACT_VALUES, MAX_EVENTS},
    recall::Estimate,
};
use crate::{Error, Result, tape::Tape};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Debug)]
struct Alternative {
    edges: BTreeSet<Edge>,
    activity: BTreeMap<Edge, (Vec<f64>, Estimate)>,
    predicted: Vec<f64>,
}

/// A detached, non-cloneable decision. Dropping it discards the speculation.
/// A model clone, restore or change of participating units invalidates it.
#[derive(Debug)]
#[must_use]
pub struct Pending {
    individual: Arc<()>,
    issued_after: u64,
    witnesses: BTreeMap<u64, Vec<u64>>,
    alternatives: Vec<Alternative>,
    question: Option<Question>,
    trial: Option<super::discovery::Trial>,
}

/// An earlier counterexample that this unobserved decision could retest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Question {
    pub edge: Edge,
    pub event: u64,
    pub linear: f64,
    pub local: f64,
}

impl Pending {
    pub(super) fn transfer_trial(&self) -> Option<&super::discovery::Trial> {
        self.trial.as_ref()
    }
    /// Difference of the two forecasts, sealed before any consequence.
    pub fn transfer_gap(&self) -> Option<f64> {
        self.trial.as_ref()?.analogy.as_ref().map(|a| a.gap)
    }
    pub fn question(&self) -> Option<Question> {
        self.question
    }

    /// Select among offered opportunities before any outcome is revealed.
    /// No eligible conflict means no request.
    pub fn select_review(offers: &[Self]) -> Option<usize> {
        let first = offers.first()?;
        if offers.iter().any(|p| {
            !Arc::ptr_eq(&first.individual, &p.individual) || first.issued_after != p.issued_after
        }) {
            return None;
        }
        offers
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.question.map(|q| (i, (q.local - q.linear).abs())))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }
}

#[derive(Debug, PartialEq)]
pub struct DelayedReport {
    pub issued_after: u64,
    pub event: u64,
    pub compared: usize,
    pub agreement: f64,
    pub finding: Option<super::Finding>,
    pub winning_edges: BTreeSet<Edge>,
}

impl Evolution {
    pub(crate) fn defer(&self, history: &History, tape: &Tape) -> Result<Pending> {
        self.check_revision(history)?;
        let invalid = || Error::Value("deferred feedback requires competing complete paths".into());
        let choices = history
            .pulses
            .as_ref()
            .ok_or_else(invalid)?
            .forecasts(tape, &self.population);
        let survey = history.pulses.as_ref().and_then(|p| p.trial.as_ref());
        if choices.len() < 2
            || choices.iter().enumerate().any(|(i, f)| {
                !f.complete
                    || f.activity.is_none()
                    || (f.edges.is_empty() && !(i == 0 && survey.is_some_and(|t| t.applied)))
            })
            || choices.iter().all(|f| f.edges == choices[0].edges)
        {
            return Err(invalid());
        }
        let mut available = MAX_CONTACT_VALUES;
        let mut alternatives = Vec::with_capacity(choices.len());
        let mut ids = BTreeSet::new();
        for f in choices {
            let active = f.activity.ok_or_else(invalid)?;
            let size =
                f.predicted.len() + active.values().map(|r| r.state.len() + 2).sum::<usize>();
            available = available
                .checked_sub(size)
                .ok_or_else(|| Error::Overflow("pending activity".into()))?;
            ids.extend(f.edges.iter().flat_map(|e| [e.from, e.to]));
            alternatives.push(Alternative {
                edges: f.edges.clone(),
                activity: active
                    .into_iter()
                    .map(|(e, r)| (e, (r.state.to_vec(), r.forecast)))
                    .collect(),
                predicted: f.predicted.to_vec(),
            });
        }
        let question = alternatives
            .iter()
            .flat_map(|a| {
                a.activity.iter().filter_map(|(&edge, (_, estimate))| {
                    if !alternatives
                        .iter()
                        .any(|b| !b.edges.contains(&edge) && a.predicted != b.predicted)
                    {
                        return None;
                    }
                    let event = self.population.links[&edge].recall.question(*estimate)?;
                    Some(Question {
                        edge,
                        event,
                        linear: estimate.linear,
                        local: estimate.local,
                    })
                })
            })
            .max_by(|a, b| {
                (a.local - a.linear)
                    .abs()
                    .total_cmp(&(b.local - b.linear).abs())
            });
        let trial = survey.cloned();
        if let Some(test) = &trial {
            available = available
                .checked_sub(test.stimulus.len())
                .ok_or_else(|| Error::Overflow("pending consensus".into()))?;
            for (route, y, _) in &test.proposals {
                available = available
                    .checked_sub(y.len())
                    .ok_or_else(|| Error::Overflow("pending survey".into()))?;
                ids.extend(route.iter().map(|s| s.unit));
            }
        }
        let witnesses = self
            .population
            .units
            .iter()
            .filter(|u| ids.contains(&u.id))
            .map(|u| (u.id, u.rows.iter().map(|t| t.when).collect()))
            .collect();
        Ok(Pending {
            individual: self.individual.clone(),
            issued_after: self.observations(),
            witnesses,
            trial,
            alternatives,
            question,
        })
    }

    pub(crate) fn settle(
        &mut self,
        pending: Pending,
        actual: &[f64],
        width: usize,
    ) -> Result<DelayedReport> {
        if !Arc::ptr_eq(&self.individual, &pending.individual)
            || pending
                .trial
                .as_ref()
                .is_some_and(|t| self.population.inquiry.ticket(&t.scope) != t.ticket)
            || pending.witnesses.iter().any(|(id, stamps)| {
                !self.population.units.iter().any(|u| {
                    u.id == *id && u.rows.iter().map(|t| t.when).eq(stamps.iter().copied())
                })
            })
            || pending
                .alternatives
                .iter()
                .flat_map(|a| &a.edges)
                .any(|e| !self.population.links.contains_key(e))
        {
            return Err(Error::Value(
                "foreign or superseded deferred decision".into(),
            ));
        }
        if actual.len() != pending.alternatives[0].predicted.len()
            || actual.iter().any(|x| !x.is_finite() || x.abs() > 1e60)
        {
            return Err(Error::Value("invalid deferred observation".into()));
        }
        if self.observations() >= MAX_EVENTS {
            return Err(Error::Overflow("native observation count".into()));
        }
        let forecasts = pending
            .alternatives
            .iter()
            .map(|a| Forecast {
                edges: &a.edges,
                complete: true,
                predicted: &a.predicted,
                activity: Some(
                    a.activity
                        .iter()
                        .map(|(&edge, (state, forecast))| {
                            (
                                edge,
                                Reaction {
                                    state,
                                    forecast: *forecast,
                                },
                            )
                        })
                        .collect(),
                ),
            })
            .collect::<Vec<_>>();
        let mut next = self.population.clone();
        let result = next.assess(&forecasts, actual, width, pending.trial.as_ref())?;
        self.population = next;
        self.revision = Arc::new(());
        Ok(DelayedReport {
            issued_after: pending.issued_after,
            event: self.observations(),
            compared: result.scores.len(),
            finding: result.finding,
            agreement: result.scores[0],
            winning_edges: forecasts[0].edges.clone(),
        })
    }
}
