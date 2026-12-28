//! Learn bounded symbolic priorities from completed inquiry traces.
//! No optimizer, gradient path, mutable neural weights or extra label access.
mod book;
mod experiment;
mod program;
mod tasks;
pub(crate) use tasks::Task;

pub use book::Book;
pub use experiment::{Environment, apply, cycle, fixture, revise, study_prior};
pub use program::{Evidence, Method, Proposal, Signal};

use super::{Choice, Library, Oracle, Policy, Problem, Report, Status, space::Front};
use crate::language::digits;
use anyhow::Result;
use program::{Pair, Signals};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{array, collections::BTreeMap};

fn digest<T: Serialize>(v: &T) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(v)?)))
}

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experience {
    pub method_sha256: String,
    pub transcript_sha256: String,
    pub overridden: usize,
    pub decisions: usize,
    pub censored: usize,
    // No task name, input coordinates, answers or operation IDs survive
    // in the preference data passed to the synthesizer.
    focus: Vec<Pair>,
    probe: Vec<Pair>,
}

impl Experience {
    pub fn comparisons(&self) -> [usize; 2] {
        [self.focus.len(), self.probe.len()]
    }
}

struct Offer {
    op: u8,
    x: u8,
    data: Signals,
    previous: [Option<u8>; 3],
}

struct Frame {
    options: Vec<Offer>,
    changed: bool,
}

pub(super) struct Observer<'a> {
    method: &'a Method,
    enabled: bool,
    current: Vec<Offer>,
    frames: Vec<Frame>,
}

impl Observer<'_> {
    pub(super) fn begin(&mut self, n: usize, budget: usize) {
        self.enabled = self.method.applies(n, budget);
    }
    pub(super) fn reset(&mut self) {
        self.current.clear()
    }
    pub(super) fn offer(
        &mut self,
        c: &Choice,
        p: &Problem,
        front: &[Front<'_>; 3],
        open: [bool; 3],
    ) -> u16 {
        let (op, x) = (c.op.0, c.x.0);
        let previous = array::from_fn(|i| front[i].fits[0].predict(x));
        let holes = front
            .iter()
            .map(|f| {
                let leader = &f.fits[0];
                leader.outputs[..leader.view.cells]
                    .iter()
                    .filter(|v| v.is_none())
                    .count()
            })
            .sum::<usize>();
        let d = digits(x);
        let unseen = (0..3)
            .filter(|&i| {
                let j = (i + 1) % 3;
                !p.samples.keys().any(|&z| {
                    let old = digits(z);
                    old[i] == d[i] && old[j] == d[j]
                })
            })
            .count();
        let data = [
            p.samples.len() as u32,
            p.checks.len() as u32,
            open.into_iter().filter(|&v| v).count() as u32,
            holes as u32,
            front.iter().map(|f| f.top as u32).sum(),
            front.iter().filter(|f| f.work.visits > 0).count() as u32,
            c.uncertainty as u32,
            c.diversity as u32,
            c.dissent as u32,
            c.contrast as u32,
            previous.iter().filter(|v| v.is_none()).count() as u32,
            unseen as u32,
        ];
        self.current.push(Offer {
            op,
            x,
            data,
            previous,
        });
        if self.enabled {
            self.method.rank(&data)
        } else {
            0
        }
    }
    /// Capture the entire eligible menu before the oracle is called.
    pub(super) fn commit(&mut self, op: u8, x: u8) {
        use std::cmp::Reverse;
        let v2 = self
            .current
            .iter()
            .max_by_key(|o| {
                let v = o.data;
                (
                    v[Signal::Uncertainty as usize],
                    v[Signal::Novelty as usize],
                    v[Signal::Dissent as usize],
                    v[Signal::Contrast as usize],
                    Reverse(v[Signal::Observations as usize]),
                    Reverse(o.op),
                    Reverse(o.x),
                )
            })
            .expect("eligible menu");
        self.frames.push(Frame {
            changed: (v2.op, v2.x) != (op, x),
            options: std::mem::take(&mut self.current),
        });
    }
    fn reflect(self, report: &Report) -> Result<Experience> {
        let mut record = Experience {
            method_sha256: self.method.fingerprint()?,
            transcript_sha256: digest(
                &report
                    .probes
                    .iter()
                    .map(|p| (p.op, p.input, p.output))
                    .collect::<Vec<_>>(),
            )?,
            decisions: self.frames.len(),
            overridden: self.frames.iter().filter(|f| f.changed).count(),
            censored: report
                .decisions
                .iter()
                .filter(|d| !matches!(d.status, Status::Verified | Status::Rejected))
                .count(),
            focus: vec![],
            probe: vec![],
        };
        let outcomes: BTreeMap<_, _> = report.decisions.iter().map(|d| (d.op, d)).collect();
        let answers: BTreeMap<_, _> = report
            .probes
            .iter()
            .map(|p| ((p.op, p.input), digits(p.output)))
            .collect();
        for (step, frame) in self.frames.iter().enumerate() {
            let chosen = &report.probes[step];
            let mut costs = BTreeMap::new();
            let mut refutations = vec![];
            for o in &frame.options {
                let outcome = outcomes[&o.op];
                // Compare remaining observed work, not wall-clock order.
                // Budget-limited or unresolved operations are censored.
                if outcome.status == Status::Verified {
                    let left =
                        outcome.observations - o.data[Signal::Observations as usize] as usize;
                    costs.entry(o.op).or_insert((left, o.data));
                }
                if o.op != chosen.op {
                    continue;
                }
                // Eligible options have never been queried at this point.
                // Only a later real observation can supply a hindsight label.
                if let Some(y) = answers.get(&(o.op, o.x)) {
                    let wrong = o
                        .previous
                        .iter()
                        .zip(y)
                        .filter(|(v, a)| v.is_some_and(|b| b != **a))
                        .count();
                    refutations.push((wrong, o.data));
                }
            }
            if let (Some(&(lo, better)), Some(&(hi, other))) = (
                costs.values().min_by_key(|p| p.0),
                costs.values().max_by_key(|p| p.0),
            ) {
                if lo < hi {
                    record.focus.push(Pair { better, other });
                }
            }
            // Compare two actually observed questions of the same operation
            // against exactly the same earlier forecast. Never infer a
            // counterfactual episode return from a different ordering.
            if let (Some(&(lo, other)), Some(&(hi, better))) = (
                refutations.iter().min_by_key(|p| p.0),
                refutations.iter().max_by_key(|p| p.0),
            ) {
                if lo < hi {
                    record.probe.push(Pair { better, other });
                }
            }
        }
        Ok(record)
    }
}

impl Library {
    /// The program is frozen throughout a lesson. It can only change the
    /// ordering of eligible questions. All V2 confirmation gates still apply.
    pub fn study(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        method: &Method,
    ) -> Result<(Report, Experience)> {
        self.observe_with(teacher, budget, method, None)
    }
    pub(super) fn observe_with(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        method: &Method,
        experiments: Option<&mut super::operations::Runtime<'_>>,
    ) -> Result<(Report, Experience)> {
        method.validate()?;
        let mut observer = Observer {
            method,
            enabled: false,
            current: vec![],
            frames: vec![],
        };
        let log = self.inquire(
            teacher,
            budget,
            Policy::Active,
            Some(&mut observer),
            experiments,
        )?;
        let experience = observer.reflect(&log)?;
        Ok((log, experience))
    }
}
