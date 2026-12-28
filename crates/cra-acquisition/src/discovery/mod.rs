//! Bounded acquisition from public queries and a terminal yes/no check.
//! The same algorithm works with external teachers implementing Oracle.
mod bench;
mod latent;
mod library;
pub mod operations;
mod protocol;
pub mod representation;
mod space;
pub mod strategy;

use crate::language::{digits, pack};
use anyhow::{Result, ensure};
use cra_general::rng::SplitMix64;
pub use library::Library;
pub use protocol::{fixture, run, score};
use serde::Serialize;
use space::{Front, Space};
use std::{
    array,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};

/// No access to the examiner's seed, target decompositions or answer table.
/// States are 16*a + 4*b + c. Each public pair may be asked at most once.
pub trait Oracle {
    fn symbols(&self) -> Vec<u8>;
    fn ask(&mut self, op: u8, x: u8) -> Result<u8>;
    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool>;
}

pub fn public(x: u8) -> bool {
    x < 64 && digits(x).iter().sum::<u8>() % 4 != 0
}
const CHALLENGES: usize = 4;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Policy {
    Active,
    /// Keep all verified programs, but expose only their outputs as features.
    Roots,
    /// Identical inference and verification, but no invented input features.
    Raw,
    /// Uniform question among eligible pairs. All other gates stay active.
    Random(u64),
}

#[derive(Debug, Serialize)]
pub struct Conflict {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latent_classes: Option<[u8; 16]>,
    pub axis: usize,
    pub earlier: u8,
    pub predicted: u8,
    pub observed: u8,
    pub uses_invention: bool,
    pub leading: bool,
    projection: Vec<library::Feature>,
}

#[derive(Debug, Serialize)]
pub struct Question {
    pub latent_candidates: [usize; 3],
    pub partial_search: bool,
    pub op: u8,
    pub input: u8,
    pub output: u8,
    pub uncertainty: [u64; 3],
    pub predictions: [Option<u8>; 3],
    pub challenge: bool,
    pub conflicts: Vec<Conflict>,
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Status {
    Verified,
    Rejected,
    Budget,
    NoConsistentView,
    Indistinguishable,
    InsufficientChallenges,
}

#[derive(Debug, Serialize)]
pub struct Decision {
    pub op: u8,
    pub status: Status,
    pub observations: usize,
    pub challenges: usize,
    pub surviving_views: [usize; 3],
    pub leading_views: [usize; 3],
    pub uncovered_cells: [Option<usize>; 3],
    /// Gaps among the cheapest enumerated explanations, indices only.
    pub unresolved_private_inputs: [Vec<u8>; 3],
    pub new_concepts: usize,
    pub reused_outputs: usize,
    pub nested_outputs: usize,
    pub latent_outputs: usize,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub chapter: usize,
    pub policy: Policy,
    pub budget: usize,
    pub probes: Vec<Question>,
    pub decisions: Vec<Decision>,
    pub proof_calls: usize,
    pub evaluated_views: usize,
    pub partition_visits: usize,
    pub sampled_fronts: usize,
    pub scored_questions: usize,
    pub search_truncated: bool,
}

#[derive(Default)]
struct Problem {
    samples: BTreeMap<u8, [u8; 3]>,
    // Predictions must be committed before observing the challenge answer.
    provisional: Option<[u8; 64]>,
    checks: Vec<u8>,
}

impl Problem {
    fn fronts<'a>(&self, space: &'a Space, log: &mut Report) -> [Front<'a>; 3] {
        log.evaluated_views += space.views.len() * 3;
        array::from_fn(|i| {
            let f = space.fit(&self.samples, i);
            log.partition_visits += f.work.visits;
            log.sampled_fronts += usize::from(f.work.sampled);
            f
        })
    }
    fn decision(&self, op: u8, front: &[Front<'_>; 3], status: Status) -> Decision {
        Decision {
            op,
            status,
            observations: self.samples.len(),
            challenges: self.checks.len(),
            surviving_views: array::from_fn(|i| front[i].fits.len()),
            leading_views: array::from_fn(|i| front[i].top),
            unresolved_private_inputs: array::from_fn(|i| {
                let f = &front[i];
                (0..64).filter(|&x| !public(x) && f.unresolved(x)).collect()
            }),
            uncovered_cells: array::from_fn(|i| {
                front[i].fits.first().map(|f| {
                    f.outputs[..f.view.cells]
                        .iter()
                        .filter(|v| v.is_none())
                        .count()
                })
            }),
            new_concepts: 0,
            reused_outputs: 0,
            nested_outputs: 0,
            latent_outputs: 0,
        }
    }
    fn refresh(&mut self, front: &[Front<'_>; 3]) {
        let next = front.iter().all(Front::settled).then(|| {
            array::from_fn(|x| {
                pack(array::from_fn(|i| {
                    front[i].fits[0].predict(x as u8).expect("settled")
                }))
            })
        });
        if next != self.provisional {
            self.checks.clear();
            self.provisional = next;
        }
    }
    fn observe(&mut self, op: u8, x: u8, y: u8, front: &[Front<'_>; 3]) -> Question {
        let actual = digits(y);
        let predictions = array::from_fn(|i| front[i].fits[0].predict(x));
        let mut conflicts = vec![];
        for (axis, f) in front.iter().enumerate() {
            // Keep the cheapest conflicting witness per category, including
            // near misses from the library even when they are not leading.
            let mut seen = BTreeSet::new();
            for (j, fit) in f.fits.iter().enumerate() {
                let Some(predicted) = fit.predict(x) else {
                    continue;
                };
                let leading = j < f.top;
                let uses_invention = fit.view.reused();
                if predicted == actual[axis] || !seen.insert((leading, uses_invention)) {
                    continue;
                }
                let ids = &fit.view.index;
                let earlier = *self
                    .samples
                    .keys()
                    .find(|&&old| ids[old as usize] == ids[x as usize])
                    .expect("empirical label");
                conflicts.push(Conflict {
                    latent_classes: fit.view.latent,
                    axis,
                    earlier,
                    predicted,
                    observed: actual[axis],
                    uses_invention,
                    leading,
                    projection: fit.view.args.clone(),
                });
            }
        }
        let challenge = self.provisional.is_some();
        if let Some(p) = &self.provisional {
            if p[x as usize] == y {
                self.checks.push(x)
            } else {
                self.provisional = None;
                self.checks.clear()
            }
        }
        self.samples.insert(x, actual);
        Question {
            latent_candidates: array::from_fn(|i| {
                if front[i].work.visits > 0 {
                    front[i].fits.len()
                } else {
                    0
                }
            }),
            partial_search: front.iter().any(|f| f.work.sampled),
            op,
            input: x,
            output: y,
            uncertainty: array::from_fn(|i| front[i].uncertainty(x)),
            predictions,
            challenge,
            conflicts,
        }
    }
}

fn novelty(x: u8, prior: impl Iterator<Item = u8>) -> usize {
    let d = digits(x);
    let mut new = [true; 3];
    for other in prior {
        let q = digits(other);
        for i in 0..3 {
            new[i] &= d[i] != q[i];
        }
    }
    new.into_iter().filter(|&b| b).count()
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Choice {
    priority: u16,
    lottery: u64,
    uncertainty: u64,
    diversity: usize,
    dissent: u64,
    contrast: usize,
    observations: Reverse<usize>,
    op: Reverse<u8>,
    x: Reverse<u8>,
}

impl Library {
    /// A chapter is appended transactionally. A failed or missing proof
    /// publishes no bindings. Previous chapters are never overwritten.
    pub fn discover(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        policy: Policy,
    ) -> Result<Report> {
        self.inquire(teacher, budget, policy, None, None)
    }

    fn inquire(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        policy: Policy,
        mut observer: Option<&mut strategy::Observer<'_>>,
        mut experiments: Option<&mut operations::Runtime<'_>>,
    ) -> Result<Report> {
        let symbols = teacher.symbols();
        if let Some(s) = observer.as_deref_mut() {
            s.begin(symbols.len(), budget);
        }
        ensure!(
            (1..=16).contains(&symbols.len()) && self.chapters() < 64 && budget <= 16 * 48,
            "bad discovery limits"
        );
        let mut tasks: BTreeMap<_, _> =
            symbols.iter().map(|&op| (op, Problem::default())).collect();
        ensure!(tasks.len() == symbols.len(), "duplicate symbol");
        let mut rng = if let Policy::Random(seed) = policy {
            Some(SplitMix64::new(seed))
        } else {
            None
        };
        let mut memory = self.clone();
        let chapter = memory.chapters();
        memory.chapters.push(BTreeMap::new());
        let mut log = Report {
            chapter,
            policy,
            budget,
            probes: vec![],
            decisions: vec![],
            proof_calls: 0,
            evaluated_views: 0,
            partition_visits: 0,
            sampled_fronts: 0,
            scored_questions: 0,
            search_truncated: false,
        };
        let mut space = Space::build(&memory, policy);
        loop {
            if let Some(r) = experiments.as_deref_mut() {
                r.reset();
            }
            if let Some(s) = observer.as_deref_mut() {
                s.reset();
            }
            log.search_truncated |= space.truncated;
            let mut ready = None;
            let mut best = None;
            let mut pending = vec![];
            for (&op, task) in &mut tasks {
                let front = task.fronts(&space, &mut log);
                task.refresh(&front);
                if let Some(r) = experiments.as_deref_mut() {
                    r.inspect(op, &front, task.provisional.is_some());
                }
                if task.checks.len() >= CHALLENGES {
                    ready = Some(op);
                    break;
                }
                let mut reason = if task.provisional.is_some() {
                    Status::InsufficientChallenges
                } else {
                    Status::Indistinguishable
                };
                if front.iter().any(|f| f.top == 0) {
                    reason = Status::NoConsistentView;
                } else {
                    let open = front.each_ref().map(|f| !f.settled());
                    for x in (0..64).filter(|&x| public(x) && !task.samples.contains_key(&x)) {
                        let uncertainty = front.iter().map(|f| f.uncertainty(x)).sum();
                        if uncertainty == 0
                            && task.provisional.is_none()
                            && !front
                                .iter()
                                .zip(open)
                                .any(|(f, unsettled)| unsettled && f.dissent(x) > 0)
                        {
                            continue;
                        }
                        reason = Status::Budget;
                        if log.probes.len() >= budget {
                            break;
                        }
                        log.scored_questions += 1;
                        if let Some(r) = experiments.as_deref_mut() {
                            r.offer(op, x);
                        }
                        let diversity = if task.provisional.is_some() {
                            novelty(x, task.checks.iter().copied())
                        } else {
                            novelty(x, task.samples.keys().copied())
                        };
                        let mut choice = Choice {
                            priority: 0,
                            lottery: rng.as_mut().map_or(0, SplitMix64::next_u64),
                            uncertainty,
                            diversity,
                            dissent: front.iter().map(|f| f.dissent(x)).sum(),
                            contrast: if task.provisional.is_some() {
                                front.iter().map(|f| f.fits[0].contrast(x)).sum()
                            } else {
                                0
                            },
                            observations: Reverse(task.samples.len()),
                            op: Reverse(op),
                            x: Reverse(x),
                        };
                        if let Some(s) = observer.as_deref_mut() {
                            choice.priority = s.offer(&choice, task, &front, open);
                        }
                        if best.as_ref().is_none_or(|v| choice > *v) {
                            best = Some(choice);
                        }
                    }
                }
                pending.push(task.decision(op, &front, reason));
            }
            if let Some(op) = ready {
                let task = tasks.remove(&op).expect("active problem");
                let front = task.fronts(&space, &mut log);
                let mut decision = task.decision(op, &front, Status::Rejected);
                let mut draft = memory.clone();
                let bindings = array::from_fn(|i| {
                    let f = &front[i].fits[0];
                    f.view.compile(&mut draft, &f.complete().expect("settled"))
                });
                draft.chapters[chapter].insert(op, bindings);
                draft.encode()?;
                let claim = task.provisional.expect("checked");
                for x in 0..64 {
                    ensure!(
                        draft.infer(chapter, x, &[op], None)? == Some(claim[x as usize]),
                        "concept compilation mismatch"
                    );
                }
                log.proof_calls += 1;
                if teacher.certify(op, &claim)? {
                    decision.status = Status::Verified;
                    decision.new_concepts = draft.concept_count() - memory.concept_count();
                    for f in &front {
                        let v = &f.fits[0].view;
                        if v.latent.is_some() {
                            decision.latent_outputs += 1;
                        }
                        if v.reused() {
                            decision.reused_outputs += 1;
                            if v.args.len() > 1 {
                                decision.nested_outputs += 1;
                            }
                        }
                    }
                    memory = draft;
                    // Reconsider every unresolved problem from the same
                    // evidence, including problems with no surviving view.
                    if !tasks.is_empty() {
                        space = Space::build(&memory, policy);
                    }
                }
                log.decisions.push(decision);
            } else if let Some(choice) = best {
                let (op, mut x) = (choice.op.0, choice.x.0);
                let task = tasks.get_mut(&op).expect("active problem");
                let front = task.fronts(&space, &mut log);
                if let Some(r) = experiments.as_deref_mut() {
                    x = r.next(op, x, &front, task.provisional.is_some())?;
                }
                if let Some(s) = observer.as_deref_mut() {
                    s.commit(op, x);
                }
                let y = teacher.ask(op, x)?;
                ensure!(y < 64, "invalid observation");
                log.probes.push(task.observe(op, x, y, &front));
            } else {
                log.decisions.extend(pending);
                break;
            }
        }
        memory.encode()?;
        *self = memory;
        Ok(log)
    }
}
