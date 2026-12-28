//! Learning operations from the observed effects of public questions.
//! An operator may replace a question inside the already selected symbol.
//! It cannot allocate labels, inspect answers, or relax any proof gate.
mod cover;
mod effects;
mod experiment;
mod repair;
mod worlds;
use super::{
    Library, Oracle, Report, Status, public,
    space::Front,
    strategy::{Book, Method},
};
use anyhow::{Context, Result, ensure};
pub use effects::{Criterion, Recipe};
use effects::{Graph, Keys, Masks, NODES, State, apply, bindings};
pub use experiment::{
    Archive, History, alternate, cycle, develop, fixture, joint, joint_once, run,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

fn digest<T: Serialize>(v: &T) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(v)?)))
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mechanism {
    pub criterion: Criterion,
    pub recipes: Vec<Recipe>,
}
impl Mechanism {
    fn infer(traces: &[Trace]) -> Option<Self> {
        let criterion = effects::criterion(traces)?;
        let recipes = effects::mine(traces, &criterion);
        Some(Self { criterion, recipes })
    }
    fn check(&self) -> Result<()> {
        ensure!(
            self.criterion.predicate != 0
                && self.criterion.certificates >= 2
                && self.criterion.concordant > self.criterion.discordant,
            "unsupported criterion"
        );
        let mut seen = BTreeSet::new();
        for r in &self.recipes {
            ensure!(
                r.keys.iter().all(|&v| v < 7)
                    && r.keys.iter().filter(|&&v| v != 0).count() >= 2
                    && effects::canonical(r.keys) == r.keys
                    && seen.insert(r.keys)
                    && r.sources >= 2
                    && r.historical_questions > r.planned_questions
                    && r.require.is_disjoint(&r.exclude)
                    && r.require.union(&r.exclude).all(|v| *v < 512),
                "invalid learned operator"
            );
        }
        Ok(())
    }
    pub fn fingerprint(&self) -> Result<String> {
        digest(self)
    }
}

#[derive(Debug, Serialize)]
struct Step {
    op: u8,
    x: u8,
    eligible: u64,
    before: State,
    after: State,
}

#[derive(Default, Debug, Serialize)]
struct Trace {
    steps: Vec<Step>,
    verified: BTreeSet<u8>,
}

#[derive(Default, Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub prevented: usize,
    pub plans: usize,
    pub completed: usize,
    pub contradicted: usize,
    pub invalidated: usize,
    pub actions: usize,
    pub changed: usize,
    pub search_visits: usize,
    pub capped: usize,
    pub sensed: usize,
}
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
#[derive(PartialEq, Eq, Clone, Copy, Deserialize)]
pub enum End {
    Completed,
    PredictionFailed,
    Stale,
    Interrupted,
}
#[derive(Debug, Serialize)]
pub struct Attempt {
    pub patterns: BTreeSet<u16>,
    pub symbol: u8,
    pub start: usize,
    pub recipe: usize,
    pub keys: Keys,
    pub witnesses: usize,
    pub obligations: u32,
    pub inputs: Vec<u8>,
    pub executed: usize,
    pub outcome: End,
}

#[derive(Default, Debug, Serialize)]
pub struct Audit {
    pub counts: Counts,
    pub attempts: Vec<Attempt>,
}

struct Running {
    index: usize,
    expected: Masks,
    queue: VecDeque<u8>,
}
struct Pending {
    op: u8,
    x: u8,
    eligible: u64,
    before: State,
}

pub(super) struct Runtime<'a> {
    mechanism: Option<&'a Mechanism>,
    shapes: Vec<(usize, Keys)>,
    eligible: BTreeMap<u8, u64>,
    plans: BTreeMap<u8, Running>,
    pending: Option<Pending>,
    trace: Trace,
    audit: Audit,
    greedy: bool,
}
impl<'a> Runtime<'a> {
    fn new(mechanism: Option<&'a Mechanism>, greedy: bool) -> Self {
        let mut shapes = vec![];
        if let Some(m) = mechanism {
            for (i, recipe) in m.recipes.iter().enumerate() {
                for keys in bindings(recipe.keys) {
                    shapes.push((i, keys))
                }
            }
        }
        Self {
            mechanism,
            shapes,
            eligible: BTreeMap::new(),
            plans: BTreeMap::new(),
            pending: None,
            trace: Trace::default(),
            audit: Audit::default(),
            greedy,
        }
    }
    pub(super) fn reset(&mut self) {
        self.eligible.clear()
    }
    pub(super) fn offer(&mut self, op: u8, x: u8) {
        *self.eligible.entry(op).or_default() |= 1u64 << x;
    }
    pub(super) fn inspect(&mut self, op: u8, front: &[Front<'_>; 3], ready: bool) {
        if !self.pending.as_ref().is_some_and(|s| s.op == op) {
            return;
        }
        let p = self.pending.take().expect("observed pending action");
        let after = State::sense(front, ready);
        self.audit.counts.sensed += 1;
        if let Some(plan) = self.plans.get(&op) {
            let m = self.mechanism.expect("running plan");
            let status = if after.select(m.criterion.predicate) != plan.expected {
                self.audit.counts.contradicted += 1;
                Some(End::PredictionFailed)
            } else if plan.queue.is_empty() {
                self.audit.counts.completed += 1;
                Some(End::Completed)
            } else {
                None
            };
            if let Some(status) = status {
                self.audit.attempts[plan.index].outcome = status;
                self.plans.remove(&op);
            }
        }
        self.trace.steps.push(Step {
            op,
            x: p.x,
            eligible: p.eligible,
            before: p.before,
            after,
        });
    }

    // Count prior independent local transitions supporting this binding.
    fn witnesses(&self, op: u8, keys: Keys, predicate: u8) -> usize {
        self.trace
            .steps
            .iter()
            .filter(|s| {
                if s.op != op {
                    return false;
                }
                let before = s.before.select(predicate);
                let after = s.after.select(predicate);
                before != after && apply(before, keys, s.x) == after
            })
            .count()
    }
    fn propose(&mut self, op: u8, masks: Masks, eligible: u64, state: &State) {
        let Some(m) = self.mechanism else { return };
        let mut blocked = None;
        for &(recipe, keys) in &self.shapes {
            if blocked == Some(recipe) {
                continue;
            }
            let Some(graph) = Graph::bind(keys, masks, eligible) else {
                continue;
            };
            let witnesses = self.witnesses(op, keys, m.criterion.predicate);
            let patterns = state.patterns();
            let r = &m.recipes[recipe];
            if !r.require.is_subset(&patterns) || !r.exclude.is_disjoint(&patterns) {
                self.audit.counts.prevented += 1;
                blocked = Some(recipe);
                continue;
            }
            let Some(plan) = cover::plan(
                &graph.offers,
                graph.goal,
                if self.greedy { 0 } else { NODES },
            ) else {
                continue;
            };
            self.audit.counts.search_visits += plan.visits;
            self.audit.counts.capped += usize::from(plan.exhausted);
            if plan.questions.len() >= graph.goal.count_ones() as usize {
                continue;
            }
            let index = self.audit.attempts.len();
            self.audit.attempts.push(Attempt {
                patterns,
                symbol: op,
                start: self.trace.steps.len(),
                recipe,
                keys,
                witnesses,
                obligations: graph.goal.count_ones(),
                inputs: plan.questions.clone(),
                executed: 0,
                outcome: End::Interrupted,
            });
            self.audit.counts.plans += 1;
            self.plans.insert(
                op,
                Running {
                    index,
                    expected: masks,
                    queue: plan.questions.into(),
                },
            );
            return;
        }
    }
    pub(super) fn next(
        &mut self,
        op: u8,
        base: u8,
        front: &[Front<'_>; 3],
        ready: bool,
    ) -> Result<u8> {
        let eligible = *self.eligible.get(&op).context("no eligible questions")?;
        ensure!(self.pending.is_none(), "lost intervention result");
        let before = State::sense(front, ready);
        self.audit.counts.sensed += 1;
        let mut x = base;
        if let Some(m) = self.mechanism {
            let masks = before.select(m.criterion.predicate);
            if let Some(plan) = self.plans.get(&op) {
                if ready
                    || plan.expected != masks
                    || plan
                        .queue
                        .front()
                        .is_none_or(|&q| eligible & (1u64 << q) == 0)
                {
                    self.audit.attempts[plan.index].outcome = End::Stale;
                    self.audit.counts.invalidated += 1;
                    self.plans.remove(&op);
                }
            }
            if !ready && !self.plans.contains_key(&op) {
                self.propose(op, masks, eligible, &before);
            }
            if let Some(plan) = self.plans.get_mut(&op) {
                x = plan.queue.pop_front().context("empty operation")?;
                let attempt = &mut self.audit.attempts[plan.index];
                plan.expected = apply(masks, attempt.keys, x);
                attempt.executed += 1;
                self.audit.counts.actions += 1;
                self.audit.counts.changed += usize::from(x != base);
            }
        }
        ensure!(
            eligible & (1u64 << x) != 0,
            "operator escaped the public menu"
        );
        self.pending = Some(Pending {
            op,
            x,
            eligible,
            before,
        });
        Ok(x)
    }
}

impl Library {
    fn operate(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        method: &Method,
        mechanism: Option<&Mechanism>,
        greedy: bool,
    ) -> Result<(Report, Audit, Trace)> {
        if let Some(m) = mechanism {
            m.check()?;
        }
        let mut runtime = Runtime::new(mechanism, greedy);
        let (report, _) = self.observe_with(teacher, budget, method, Some(&mut runtime))?;
        ensure!(
            runtime.pending.is_none() && runtime.trace.steps.len() == report.probes.len(),
            "incomplete causal record"
        );
        runtime.trace.verified = report
            .decisions
            .iter()
            .filter(|d| d.status == Status::Verified)
            .map(|d| d.op)
            .collect();
        Ok((report, runtime.audit, runtime.trace))
    }
    /// Only the reviewed operation library is used here. The caller supplies
    /// the V3 parent so that old programs cannot silently change underneath it.
    pub fn experiment(
        &mut self,
        teacher: &mut impl Oracle,
        budget: usize,
        parent: &Book,
        archive: &Archive,
    ) -> Result<(Report, Audit)> {
        let method = parent.current();
        ensure!(
            archive.parent() == method.fingerprint()?,
            "different strategy parent"
        );
        let (report, audit, _) = self.operate(teacher, budget, &method, archive.active(), false)?;
        Ok((report, audit))
    }
}
