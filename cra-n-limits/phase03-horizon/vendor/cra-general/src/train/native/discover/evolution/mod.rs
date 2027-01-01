//! Within-life graph edits with delayed, prequential evidence.
//!
//! The only trainable object is Plastic. Two continuations of the same
//! checkpoint are executed in series and charged. One is committed. All
//! future questions are answered by both before the corresponding feedback
//! can enter the history. The estimator is discarded at inference.
use super::*;
use crate::Result;
mod edit;
mod induction;
mod opinion;
pub use edit::{Edit, LIMIT, Proposal};
pub use induction::Model;
pub use opinion::{FIELDS, History, Input, Mark, Method, Verdict};

/// An inactive, optimizer-complete branch. All retained coordinates, including
/// Adam time, travel with that branch across a structural change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct State {
    pub trainer: Vec<u8>,
    pub graph: Graph,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    pub age: usize,
    pub clock: u64,
}
impl State {
    pub fn save(m: &Plastic) -> Self {
        assert_eq!(m.base.family(), Family::Prior);
        assert!(!m.lock_unit);
        Self {
            trainer: m.base.state(),
            graph: m.graph.as_ref().unwrap().clone(),
            first: m.first.clone(),
            second: m.second.clone(),
            age: m.age,
            clock: m.base.clock(),
        }
    }
    pub fn load(&self) -> Result<Plastic> {
        let base = Encoder::restored_prior(&self.trainer)?;
        assert_eq!(base.clock(), self.clock);
        let n = self.graph.params.len();
        assert!(n <= LIMIT);
        assert_eq!((self.first.len(), self.second.len()), (n, n));
        Ok(Plastic {
            base,
            graph: Some(self.graph.clone()),
            first: self.first.clone(),
            second: self.second.clone(),
            age: self.age,
            lock_unit: false,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Forecast {
    pub predictions: Vec<Vec<u8>>,
    pub mean_confidence: f64,
    pub support_hits: usize,
    pub support_count: usize,
    pub nodes: usize,
    pub edges: usize,
    pub parameters: usize,
    pub trajectory: Vec<f64>,
}
impl Forecast {
    fn collect(
        m: &Plastic,
        table: &Evidence,
        questions: &[Query],
        recent: &[Episode],
        trajectory: Vec<f64>,
    ) -> Self {
        let (p, signal) = m.calibrate(table);
        let mut conf = 0.;
        let mut predict = |q: &Query| {
            let (v, margin) = p.predict(&signal, q, Intervention::Original);
            conf += margin;
            v.iter().map(|u| u[0]).collect::<Vec<_>>()
        };
        let predictions = questions.iter().map(|q| predict(q)).collect();
        let mean_confidence = conf / questions.len() as f64;
        let support_hits = recent
            .iter()
            .filter(|q| {
                p.predict(&signal, &q.query, Intervention::Original)
                    .0
                    .iter()
                    .map(|z| z[0])
                    .eq(q.observed.iter().copied())
            })
            .count();
        let g = m.graph.as_ref().unwrap();
        let (nodes, edges) = g.footprint();
        Self {
            predictions,
            mean_confidence,
            support_hits,
            support_count: recent.len(),
            nodes,
            edges,
            parameters: g.params.len(),
            trajectory,
        }
    }
    pub fn grade(&self, answers: &[Vec<u8>]) -> Mark {
        assert_eq!(answers.len(), self.predictions.len());
        let mut m = Mark::default();
        for (y, p) in answers.iter().zip(&self.predictions) {
            assert_eq!(y.len(), p.len());
            m.whole += u16::from(y == p);
            m.symbols += p.iter().zip(y).filter(|(a, b)| a == b).count() as u16;
        }
        m
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Record {
    pub round: usize,
    pub prefix: usize,
    pub age: usize,
    pub clock: u64,
    pub joint_locked: bool,
    pub proposal: Proposal,
    pub early: [Forecast; 2],
    pub quick: [Mark; 2],
    pub descriptors: Input,
    pub decision: Verdict,
    pub future: [Forecast; 2],
    pub later: [Mark; 2],
    pub adopt: bool,
    pub preference: i8,
    pub resulting_age: usize,
    pub resulting_clock: u64,
}
fn cues(p: &Proposal, x: &[Forecast; 2], m: [Mark; 2]) -> Input {
    use opinion::signed;
    let [a, b] = x;
    let end = |q: &Forecast| *q.trajectory.last().unwrap();
    let gain = |q: &Forecast| q.trajectory[0] - end(q);
    let cmp = |a: f64, b: f64| signed(a.total_cmp(&b));
    let mut f = [0; FIELDS.len()];
    f[..13].copy_from_slice(&[
        1,
        signed(m[1].whole.cmp(&m[0].whole)),
        signed(m[1].symbols.cmp(&m[0].symbols)),
        cmp(b.mean_confidence, a.mean_confidence),
        signed(b.support_hits.cmp(&a.support_hits)),
        cmp(b.trajectory[0], a.trajectory[0]),
        cmp(end(b), end(a)),
        cmp(gain(b), gain(a)),
        signed(p.inherited.cmp(&a.parameters)),
        signed(b.edges.cmp(&a.edges)),
        signed(b.parameters.cmp(&a.parameters)),
        signed(b.nodes.cmp(&a.nodes)),
        signed(p.next.shared.cmp(&p.old.shared)),
    ]);
    f[13 + p.operation as usize] = 1;
    f
}
fn train(
    m: &mut Plastic,
    table: &Evidence,
    count: usize,
    locked: bool,
    lr: f64,
) -> Result<Vec<f64>> {
    // A contradictory prefix can leave no eligible rows after role induction.
    // Do not divide by zero, consume an optimizer step or fabricate a fallback.
    if table.rows(m.shape()).is_empty() {
        return Err(crate::Error::Value(
            "no identifiable transitions in the observed prefix".into(),
        ));
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let loss = if locked {
            m.graph_only(table, lr)
        } else {
            m.step(table, lr)
        };
        assert!(loss.is_finite());
        out.push(loss);
    }
    Ok(out)
}
pub fn advance(m: &mut Plastic, e: &Evidence, n: usize, locked: bool, lr: f64) -> Result<Vec<f64>> {
    train(m, e, n, locked, lr)
}

pub struct Preview {
    start_age: usize,
    start_clock: u64,
    round: usize,
    prefix: usize,
    locked: bool,
    pub proposal: Proposal,
    pub early: [Forecast; 2],
    pub states: [State; 2],
}
pub struct Choice {
    start_age: usize,
    start_clock: u64,
    round: usize,
    prefix: usize,
    locked: bool,
    pub proposal: Proposal,
    pub early: [Forecast; 2],
    pub states: [State; 2],
    pub quick: [Mark; 2],
    pub descriptors: Input,
    pub decision: Verdict,
    method: Method,
}
pub struct Delayed {
    choice: Choice,
    pub future: [Forecast; 2],
}

fn source(seen: &[Episode]) -> &[Episode] {
    &seen[seen.len().saturating_sub(24)..]
}
impl Preview {
    /// First window has no labels. Neither arm has access to the next window.
    pub fn start(
        start: State,
        seen: &[Episode],
        questions: &[Query],
        seed: u64,
        round: usize,
        steps: usize,
        locked: bool,
        lr: f64,
    ) -> Result<Self> {
        let proposal = Proposal::draw(start.graph.spec, seed, round);
        Self::contest(start, seen, questions, proposal, round, steps, locked, lr)
    }
    pub fn contest(
        start: State,
        seen: &[Episode],
        questions: &[Query],
        mut proposal: Proposal,
        round: usize,
        steps: usize,
        locked: bool,
        lr: f64,
    ) -> Result<Self> {
        assert!(steps > 0 && !questions.is_empty());
        let table = Evidence::from(seen);
        let mut run = |change| {
            let mut m = start.load()?;
            if change {
                proposal.install(&mut m)
            }
            let losses = train(&mut m, &table, steps, locked, lr)?;
            let stats = Forecast::collect(&m, &table, questions, source(seen), losses);
            Ok::<_, crate::Error>((stats, State::save(&m)))
        };
        let (a, sa) = run(false)?;
        let (b, sb) = run(true)?;
        Ok(Self {
            start_age: start.age,
            start_clock: start.clock,
            round,
            prefix: seen.len(),
            locked,
            proposal,
            early: [a, b],
            states: [sa, sb],
        })
    }
    /// The choice is made before its future questions or feedback are supplied.
    pub fn select(self, history: &History, method: Method, answers: &[Vec<u8>]) -> Choice {
        assert!(
            history.events.len() == self.round
                || (method == Method::Frozen && history.events.len() < self.round)
        );
        let quick = self.early.each_ref().map(|a| a.grade(answers));
        let descriptors = cues(&self.proposal, &self.early, quick);
        let decision = history.predict(
            descriptors,
            quick[1].fast(&quick[0]),
            method,
            self.proposal.coin,
        );
        Choice {
            start_age: self.start_age,
            start_clock: self.start_clock,
            round: self.round,
            prefix: self.prefix,
            locked: self.locked,
            proposal: self.proposal,
            early: self.early,
            states: self.states,
            quick,
            descriptors,
            decision,
            method,
        }
    }
}
impl Choice {
    /// Equal update count and prefix for both actions. Execute only one at a time.
    pub fn continue_learning(
        mut self,
        seen: &[Episode],
        questions: &[Query],
        steps: usize,
        lr: f64,
    ) -> Result<Delayed> {
        assert!(steps > 0 && !questions.is_empty());
        assert_eq!(seen.len(), self.prefix + self.early[0].predictions.len());
        let table = Evidence::from(seen);
        let mut run = |k: usize| {
            let mut m = self.states[k].load()?;
            let loss = train(&mut m, &table, steps, self.locked, lr)?;
            let result = Forecast::collect(&m, &table, questions, source(seen), loss);
            self.states[k] = State::save(&m);
            Ok::<_, crate::Error>(result)
        };
        let future = [run(0)?, run(1)?];
        Ok(Delayed {
            choice: self,
            future,
        })
    }
}
impl Delayed {
    pub fn states(&self) -> &[State; 2] {
        &self.choice.states
    }
    pub fn settle(self, history: &mut History, feedback: &[Vec<u8>]) -> (State, Record) {
        let c = self.choice;
        assert_eq!(history.events.len(), c.round);
        let later = self.future.each_ref().map(|z| z.grade(feedback));
        let preference = later[1].compare(&later[0]);
        // Hindsight is a separate diagnostic, not a deployable policy.
        let adopt = if c.method == Method::Hindsight {
            preference > 0
        } else {
            c.decision.called
        };
        history.remember(
            c.method,
            c.descriptors,
            &c.decision,
            c.quick,
            c.early[0].predictions.len(),
            later,
            feedback.len(),
            adopt,
            c.proposal.flip,
        );
        let [old, new] = c.states;
        let chosen = if adopt { new } else { old };
        let result = Record {
            round: c.round,
            prefix: c.prefix,
            age: c.start_age,
            clock: c.start_clock,
            joint_locked: c.locked,
            proposal: c.proposal,
            early: c.early,
            quick: c.quick,
            descriptors: c.descriptors,
            decision: c.decision,
            future: self.future,
            later,
            adopt,
            preference,
            resulting_age: chosen.age,
            resulting_clock: chosen.clock,
        };
        (chosen, result)
    }
}
mod lifetime;
pub use lifetime::Lifetime;
mod reuse;
pub use reuse::{DelayedUse, Revision};
