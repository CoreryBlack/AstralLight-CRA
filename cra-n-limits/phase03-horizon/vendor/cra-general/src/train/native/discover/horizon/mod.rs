//! Short trials, new observations, a new activity, a binding choice and
//! subsequent learning. The prediction side has no access to either label set.
mod life;
mod policy;
pub use life::Life;
pub(super) mod scan;
use super::{
    Episode, Evidence, Family, Intervention, Pair, Plastic, Query,
    evolution::{Proposal, State},
    joint::{Joint, JointFile},
    network::{Graph, Shape},
};
use crate::{Result, lm::working::EventBatch, train::ports::PairRule};
pub use policy::*;
pub use scan::Fused;
use serde::{Deserialize, Serialize};

pub trait Predictor {
    fn solve(&self, q: &Query, probe: Intervention) -> Result<Vec<Pair>>;
    fn respond(&self, batch: &EventBatch, window: usize) -> Result<(Vec<u8>, usize)>;
    fn feature_bytes(&self) -> usize;
}

impl Predictor for Joint {
    fn solve(&self, q: &Query, probe: Intervention) -> Result<Vec<Pair>> {
        self.predict(q, probe)
    }
    fn respond(&self, batch: &EventBatch, window: usize) -> Result<(Vec<u8>, usize)> {
        self.compact(batch, window)
    }
    fn feature_bytes(&self) -> usize {
        self.compact_size()
    }
}

pub struct Study<'a> {
    pub labeled: &'a [Episode],
    pub table: Evidence,
}
impl<'a> Study<'a> {
    pub fn seen(prefix: &'a [Episode]) -> Self {
        Self {
            labeled: prefix,
            table: Evidence::from(prefix),
        }
    }
}
pub struct Streams<'a> {
    pub input: &'a [EventBatch],
    pub labels: &'a [i64],
}
impl<'a> Streams<'a> {
    pub fn row(&self, j: usize) -> (&'a EventBatch, &'a [i64]) {
        let count = self.input[0].steps[0].len();
        assert_eq!(count * self.input.len(), self.labels.len());
        let index = j % self.input.len();
        (
            &self.input[index],
            &self.labels[count * index..count * (index + 1)],
        )
    }
}
pub trait Learner: Sized {
    type Image: Clone + Serialize + serde::de::DeserializeOwned;
    type Deploy: Serialize;
    type Open: Predictor;
    fn start(initial: u64, graph: Option<Graph>) -> Self;
    fn snapshot(&self) -> Self::Image;
    fn resume(snapshot: &Self::Image) -> Result<Self>;
    fn topology(&self) -> Option<Shape>;
    fn mixed(&self) -> [bool; 2];
    fn footprint(&self) -> (usize, usize);
    fn edit(&mut self, p: &mut Proposal);
    fn build(&self, data: &Study) -> Self::Deploy;
    fn open(deployed: Self::Deploy) -> Result<Self::Open>;
    fn sizes(file: &Self::Deploy) -> [usize; 3];
    fn clocks(&self) -> [usize; 2];
    fn update(
        &mut self,
        math: Option<&Study>,
        events: Option<(&EventBatch, &[i64])>,
        lr: f64,
        rule: PairRule,
    ) -> Result<[f64; 2]>;
}

impl Learner for Plastic {
    type Image = State;
    type Deploy = JointFile;
    type Open = Joint;
    fn start(seed: u64, graph: Option<Graph>) -> Self {
        Self::new(Family::Prior, seed, graph)
    }
    fn snapshot(&self) -> State {
        State::save(self)
    }
    fn resume(s: &State) -> Result<Self> {
        s.load()
    }
    fn topology(&self) -> Option<Shape> {
        self.shape()
    }
    fn mixed(&self) -> [bool; 2] {
        self.graph.as_ref().unwrap().mixed()
    }
    fn footprint(&self) -> (usize, usize) {
        self.graph.as_ref().unwrap().footprint()
    }
    fn edit(&mut self, p: &mut Proposal) {
        p.install(self)
    }
    fn build(&self, data: &Study) -> JointFile {
        self.picture(Some(self.calibrate(&data.table).0.read))
    }
    fn open(file: JointFile) -> Result<Joint> {
        file.open()
    }
    fn sizes(file: &JointFile) -> [usize; 3] {
        file.sizes()
    }
    fn clocks(&self) -> [usize; 2] {
        [self.age, self.base.clock() as usize]
    }
    fn update(
        &mut self,
        math: Option<&Study>,
        events: Option<(&EventBatch, &[i64])>,
        lr: f64,
        rule: PairRule,
    ) -> Result<[f64; 2]> {
        Ok(match (math, events) {
            (Some(d), Some((x, y))) => {
                let [a, b, ..] = self.train_pair(&d.table, x, y, lr, rule)?;
                [a, b]
            }
            (Some(d), None) => [self.step(&d.table, lr), -1.],
            (None, Some((x, y))) => [-1., self.train_stream(x, y, lr)?],
            _ => panic!("missing observations"),
        })
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq)]
pub struct Cursor {
    pub math: usize,
    pub events: usize,
    pub joint: usize,
}
#[derive(Serialize, Debug, Clone)]
pub struct Segment {
    pub before: Cursor,
    pub after: Cursor,
    pub seen: [usize; 2],
    pub losses: Vec<[f64; 2]>,
}
impl Cursor {
    pub fn learn<M: Learner>(
        &mut self,
        m: &mut M,
        math: Option<&Study>,
        events: Option<&Streams>,
        steps: usize,
        lr: f64,
        rule: PairRule,
    ) -> Result<Segment> {
        let before = self.clone();
        let mut losses = Vec::with_capacity(steps);
        for _ in 0..steps {
            let v = m.update(math, events.map(|s| s.row(self.events)), lr, rule)?;
            assert!(v.iter().all(|x| x.is_finite()));
            losses.push(v);
            self.math += math.is_some() as usize;
            self.events += events.is_some() as usize;
            self.joint += (math.is_some() && events.is_some()) as usize;
        }
        assert_eq!(
            m.clocks(),
            [self.math, self.events + self.math - self.joint]
        );
        Ok(Segment {
            before,
            after: self.clone(),
            losses,
            seen: [
                math.map_or(0, |d| d.labeled.len()),
                events.map_or(0, |d| d.labels.len()),
            ],
        })
    }
}

pub struct Inputs<'a> {
    pub sequences: &'a [Query],
    pub tasks: &'a [EventBatch],
}
pub struct Replies<'a> {
    pub sequences: &'a [Episode],
    pub tasks: &'a [i64],
}
#[derive(Clone, Debug, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct Answers {
    pub sequences: Vec<Vec<u8>>,
    pub tasks: Vec<u8>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Probe {
    pub novel: Answers,
    pub old: Answers,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hits {
    pub sequences: Vec<bool>,
    pub positions: Vec<bool>,
    pub tasks: Vec<bool>,
}
impl Inputs<'_> {
    pub fn predict(&self, m: &impl Predictor) -> Result<Answers> {
        let mut y = Answers::default();
        for q in self.sequences {
            y.sequences.push(
                m.solve(q, Intervention::Original)?
                    .into_iter()
                    .map(|t| t[0])
                    .collect(),
            );
        }
        for x in self.tasks {
            y.tasks.extend(m.respond(x, 64)?.0);
        }
        Ok(y)
    }
    pub fn probe<M: Learner>(&self, m: &M, d: &Study, old: &Inputs) -> Result<Probe> {
        let net = M::open(m.build(d))?;
        Ok(Probe {
            novel: self.predict(&net)?,
            old: old.predict(&net)?,
        })
    }
}
impl Replies<'_> {
    pub fn hits(&self, y: &Answers) -> Hits {
        assert_eq!(y.sequences.len(), self.sequences.len());
        assert_eq!(y.tasks.len(), self.tasks.len());
        let mut positions = vec![];
        let sequences = self
            .sequences
            .iter()
            .zip(&y.sequences)
            .map(|(e, p)| {
                assert_eq!(e.observed.len(), p.len());
                positions.extend(e.observed.iter().zip(p).map(|(a, b)| a == b));
                &e.observed == p
            })
            .collect();
        let tasks = self
            .tasks
            .iter()
            .zip(&y.tasks)
            .map(|(a, b)| *a == i64::from(*b))
            .collect();
        Hits {
            sequences,
            positions,
            tasks,
        }
    }
}
fn fraction(v: &[bool], mask: Option<&[bool]>) -> f64 {
    if let Some(m) = mask {
        assert_eq!(v.len(), m.len());
    }
    let mut n = 0;
    let mut h = 0;
    for (i, &t) in v.iter().enumerate() {
        if mask.is_none_or(|m| m[i]) {
            n += 1;
            h += t as usize;
        }
    }
    h as f64 / n.max(1) as f64
}
pub struct Feedback<'a> {
    pub fresh: Replies<'a>,
    pub old: Replies<'a>,
    pub anchor: &'a Hits,
}
impl Feedback<'_> {
    fn mark(&self, y: &Probe) -> Cues {
        let new = self.fresh.hits(&y.novel);
        let old = self.old.hits(&y.old);
        [
            fraction(&new.sequences, None),
            fraction(&new.positions, None),
            fraction(&new.tasks, None),
            fraction(&old.sequences, Some(&self.anchor.sequences)),
            fraction(&old.tasks, Some(&self.anchor.tasks)),
        ]
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Commitment {
    pub alternatives: Vec<View>,
    pub decision: Decision,
    pub proposal: Option<Proposal>,
    pub policy: Policy,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Consequence {
    pub alternatives: Vec<Cues>,
    pub effect: Effect,
    pub chosen: usize,
    pub hindsight: bool,
}
impl Journal {
    pub fn commit(
        &self,
        policy: Policy,
        proposal: Option<Proposal>,
        branches: &[[Probe; 3]],
        labels: &Feedback,
    ) -> Commitment {
        assert_eq!(policy.forks(), proposal.is_some());
        assert_eq!(branches.len(), 1 + usize::from(policy.forks()));
        let alternatives = branches
            .iter()
            .map(|b| b.each_ref().map(|p| labels.mark(p)))
            .collect::<Vec<_>>();
        let v = std::array::from_fn(|i| delta(alternatives.last().unwrap()[i], alternatives[0][i]));
        let decision = self.decide(v, policy, proposal.as_ref().is_some_and(|p| p.coin));
        Commitment {
            alternatives,
            decision,
            proposal,
            policy,
        }
    }
    pub fn finish(&mut self, c: Commitment, forecasts: &[Probe], labels: &Feedback) -> Consequence {
        let alternatives = forecasts.iter().map(|p| labels.mark(p)).collect::<Vec<_>>();
        assert_eq!(alternatives.len(), c.alternatives.len());
        let effect = delta(
            outcome(*alternatives.last().unwrap()),
            outcome(alternatives[0]),
        );
        let hindsight = sum(effect) > 0.;
        let mut d = c.decision;
        // The explicitly privileged control alone may see its current outcome.
        if c.policy == Policy::Hindsight {
            d.change = hindsight
        }
        let chosen = d.change as usize;
        if c.policy.forks() {
            self.remember(&d, effect, c.policy)
        }
        Consequence {
            alternatives,
            effect,
            chosen,
            hindsight,
        }
    }
}
