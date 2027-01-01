//! Feedback-only neural architecture learning. The learner cannot read a
//! world name, a case family, a canonical alphabet or a test target.
#[cfg(feature = "anchor")]
use crate::lm::{port_cell::Z, reference_projection as reference};
pub mod cores;
pub mod joint;
pub mod joint_refine;
pub use cores::{Encoder, Family};
pub mod network;
pub mod policy;
pub mod search;
use crate::{
    lm::{
        GeneralCraLm,
        port_cell::{self as signal, V},
        working::WorkingMode,
    },
    train::{
        TrainConfig, Trainer,
        roles::{Transition, induce},
    },
};
use network::{Codes, Graph, Shape};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub const W: usize = 16;
pub const CAP: usize = 8478;
pub type Pair = [u8; 2];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Query {
    pub context: u8,
    pub frames: Vec<Pair>,
}
impl Query {
    pub fn parse(raw: &[u8]) -> Vec<Self> {
        let mut p = raw;
        let mut r = vec![];
        while !p.is_empty() {
            let n = p[0] as usize;
            assert!((1..=64).contains(&n) && p[1] < 2);
            assert!(p[2..2 + 2 * n].iter().all(|v| *v < 10));
            r.push(Self {
                context: p[1],
                frames: p[2..2 + 2 * n].as_chunks::<2>().0.to_vec(),
            });
            p = &p[2 + 2 * n..]
        }
        r
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Episode {
    pub query: Query,
    pub observed: Vec<u8>,
}
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Evidence {
    pub immediate: Vec<Transition>,
    pub history: Vec<Transition>,
    pub conflicts: usize,
    pub incomplete: [usize; 2],
    pub available: usize,
}
impl Evidence {
    pub fn from(rows: &[Episode]) -> Self {
        // No membership test against the hidden split. Only co-occurring events.
        let mut raw = BTreeMap::<_, std::collections::BTreeSet<_>>::new();
        for e in rows {
            assert_eq!(e.query.frames.len(), e.observed.len());
            for (&[a, b], &v) in e.query.frames.iter().zip(&e.observed) {
                raw.entry([e.query.context, a, b]).or_default().insert(v);
            }
        }
        let conflicts = raw.values().filter(|s| s.len() > 1).count();
        let mut immediate = vec![];
        for (&[c, a, b], answers) in &raw {
            for &y in answers {
                immediate.push([c, a, b, 0, y, 0]);
            }
        }
        let (history, incomplete) = induce(
            rows.iter()
                .map(|e| (e.query.context, &e.query.frames[..], &e.observed[..])),
        );
        Self {
            immediate,
            history,
            conflicts,
            incomplete,
            available: raw.len(),
        }
    }
    pub fn rows(&self, spec: Option<Shape>) -> &[Transition] {
        if spec.is_none_or(|p| p.memory) {
            &self.history
        } else {
            &self.immediate
        }
    }
}
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Intervention {
    #[default]
    Original,
    NoLink,
    Reset,
    DropLeft,
    DropRight,
    NoInternal,
    Shuffle,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Read {
    #[cfg(feature = "anchor")]
    Reference([reference::Readout; Z]),
    Network(Graph, Codes),
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Deploy {
    pub routing_key: u64,
    pub family: Family,
    pub base: BTreeMap<String, Vec<f64>>,
    pub read: Read,
}
impl Read {
    pub fn graph(&self) -> Option<&Graph> {
        match self {
            #[cfg(feature = "anchor")]
            Self::Reference(_) => None,
            Self::Network(g, _) => Some(g),
        }
    }
    pub fn graph_mut(&mut self) -> Option<&mut Graph> {
        match self {
            #[cfg(feature = "anchor")]
            Self::Reference(_) => None,
            Self::Network(g, _) => Some(g),
        }
    }
}
impl Deploy {
    pub fn scalars(&self) -> usize {
        self.base.values().map(Vec::len).sum::<usize>()
            + match &self.read {
                Read::Network(g, c) => g.params.len() + c.scalars(),
                #[cfg(feature = "anchor")]
                Read::Reference(a) => a.iter().map(|v| v.params()).sum(),
            }
    }
    pub fn signals(&self) -> Vec<f64> {
        let mut core = Encoder::new(self.family, self.routing_key);
        core.import(&self.base);
        core.signals()
    }
    pub fn blind(&self) -> bool {
        matches!(&self.read,Read::Network(g,_) if !g.spec.memory)
    }
    pub fn predict(&self, tokens: &[f64], q: &Query, probe: Intervention) -> (Vec<Pair>, f64) {
        if let Some(g) = self.read.graph()
            && g.spec.continuous
        {
            return (g.unroll(tokens, q, probe), 0.);
        }
        let mut prior = 0;
        let mut min = 1.0f64;
        let mut steps = Vec::with_capacity(q.frames.len());
        for &[a, b] in &q.frames {
            let c = q.context;
            if probe == Intervention::Reset {
                prior = 0;
            }
            let input = [c, a, b, prior];
            let item = match &self.read {
                #[cfg(feature = "anchor")]
                Read::Reference(heads) => heads[c as usize].tick(tokens, input),
                Read::Network(graph, codes) => {
                    let remove = match probe {
                        Intervention::DropLeft => 1,
                        Intervention::DropRight => 2,
                        Intervention::NoInternal => 3,
                        _ => 0,
                    };
                    let (p, s) =
                        graph.tick(codes, tokens, input, probe == Intervention::NoLink, remove);
                    min = min.min(s);
                    p
                }
            };
            prior = item[1];
            steps.push(item)
        }
        (steps, min)
    }
    pub fn shuffled(&self, seed: u64) -> Self {
        let mut m = self.clone();
        if let Some(g) = m.read.graph_mut() {
            let mut rng = crate::rng::SplitMix64::new(seed);
            for (_, _, _, layers) in g.layout() {
                for op in layers {
                    for j in 0..op.m {
                        let b = op.start + j * (op.n + 1) + 1;
                        for t in (1..op.n).rev() {
                            let k = rng.next_u64() as usize % (t + 1);
                            g.params.swap(b + k, b + t)
                        }
                    }
                }
            }
        }
        m
    }
}
fn fresh(seed: u64) -> Trainer {
    Trainer::new(
        GeneralCraLm::fresh(V, W, 5, seed).unwrap(),
        TrainConfig {
            lr: 0.003,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.,
            max_grad_norm: 1.,
        },
    )
    .unwrap()
}
pub struct Plastic {
    pub base: Encoder,
    pub graph: Option<Graph>,
    pub first: Vec<f64>,
    pub second: Vec<f64>,
    pub age: usize,
    pub lock_unit: bool,
}
impl Plastic {
    pub fn new(family: Family, seed: u64, graph: Option<Graph>) -> Self {
        let mut graph = graph;
        // A supplied, learned (or explicitly ablated) graph owns its active
        // message routes. Use the family default only for a blank circuit.
        if let Some(g) = graph.as_mut()
            && matches!(g.residual, network::Residual::Off)
        {
            g.residual = family.residual(seed);
        }
        let n = graph.as_ref().map_or(0, |g| g.params.len());
        Self {
            base: Encoder::new(family, seed),
            graph,
            first: vec![0.; n],
            second: vec![0.; n],
            age: 0,
            lock_unit: false,
        }
    }
    pub fn shape(&self) -> Option<Shape> {
        self.graph.as_ref().map(|g| g.spec)
    }
    pub fn resume(base: &Deploy) -> Self {
        let mut m = Self::new(
            base.family,
            base.routing_key,
            match &base.read {
                #[cfg(feature = "anchor")]
                Read::Reference(_) => None,
                Read::Network(g, _) => Some(g.clone()),
            },
        );
        m.base.import(&base.base);
        m
    }
    pub fn calibrate(&self, table: &Evidence) -> (Deploy, Vec<f64>) {
        let w = self.base.signals();
        let rows = table.rows(self.shape());
        let read = if let Some(g) = &self.graph
            && g.spec.continuous
        {
            Read::Network(g.clone(), Codes::default())
        } else if let Some(g) = &self.graph {
            assert!(!rows.is_empty());
            Read::Network(g.clone(), g.calibrate(rows, &w))
        } else {
            #[cfg(not(feature = "anchor"))]
            panic!("a neural graph is required in this build");
            #[cfg(feature = "anchor")]
            Read::Reference(std::array::from_fn(|i| {
                reference::Readout::fit(&w, rows, i as u8)
            }))
        };
        let model = Deploy {
            routing_key: self.base.routing_key(),
            family: self.base.family(),
            base: self.base.weights(),
            read,
        };
        assert!(model.scalars() <= CAP);
        (model, w)
    }
    pub fn step(&mut self, table: &Evidence, lr: f64) -> f64 {
        let rows = table.rows(self.shape());
        assert!(!rows.is_empty());

        let mut grad = vec![];
        let graph = &self.graph;
        let result = self
            .base
            .update(lr, |w| {
                if let Some(g) = graph {
                    let (v, dw, dg) = g.objective(rows, w);
                    grad = dg;
                    (v, dw)
                } else {
                    #[cfg(not(feature = "anchor"))]
                    panic!("a neural graph is required in this build");
                    #[cfg(feature = "anchor")]
                    reference::scatter(w, rows)
                }
            })
            .unwrap();
        self.apply_graph(lr, grad);
        result
    }
    pub fn step_raw(&mut self, seq: &[Episode], lr: f64) -> f64 {
        let g = self.graph.as_ref().unwrap();
        let mut update = vec![];
        let loss = self
            .base
            .update(lr, |w| {
                let (v, dw, du) = g.bptt(seq, w);
                update = du;
                (v, dw)
            })
            .unwrap();
        self.apply_graph(lr, update);
        loss
    }
    fn apply_graph(&mut self, lr: f64, mut grad: Vec<f64>) {
        self.age += 1;
        if let Some(g) = &mut self.graph {
            if self.lock_unit {
                for i in g.hidden_indices() {
                    grad[i] = 0.;
                }
            }
            let n = f64::sqrt(grad.iter().map(|h| h * h).sum()).max(1.);
            let r1 = 1. - 0.9f64.powi(self.age as i32);
            let r2 = 1. - 0.95f64.powi(self.age as i32);
            for (i, z) in grad.into_iter().enumerate() {
                let x = z / n;
                self.first[i] = 0.9 * self.first[i] + 0.1 * x;
                self.second[i] = 0.95 * self.second[i] + 0.05 * x * x;
                g.params[i] -=
                    (lr * 2.5) * (self.first[i] / r1) / ((self.second[i] / r2).sqrt() + 1e-8);
            }
        }
    }
}

pub fn rate(_age: usize) -> f64 {
    0.003
}

impl Deploy {
    pub fn reset_kernel(&self, initial: u64) -> Self {
        let mut m = self.clone();
        if let Some(g) = m.read.graph_mut() {
            let original = Graph::new(g.spec, initial ^ 99435);
            g.insert(&original.unit());
        }
        m
    }
    pub fn reset_encoder(&self, initial: u64) -> Self {
        let mut m = self.clone();
        m.base = Encoder::new(self.family, initial).weights();
        m
    }
}
pub mod evolution;

pub mod horizon;
