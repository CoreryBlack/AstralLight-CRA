//! Outcome-only sequence interface for N. No access to the generator.
//! Proposals inspect a training-only bounded episodic store. Scoring uses
//! neural logits exclusively, with no postprocessing or answer enumeration.
use super::*;
use crate::lm::relation::DeltaTrace;
use serde_json::{Value, json};
use std::collections::BTreeMap;
mod induce;
use induce::{Fact, Machine, Ports, key};
const Q: usize = 8;
const Y: usize = 4;
const V: usize = 15;
const EMPTY: u8 = 255;
#[derive(Clone, Copy, PartialEq)]
pub enum ModeX {
    Full,
    Reset,
    Shuffle,
    NoGraph,
    NoRead,
    NoN,
}
#[derive(Clone, Copy)]
struct Route {
    ports: Ports,
    value: u8,
    state: u16,
}
#[derive(Default, Serialize, Deserialize)]
struct Stats {
    calls: usize,
    miss: usize,
    work: usize,
    episodes: usize,
    opens: usize,
    proposals: usize,
    approved: usize,
    revoked: usize,
    evolved: usize,
    peak_units: usize,
    peak_edges: usize,
    transfers: usize,
    rls: usize,
    reprojected: usize,
    graphs: usize,
    reads: usize,
    pair_reads: usize,
    plans: usize,
    denied: usize,
}
#[derive(Serialize, Deserialize)]
struct Domain {
    addresses: Vec<Ports>,
    prior: Vec<Option<Acquired>>,
    graph: Machine,
}
#[derive(Serialize, Deserialize)]
pub struct SequenceMemory {
    active: bool,
    seed: u64,
    step: usize,
    control: Option<usize>,
    contacts: Vec<([u8; 2], u8)>,
    traces: Vec<DeltaTrace>,
    // This map is never read by dispatch or predict. It can be stripped.
    evidence: BTreeMap<[u8; Q], [u8; Y]>,
    domains: BTreeMap<u8, Domain>,
    stats: Stats,
}
pub struct SequenceN {
    n: NativeCra,
    m: SequenceMemory,
}
impl SequenceN {
    pub fn new(
        model: GeneralCraLm,
        c: TrainConfig,
        seed: u64,
        active: bool,
        inherited: Option<(&Fold, &GeneralCraLm, Archive)>,
    ) -> Result<Self> {
        if model.config().vocab_size != V
            || model.config().width != 32
            || model.config().max_tokens != 12
        {
            return Err(invalid());
        }
        let n = if let Some((f, source, archive)) = inherited {
            let mut n = NativeCra::new(model, c, f, source, seed)?;
            n.ucb_archive(archive);
            n
        } else {
            let mut model = model;
            // Random reader, valid categorical search settings and empty archive.
            // A cold start never receives the learned primitive coefficients.
            let mut rng = SplitMix64::new(seed);
            let p = &mut model
                .weights_mut()
                .tensor_mut(POSITION)
                .ok_or_else(invalid)?
                .data_mut()[32..32 + BANK];
            p[32] = 1.;
            for (j, n) in [4, 4, 3, 12, 3, 4, 2, 2].into_iter().enumerate() {
                p[40 + j] = (rng.next_u64() % n) as f64;
            }
            NativeCra {
                trainer: Trainer::new(model, c)?,
                state: State {
                    seed,
                    ..Default::default()
                },
            }
        };
        Ok(Self {
            n,
            m: SequenceMemory {
                active,
                seed,
                step: 0,
                control: None,
                contacts: vec![],
                traces: (0..Y)
                    .map(|j| DeltaTrace::new(32, 2 + j))
                    .collect::<Result<_>>()?,
                evidence: BTreeMap::new(),
                domains: BTreeMap::new(),
                stats: Stats::default(),
            },
        })
    }
    pub fn export(&self) -> Result<(Vec<u8>, &SequenceMemory)> {
        Ok((self.n.snapshot()?, &self.m))
    }
    pub fn reload(b: &[u8], m: SequenceMemory) -> Result<Self> {
        Ok(Self {
            n: NativeCra::restore(b)?,
            m,
        })
    }
    pub fn strip(&mut self) {
        self.m.evidence.clear();
        self.m.traces.clear();
        self.m.contacts.clear()
    }
    pub fn info(&self) -> Value {
        let mut groups = vec![];
        for (k, v) in &self.m.domains {
            groups.push(json!({"context":k,"ports":v.addresses,"acquired":v.prior.iter().map(|r|r.as_ref().map(Acquired::nodes)).collect::<Vec<_>>(),"machine":v.graph.describe()}))
        }
        json!({"params":self.n.model().weights().iter().map(|(_,v)|v.numel()).sum::<usize>(),"context_port":self.m.control,"groups":groups,"evidence":self.m.evidence.len(),"methods":self.n.methods(),"archived_nodes":self.n.state.archive.stored_nodes(),"stats":self.m.stats,"active":self.m.active})
    }
    // Compress the candidate question space by learning a low-cardinality context
    // and alternative pairs of input addresses. The split depends only on inputs.
    fn rebuild(&mut self) -> Result<()> {
        let all: Vec<Fact> = self.m.evidence.iter().map(|(&a, &b)| (a, b)).collect();
        let Some(port) = induce::group(&all) else {
            return Ok(());
        };
        if self.m.control != Some(port) {
            self.m.domains.clear();
            self.m.control = Some(port)
        }
        let mut groups: BTreeMap<u8, (Vec<Fact>, Vec<Fact>)> = BTreeMap::new();
        for (x, y) in all {
            let id = x.iter().fold(self.m.seed, |k, v| {
                k.wrapping_mul(0x100000001b3) ^ (*v as u64)
            });
            let mut h = SplitMix64::new(id);
            let (train, check) = groups.entry(x[port]).or_default();
            if h.next_u64() % 5 == 0 {
                check.push((x, y))
            } else {
                train.push((x, y))
            }
        }
        for (k, (fit, check)) in groups {
            if fit.len() < 32 || check.len() < 8 {
                continue;
            }
            let a = induce::sources(&fit, false);
            let graph = if self.m.active {
                Machine::fit(&fit, &check, &mut self.m.stats.graphs)
            } else {
                Machine::default()
            };
            let old = self.m.domains.remove(&k);
            let mut prior = vec![None; Y];
            let reader = self.n.components()?.0;
            for t in 0..Y {
                if let Some(g) = old.as_ref().and_then(|o| o.prior[t].as_ref()) {
                    let consistent = fit.iter().chain(&check).all(|(x, y)| {
                        g.predict(&reader, &key(x, a[t]).map(f64::from)) == Some(y[t] as f64)
                    });
                    if consistent {
                        prior[t] = Some(g.clone())
                    } else {
                        self.m.stats.revoked += 1
                    }
                }
            }
            self.m.domains.insert(
                k,
                Domain {
                    addresses: a,
                    prior,
                    graph,
                },
            );
        }
        Ok(())
    }
    // Re-encode actual token traces at the current revision. Never attach an
    // old activation to newly updated parameters. Candidate selection uses the
    // real post-observation ranking. No validation or test row enters here.
    fn explore(&mut self, t: usize) -> Result<()> {
        if self.m.domains.is_empty() {
            return Ok(());
        }
        let port = self.m.control.unwrap();
        let mut rng = SplitMix64::new(self.m.seed ^ self.m.step as u64);
        let mut challenge = None;
        let mut max = -1.;
        let mut examples = vec![];
        for &(ids, label) in &self.m.contacts {
            let batch = TokenBatch::from_i64(vec![1, 2], ids.map(i64::from).to_vec(), None)?;
            let receipt = self.n.model().forward(&batch)?;
            self.n.trainer.model.observe(receipt, label as i64)?;
            self.m.stats.reprojected += 1;
        }
        self.m.contacts.clear();
        for (&ctx, d) in &self.m.domains {
            let p = d.addresses[t];
            let pool: Vec<_> = self
                .m
                .evidence
                .iter()
                .filter(|(x, _)| x[port] == ctx)
                .collect();
            if pool.is_empty() {
                continue;
            }
            for _ in 0..3 {
                let (x, y) = pool[rng.next_u64() as usize % pool.len()];
                let ids = key(x, p);
                let batch = TokenBatch::from_i64(vec![1, 2], ids.map(i64::from).to_vec(), None)?;
                examples.push((ctx, batch, y[t]));
                self.m.contacts.push((ids, y[t]));
            }
        }
        for (ctx, b, y) in examples {
            let f = self.n.model().forward(&b)?;
            let z = &f.logits().data()[V..];
            let surprise = z.iter().copied().fold(f64::NEG_INFINITY, f64::max) - z[y as usize];
            if surprise > max {
                max = surprise;
                challenge = Some(ctx)
            }
            self.n.trainer.model.observe(f, y as i64)?;
            self.m.stats.evolved += 1;
        }
        let evo = self.n.model().evolution();
        self.m.stats.peak_units = self.m.stats.peak_units.max(evo.units().len());
        self.m.stats.peak_edges = self.m.stats.peak_edges.max(evo.edges().count());
        let Some(ctx) = challenge else { return Ok(()) };
        let p = self.m.domains[&ctx].addresses[t];
        let mut keys = BTreeMap::new();
        let mut past = vec![];
        for (x, y) in &self.m.evidence {
            if x[port] != ctx {
                continue;
            }
            let v = key(x, p);
            past.push([v[0] as f64, v[1] as f64, y[t] as f64]);
            let slot = keys.entry(v).or_insert(y[t]);
            if *slot != y[t] {
                *slot = EMPTY
            }
        }
        if past.len() < 32 {
            return Ok(());
        }
        for j in (1..past.len()).rev() {
            past.swap(j, rng.next_u64() as usize % (j + 1))
        }
        let (reader, morph) = self.n.components()?;
        let mut missed = 0;
        let mut query = |x: &[f64]| {
            if x.len() == 2
                && x.iter()
                    .all(|&u| u >= 0. && u < V as f64 && u.fract() == 0.)
                && let Some(&y) = keys.get(&[x[0] as u8, x[1] as u8])
                && y != EMPTY
            {
                return y as f64;
            }
            missed += 1;
            f64::NAN
        };
        let mut log = Change::default();
        let xs: Vec<_> = past[..8].iter().map(|r| r[..2].to_vec()).collect();
        let ys: Vec<_> = past[..8].iter().map(|r| r[2]).collect();
        self.n.state.task = self.m.domains[&ctx].prior[t].clone();
        let e = Experiment {
            outcomes: &ys,
            query: &mut query,
            queries: 2048,
            fuel: 16384,
        };
        self.n.state.observe(&reader, &morph, &xs, e, &mut log)?;
        let stats = &mut self.m.stats;
        stats.episodes += 1;
        stats.calls += log.calls;
        stats.miss += missed;
        stats.work += log.work;
        stats.opens += usize::from(log.failed);
        let mut candidate = self.n.state.task.take();
        if candidate.is_none() {
            let saved: Vec<_> = self
                .m
                .domains
                .values()
                .flat_map(|v| v.prior.iter().flatten())
                .collect();
            let (g, log, used) = self
                .n
                .state
                .archive
                .pair_proposal(&reader, &past, &saved, 4096);
            candidate = g;
            stats.transfers += used.len();
            stats.work += log.work;
        }
        if let Some(g) = candidate {
            stats.proposals += 1;
            if past
                .iter()
                .all(|r| g.predict(&reader, &r[..2]) == Some(r[2]))
            {
                self.m.domains.get_mut(&ctx).unwrap().prior[t] = Some(g);
                stats.approved += 1;
            } else {
                stats.denied += 1
            }
        }
        Ok(())
    }
    // Both teacher-forced and greedy paths consume only prompt and prior tokens.
    // The selected pair controls existing neural PairValue inputs and an optional
    // categorical recall is an event, not a write to the output logits.
    fn forward(
        &self,
        x: &[([u8; Q], &[u8])],
        mode: ModeX,
    ) -> Result<(crate::lm::working::WorkingForward, Vec<[u8; 5]>)> {
        let b = x.len();
        let t = x.first().ok_or_else(invalid)?.1.len();
        if t >= Y
            || x.iter()
                .any(|(q, p)| p.len() != t || q.iter().chain(*p).any(|&v| v as usize >= V))
        {
            return Err(invalid());
        }
        let mut steps = vec![Vec::with_capacity(b); Q + t + 2];
        let mut bound = vec![Vec::with_capacity(b); 3];
        let mut audit = vec![];
        let net = self.n.components()?.0;
        for (q, prefix) in x {
            for (i, &v) in q.iter().chain(*prefix).enumerate() {
                steps[i].push(v as u32);
            }
            let fallback = q[Q - 1];
            let mut prior = None;
            let mut ports = None;
            let mut state = 0;
            let mut recalled = EMPTY;
            let mut hint = fallback;
            if mode != ModeX::NoN {
                let z = self.n.model().predict_relation(2 + t, &q.map(f64::from))?;
                if z.is_finite() && z >= 0. && z.round() < V as f64 {
                    hint = z.round() as u8
                }
            }
            if let Some(d) = self.m.control.and_then(|i| self.m.domains.get(&q[i])) {
                if mode != ModeX::NoN {
                    let p = d.addresses[t];
                    ports = Some(p);
                    if let Some(g) = &d.prior[t]
                        && let Some(v) = g.predict(&net, &key(q, p).map(f64::from))
                        && v.fract() == 0.
                        && v >= 0.
                        && v < V as f64
                    {
                        prior = Some(v as u8)
                    }
                }
                if mode != ModeX::NoGraph
                    && let Some(r) = d.graph.route(q, t, mode)
                {
                    ports = Some(r.ports);
                    state = r.state;
                    if mode != ModeX::NoRead {
                        recalled = r.value
                    }
                }
            }
            let [u, v] = ports.map(|p| key(q, p)).unwrap_or([fallback; 2]);
            for (i, id) in [u, v, (state as usize % V) as u8].into_iter().enumerate() {
                bound[i].push(id as u32)
            }
            let [l, r] = ports.map(|q| q.map(|v| v as u8)).unwrap_or([EMPTY; 2]);
            audit.push([l, r, u8::from(state != 0), recalled, prior.unwrap_or(EMPTY)]);
            steps[Q + t].push(hint as u32);
            steps[Q + t + 1].push(if recalled != EMPTY {
                recalled
            } else {
                prior.unwrap_or(fallback)
            } as u32);
        }
        let plan = Plan {
            inputs: bound,
            nodes: vec![(0, 0, 1), (1, 3, 2)],
            root: 4,
        };
        let data = EventBatch {
            events: TokenBatch::from_i64(vec![V, 1], (0..V as i64).collect(), None)?,
            steps,
        };
        let f = self.n.model().scan(
            &data,
            ReadMode::Full,
            WorkingMode::Adaptive,
            None,
            Some(&plan),
        )?;
        Ok((f, audit))
    }
    pub fn next(&self, q: [u8; Q], prefix: &[u8], mode: ModeX) -> Result<(u8, [u8; 5])> {
        let (f, log) = self.forward(&[(q, prefix)], mode)?;
        let z = f.logits().data();
        if !z.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        Ok((
            (0..V).max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap() as u8,
            log[0],
        ))
    }
    pub fn learn(&mut self, rows: &[Fact], t: usize, lr: f64) -> Result<()> {
        validate_lr(lr)?;
        if t >= Y || rows.is_empty() {
            return Err(invalid());
        }
        let inputs: Vec<_> = rows.iter().map(|(x, y)| (*x, &y[..t])).collect();
        let (f, z) = self.forward(&inputs, ModeX::Full)?;
        let labels: Vec<_> = rows.iter().map(|(_, y)| y[t] as i64).collect();
        let (_, grad) = f.backward(&labels)?;
        let trainer = &mut self.n.trainer;
        trainer
            .optimizer
            .step_linked(lr, &grad, trainer.model.weights_mut())?;
        for a in z {
            self.m.stats.reads += usize::from(a[3] != EMPTY);
            self.m.stats.pair_reads += usize::from(a[4] != EMPTY);
            self.m.stats.plans += usize::from(a[0] != EMPTY)
        }
        // Each continuous direction occupies an otherwise unused position row.
        // Subsample experience without looking at the answer or the domain.
        let (x, y) = rows[self.m.step % rows.len()];
        self.n.trainer.model.observe_relation(
            &mut self.m.traces[t],
            &x.map(f64::from),
            y[t] as f64,
        )?;
        self.m.stats.rls += 1;
        for &(x, y) in rows {
            if self.m.evidence.len() < 24576 {
                self.m.evidence.insert(x, y);
            }
        }
        self.m.step += 1;
        if self.m.step == 256 || self.m.step % 1024 == 0 {
            self.rebuild()?
        }
        if self.m.step % 256 == 0 {
            self.explore(t)?;
            // Working activation coordinates cannot outlive a parameter revision.
            // Only the selected graph/trace data survives, reprojected next time.
            self.n.trainer.model.weights_mut();
        }
        Ok(())
    }
}

pub mod distill;
