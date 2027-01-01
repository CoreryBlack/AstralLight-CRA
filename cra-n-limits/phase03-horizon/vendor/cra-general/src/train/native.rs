//! Joint N learner. Only feedback calls may probe the environment. Predictions
//! and updates use one pre-feedback forward pass, including the same graph.
use super::{TrainConfig, Trainer, validate_lr};
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    reversible::fold::{
        Fold, Reader,
        circuit::{
            Circuit,
            flux::Flux,
            morph::{
                Graph, Morph,
                novelty::{Acquired, Archive, Mode},
                weave::relay::Arm,
            },
        },
    },
    rng::SplitMix64,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::Cursor;

pub mod messages;
pub mod discover;
const POSITION: &str = "position_embedding.weight";
const BANK: usize = 32 + 16 + 6;
fn invalid() -> Error {
    Error::Value("invalid native N state or episode".into())
}
pub(crate) struct Plan {
    pub inputs: Vec<Vec<u32>>,
    pub nodes: Vec<(usize, usize, usize)>,
    pub root: usize,
}
#[derive(Default, Clone, Serialize, Deserialize)]
struct State {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fusion: Option<messages::Binding>,
    archive: Archive,
    task: Option<Acquired>,
    seed: u64,
}
pub struct NativeCra {
    trainer: Trainer,
    state: State,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Path {
    Raw,
    Feature,
    Topology,
    Full,
}
pub struct Feedback<'a> {
    pub labels: &'a [i64],
    // Optional real scalar feedback for the same rows, plus an active laboratory.
    pub experiment: Option<Experiment<'a>>,
    pub lr: f64,
}
pub struct Experiment<'a> {
    pub outcomes: &'a [f64],
    pub query: &'a mut dyn FnMut(&[f64]) -> f64,
    pub queries: usize,
    pub fuel: usize,
}
#[derive(Default, Debug, Serialize)]
pub struct Change {
    pub calls: usize,
    pub work: usize,
    pub failed: bool,
    pub replaced: bool,
    pub methods: usize,
    pub nodes: usize,
    pub loss: Option<f64>,
    pub grad_norm: Option<f64>,
}
pub struct Output<const K: usize> {
    pub logits: Vec<f64>,
    pub features: Vec<[u32; K]>,
    pub change: Change,
}
impl NativeCra {
    /// N uses single-token events. Store the inherited four primitive maps and
    /// search coefficients in otherwise unused position rows, never extra tensors.
    pub fn new(
        mut model: GeneralCraLm,
        config: TrainConfig,
        fold: &Fold,
        parent: &GeneralCraLm,
        seed: u64,
    ) -> Result<Self> {
        let (morph, base) = Morph::unpack(fold, parent)?;
        let reader = fold.compile(&base)?;
        let w = model.config().width;
        if model.config().vocab_size < 4
            || model.config().max_tokens.saturating_sub(1) * w < BANK
            || config.weight_decay != 0.
        {
            return Err(invalid());
        }
        let dst = &mut model
            .weights_mut()
            .tensor_mut(POSITION)
            .ok_or_else(invalid)?
            .data_mut()[w..w + BANK];
        dst[..32].copy_from_slice(&reader.primitive_bank());
        dst[32..48].copy_from_slice(&morph.old.w);
        dst[48..].copy_from_slice(&morph.w);
        Ok(Self {
            trainer: Trainer::new(model, config)?,
            state: State {
                seed,
                ..Default::default()
            },
        })
    }
    pub fn model(&self) -> &GeneralCraLm {
        self.trainer.model()
    }
    pub fn methods(&self) -> usize {
        self.state.archive.len()
    }
    pub fn nodes(&self) -> usize {
        self.state.task.as_ref().map_or(0, Acquired::nodes)
    }
    pub fn begin_task(&mut self) {
        self.state.task = None
    }
    fn components(&self) -> Result<(Reader, Morph)> {
        let w = self.model().config().width;
        let packed;
        let bank = if let Some(binding) = &self.state.fusion {
            packed = binding.values(self.model())?;
            &packed[..BANK]
        } else {
            self.model()
                .weights()
                .tensor(POSITION)
                .ok_or_else(invalid)?
                .data()
                .get(w..w + BANK)
                .ok_or_else(invalid)?
        };
        let mut old = Flux::new(Circuit::new());
        old.w.copy_from_slice(&bank[32..48]);
        Ok((
            Reader::from_primitive_bank(&bank[..32]),
            Morph {
                old,
                w: bank[48..].try_into().unwrap(),
            },
        ))
    }
    pub fn challenge(
        &self,
        x: &[f64],
        answer: f64,
        query: impl FnMut(&[f64]) -> f64,
    ) -> Option<bool> {
        let (reader, _) = self.components().ok()?;
        self.state
            .task
            .as_ref()?
            .challenge(&self.state.archive, &reader, x, answer, query)
    }
    pub fn structure_bytes(&self) -> usize {
        serde_json::to_vec(&self.state).unwrap().len()
    }
    pub fn snapshot(&self) -> Result<Vec<u8>> {
        let meta = serde_json::to_vec(&self.state).map_err(|_| invalid())?;
        let mut bytes = b"CRAN0001".to_vec();
        bytes.extend((meta.len() as u64).to_le_bytes());
        bytes.extend(meta);
        crate::checkpoint::write_to(&self.trainer, &mut bytes)?;
        bytes.extend(Sha256::digest(&bytes));
        Ok(bytes)
    }
    pub fn restore(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 48 || &bytes[..8] != b"CRAN0001" {
            return Err(invalid());
        }
        let (body, hash) = bytes.split_at(bytes.len() - 32);
        if &Sha256::digest(body)[..] != hash {
            return Err(invalid());
        }
        let n = usize::try_from(u64::from_le_bytes(body[8..16].try_into().unwrap()))
            .map_err(|_| invalid())?;
        if n > body.len() - 16 {
            return Err(invalid());
        }
        let (meta, weights) = body[16..].split_at(n);
        let state = serde_json::from_slice(meta).map_err(|_| invalid())?;
        let trainer =
            crate::checkpoint::decode_reader(&mut Cursor::new(weights), weights.len() as u64)?;
        let result = Self { trainer, state };
        result.components()?;
        Ok(result)
    }
    /// encode maps a scalar observation to the public input vocabulary. A
    /// separate null event is used before acquisition or for ablation.
    /// The answer is always computed before observing this call's feedback.
    /// With None, no query or parameter or structure write is possible.
    /// With labels alone only neural learning is possible. Supply a bounded
    /// experiment as well to update both stores in one transition.
    pub fn step<const K: usize>(
        &mut self,
        rows: &[Vec<f64>],
        encode: impl Fn(f64) -> u32,
        emit: impl Fn(f64) -> [u32; K],
        null: u32,
        feedback: Option<Feedback<'_>>,
    ) -> Result<Output<K>> {
        self.step_controlled(rows, encode, emit, null, Path::Full, feedback)
    }

    /// Experimental interventions. Normal callers should use step.
    pub fn step_controlled<const K: usize>(
        &mut self,
        rows: &[Vec<f64>],
        encode: impl Fn(f64) -> u32,
        emit: impl Fn(f64) -> [u32; K],
        null: u32,
        path: Path,
        feedback: Option<Feedback<'_>>,
    ) -> Result<Output<K>> {
        if self.state.fusion.is_some() {
            if path != Path::Full {
                return Err(invalid());
            }
            return self.message_step(rows, encode, null, feedback, messages::Route::Learned);
        }
        let b = rows.len();
        let d = rows.first().ok_or_else(invalid)?.len();
        let v = self.model().config().vocab_size;
        if K == 0
            || !(2..=256).contains(&d)
            || null as usize >= v
            || rows
                .iter()
                .any(|x| x.len() != d || x.iter().any(|z| !z.is_finite()))
        {
            return Err(invalid());
        }
        let (reader, morph) = self.components()?;
        let mut steps: Vec<Vec<u32>> = (0..d)
            .map(|i| rows.iter().map(|x| encode(x[i])).collect())
            .collect();
        let task = self
            .state
            .task
            .as_ref()
            .filter(|g| path != Path::Raw && g.arity() == d);
        let mut plan = None;
        if let Some(g) = task {
            let (width, nodes, root, reference) = g.plan();
            if width != d + 2
                || root >= width + nodes.len()
                || nodes
                    .iter()
                    .enumerate()
                    .any(|(i, &(k, l, r))| k >= 4 || l >= width + i || r >= width + i)
            {
                return Err(invalid());
            }
            if matches!(path, Path::Full | Path::Topology) {
                let mut inputs = steps.clone();
                inputs.push(vec![encode(1.); b]);
                inputs.push(vec![encode(reference); b]);
                if inputs.iter().flatten().any(|&i| i as usize >= v) {
                    return Err(invalid());
                }
                plan = Some(Plan {
                    inputs,
                    nodes,
                    root,
                });
            }
        }
        let features: Vec<[u32; K]> = rows
            .iter()
            .map(|x| {
                task.filter(|_| path != Path::Topology)
                    .and_then(|g| g.predict(&reader, x))
                    .map_or([null; K], &emit)
            })
            .collect();
        for i in 0..K {
            steps.push(if path == Path::Topology {
                vec![null; b]
            } else {
                features.iter().map(|r| r[i]).collect()
            });
        }
        let batch = EventBatch {
            events: TokenBatch::from_i64(vec![v, 1], (0..v as i64).collect(), None)?,
            steps,
        };
        let forward = self.model().scan(
            &batch,
            ReadMode::Full,
            WorkingMode::Adaptive,
            None,
            plan.as_ref(),
        )?;
        let logits = forward.logits().data().to_vec();
        let mut change = Change::default();
        if let Some(f) = feedback {
            validate_lr(f.lr)?;
            if f.labels.len() != b || f.labels.iter().any(|&y| y < 0 || y as usize >= v) {
                return Err(invalid());
            }
            let (loss, grad) = forward.backward(f.labels)?;
            let mut pending = self.state.clone();
            if let Some(e) = f.experiment {
                pending.observe(&reader, &morph, rows, e, &mut change)?;
            }
            let t = &mut self.trainer;
            let stats = t
                .optimizer
                .step_linked(f.lr, &grad, t.model.weights_mut())?;
            self.state = pending;
            change.grad_norm = Some(stats.grad_norm);
            change.loss = Some(loss);
        }
        change.methods = self.methods();
        change.nodes = self.nodes();
        Ok(Output {
            logits,
            features,
            change,
        })
    }
}
impl State {
    fn observe(
        &mut self,
        net: &Reader,
        morph: &Morph,
        rows: &[Vec<f64>],
        e: Experiment<'_>,
        log: &mut Change,
    ) -> Result<()> {
        if e.outcomes.len() != rows.len() || e.outcomes.iter().any(|y| !y.is_finite()) {
            return Err(invalid());
        }
        let feedback: Vec<_> = rows
            .iter()
            .cloned()
            .zip(e.outcomes.iter().copied())
            .collect();
        if let Some(g) = &self.task {
            if feedback.iter().all(|(x, y)| g.predict(net, x) == Some(*y)) {
                return Ok(());
            }
            self.task = None;
            log.replaced = true;
        }
        if e.queries == 0 || e.fuel == 0 {
            return Ok(());
        }
        let mut rng = SplitMix64::new(self.seed);
        let mut left = e.queries;
        let mut denied = false;
        let mut act = |x: &[f64]| {
            if left == 0 {
                denied = true;
                return f64::NAN;
            }
            left -= 1;
            let y = (e.query)(x);
            if !y.is_finite() {
                denied = true
            }
            y
        };
        let mut paths = [Graph::default(), Graph::default()];
        let mut trace = vec![];
        for (i, path) in paths.iter_mut().enumerate() {
            for (x, y) in feedback.iter().take(4) {
                let mut probe = |q: &[f64]| {
                    if trace.len() < 1024 {
                        trace.push(q.to_vec())
                    }
                    act(q)
                };
                // Reserve exploration capacity for induction and subsequent reuse.
                let remaining = (e.fuel - log.work).min(8192);
                if remaining == 0 {
                    break;
                }
                let work = if i == 0 {
                    morph
                        .plastic(net, path, &mut rng, x, *y, &mut probe, remaining)?
                        .1
                        .work
                } else {
                    morph
                        .relay(
                            net,
                            path,
                            &mut rng,
                            x,
                            *y,
                            &mut probe,
                            Arm::Adaptive,
                            remaining,
                        )?
                        .1
                        .log
                        .work
                };
                if work > remaining {
                    return Err(invalid());
                }
                log.work += work;
            }
        }
        let mut archive = self.archive.clone();
        if let Some(m) = archive.after_failure(
            net,
            &[&paths[0], &paths[1]],
            &feedback,
            &trace,
            &mut rng,
            &mut act,
            (e.fuel - log.work).min(98304),
            false,
        ) {
            log.failed = true;
            log.work += m.work;
        }
        let (candidate, m) = archive.acquire(
            net,
            rows[0].len(),
            &mut rng,
            &mut act,
            Mode::Learned,
            e.fuel - log.work,
        );
        log.work += m.work;
        log.calls = e.queries - left;
        if !denied {
            self.seed = rng.next_u64();
            self.archive = archive;
            self.task =
                candidate.filter(|g| feedback.iter().all(|(x, y)| g.predict(net, x) == Some(*y)));
        }
        Ok(())
    }
}

pub mod ucb;
pub mod sequence;
