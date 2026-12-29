//! Experimental structured reads with shared parameters and differentiable
//! composition. A caller supplies records and the sequence of relation features.
//! Only the final answer is supervised. No intermediate labels or record indices
//! enter a read, and the bank is scoped to a single batch.

mod inference;
pub use inference::CompiledReader;

use crate::core::{build::build_last_query, incremental::build_target_state};
use crate::optim::{AdamW, AdamWConfig};
use crate::tape::Check::Full;
use crate::tape::ops_elementwise::{concat_last, scale, softmax};
use crate::tape::ops_index::{gather_last, gather_rows, permute, reshape};
use crate::tape::ops_linear::linear;
use crate::tape::ops_pair::matmul;
use crate::{CoreConfig, Error, Mask, NodeId, Result, Tape, Tensor, Weights, init_core, math};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadMode {
    /// Ordinary one-round CRA on [entity, relation, value] rows plus a query.
    Full,
    /// Single-slot position read with disjoint address and content inputs.
    /// No ordered pairs, write gate, or state payload.
    Position,
    /// As Position, with separate subspaces for state and relation addressing.
    Factored,
}

/// Dense, equally sized banks. V is the state/answer width and R the
/// relation feature width. Batch members never share facts.
#[derive(Debug, Clone)]
pub struct RelationBatch {
    /// [B,F,V+R] with state features followed by relation features.
    pub keys: Tensor,
    /// [B,F,V] in the same record order.
    pub values: Tensor,
    /// [B,V] initial query state.
    pub start: Tensor,
    /// One [B,R] per hop, in execution order.
    pub steps: Vec<Tensor>,
}

impl RelationBatch {
    fn validate(&self, v: usize, k: usize, limit: usize) -> Result<(usize, usize)> {
        let &[b, f, key] = self.keys.shape() else {
            return Err(Error::Shape("keys must be [B,F,V+R]".into()));
        };
        if b == 0
            || f == 0
            || f >= limit
            || key != k
            || self.values.shape() != [b, f, v]
            || self.start.shape() != [b, v]
            || self.steps.is_empty()
            || self.steps.iter().any(|x| x.shape() != [b, k - v])
        {
            return Err(Error::Shape(
                "invalid relation batch dimensions or empty path".into(),
            ));
        }
        if !self.keys.is_finite()
            || !self.values.is_finite()
            || !self.start.is_finite()
            || self.steps.iter().any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite("relation input".into()));
        }
        Ok((b, f))
    }
}

type Params = BTreeMap<String, NodeId>;

pub struct RelationReader {
    core: CoreConfig,
    states: usize,
    mode: ReadMode,
    weights: Weights,
}

struct Graph {
    tape: Tape,
    params: Params,
    logits: NodeId,
}

impl RelationReader {
    /// The core input width must be 2*states + R. The token limit includes
    /// one query. Position mode uses only the matching slices of init_core.
    pub fn new(core: CoreConfig, states: usize, mode: ReadMode, seed: u64) -> Result<Self> {
        core.validate()?;
        if core.is_dynamic() {
            return Err(Error::Config(
                "RelationReader expects the fixed-slot layout".into(),
            ));
        }
        if states < 2 || states > (core.input_width - 1) / 2 || core.max_tokens < 2 {
            return Err(Error::Config(
                "need at least two states, one relation feature and one fact".into(),
            ));
        }
        if mode != ReadMode::Full && core.slots != 1 {
            return Err(Error::Config("position reader requires one slot".into()));
        }
        if mode == ReadMode::Factored && core.width < 2 {
            return Err(Error::Config(
                "factored addressing requires width >= 2".into(),
            ));
        }
        let mut weights = init_core(&core, seed);
        if mode != ReadMode::Full {
            let key = core.input_width - states;
            let mut compact = BTreeMap::new();
            for (name, tensor) in weights.iter() {
                let mut part = match name.as_str() {
                    "slot_ids"
                    | "init_target.bias"
                    | "position_query_state.weight"
                    | "read_payload.weight" => tensor.clone(),
                    "init_target.weight"
                    | "position_query_x.weight"
                    | "address.weight"
                    | "content.weight" => {
                        let cols = if name == "content.weight" {
                            key..core.input_width
                        } else {
                            0..key
                        };
                        Tensor::from_vec(
                            vec![core.width, cols.len()],
                            tensor
                                .data()
                                .chunks_exact(core.input_width)
                                .flat_map(|row| row[cols.clone()].iter().copied())
                                .collect(),
                        )?
                    }
                    "output.weight" => Tensor::from_vec(
                        vec![states, core.width],
                        tensor.data()[key * core.width..].to_vec(),
                    )?,
                    _ => continue,
                };
                if mode == ReadMode::Factored {
                    restrict_address(name, core.width, states, part.data_mut());
                }
                compact.insert(name.clone(), part);
            }
            weights = Weights::from_tensors(compact);
        }
        Ok(Self {
            core,
            states,
            mode,
            weights,
        })
    }

    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// Raw final scores [B,V]. The output is independent of any training targets.
    pub fn logits(&self, batch: &RelationBatch) -> Result<Tensor> {
        let graph = self.graph(batch)?;
        Ok(graph.tape.node_value(graph.logits).clone())
    }

    pub fn trainer(self, config: AdamWConfig) -> Result<RelationTrainer> {
        let optimizer = AdamW::new_linked(config, &self.weights)?;
        Ok(RelationTrainer {
            reader: self,
            optimizer,
        })
    }

    fn graph(&self, batch: &RelationBatch) -> Result<Graph> {
        let v = self.states;
        let d = self.core.input_width;
        let w = self.core.width;
        let k = d - v;
        let (b, f) = batch.validate(v, k, self.core.max_tokens)?;
        let mut tape = Tape::new();
        let mut params = Params::new();
        for name in self.weights.names() {
            let value = self.weights.shared_tensor(name).expect("reader parameter");
            params.insert(name.clone(), tape.leaf_shared(name, &Full, value)?);
        }
        let keys = tape.constant(vec![b * f, k], batch.keys.data().to_vec())?;
        let values = tape.constant(vec![b * f, v], batch.values.data().to_vec())?;
        let mut state = tape.constant(vec![b, v], batch.start.data().to_vec())?;
        let bank = match self.mode {
            ReadMode::Full => {
                let rows = concat_last(&mut tape, "records", &Full, keys, values)?;
                let rows = reshape(&mut tape, "banks", &Full, rows, vec![b, f * d])?;
                let valid = Mask::new(vec![b, f + 1], vec![true; b * (f + 1)])?;
                let last = (1..=b)
                    .map(|i| {
                        u32::try_from(i * (f + 1) - 1)
                            .map_err(|_| Error::Overflow("query index".into()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let columns = (k..d)
                    .map(|i| u32::try_from(i).map_err(|_| Error::Overflow("output index".into())))
                    .collect::<Result<Vec<_>>>()?
                    .repeat(b);
                Bank::Full {
                    rows,
                    valid,
                    last,
                    columns,
                }
            }
            ReadMode::Position | ReadMode::Factored => {
                // Project once on this tape. Every hop contributes to the same leaves.
                let a = linear(
                    &mut tape,
                    "address",
                    &Full,
                    keys,
                    params["address.weight"],
                    None,
                )?;
                let c = linear(
                    &mut tape,
                    "content",
                    &Full,
                    values,
                    params["content.weight"],
                    None,
                )?;
                let a = reshape(&mut tape, "addresses", &Full, a, vec![b, f, w])?;
                let addresses = permute(&mut tape, "address transpose", &Full, a, vec![0, 2, 1])?;
                let content = reshape(&mut tape, "contents", &Full, c, vec![b, f, w])?;
                Bank::Position { addresses, content }
            }
        };
        for (hop, step) in batch.steps.iter().enumerate() {
            if hop > 0 {
                state = softmax(&mut tape, "predicted state", &Full, state)?;
            }
            let relation = tape.constant(vec![b, k - v], step.data().to_vec())?;
            let query = concat_last(&mut tape, "query", &Full, state, relation)?;
            state = match &bank {
                Bank::Full {
                    rows,
                    valid,
                    last,
                    columns,
                } => {
                    let blank = tape.constant(vec![b, v], vec![0.; b * v])?;
                    let target = concat_last(&mut tape, "target", &Full, query, blank)?;
                    let input = concat_last(&mut tape, "context", &Full, *rows, target)?;
                    let input =
                        reshape(&mut tape, "context rows", &Full, input, vec![b, f + 1, d])?;
                    let y = build_last_query(
                        &mut tape,
                        &self.weights,
                        &self.core,
                        input,
                        valid,
                        &params,
                        hop,
                    )?;
                    let flat = reshape(&mut tape, "outputs", &Full, y, vec![b * (f + 1), d])?;
                    let targets = gather_rows(&mut tape, "target outputs", &Full, flat, last)?;
                    gather_last(&mut tape, "logits", &Full, targets, columns, v)?
                }
                Bank::Position { addresses, content } => {
                    let q = build_target_state(&mut tape, &params, query, w, 1)?.position_query;
                    let scores = matmul(&mut tape, "position scores", &Full, q, *addresses)?;
                    let scores =
                        scale(&mut tape, "scaled scores", &Full, scores, math::inv_sqrt(w))?;
                    let scores = reshape(&mut tape, "score rows", &Full, scores, vec![b, f])?;
                    let prob = softmax(&mut tape, "position weights", &Full, scores)?;
                    let prob = reshape(&mut tape, "weights", &Full, prob, vec![b, 1, f])?;
                    let read = matmul(&mut tape, "position read", &Full, prob, *content)?;
                    let read = reshape(&mut tape, "reads", &Full, read, vec![b, w])?;
                    let payload = linear(
                        &mut tape,
                        "payload",
                        &Full,
                        read,
                        params["read_payload.weight"],
                        None,
                    )?;
                    linear(
                        &mut tape,
                        "logits",
                        &Full,
                        payload,
                        params["output.weight"],
                        None,
                    )?
                }
            };
        }
        Ok(Graph {
            tape,
            params,
            logits: state,
        })
    }
}

enum Bank {
    Position {
        addresses: NodeId,
        content: NodeId,
    },
    Full {
        rows: NodeId,
        valid: Mask,
        last: Vec<u32>,
        columns: Vec<u32>,
    },
}

impl Graph {
    fn loss_and_gradients(self, labels: &[usize]) -> Result<(f64, BTreeMap<String, Vec<f64>>)> {
        let logits = self.tape.node_value(self.logits);
        let v = logits.shape()[1];
        if labels.len() != logits.shape()[0] || labels.iter().any(|&y| y >= v) {
            return Err(Error::Value("expected one valid class per query".into()));
        }
        let n = labels.len() as f64;
        let mut loss = 0.;
        let mut seed = Vec::with_capacity(logits.numel());
        for (row, &target) in logits.data().chunks_exact(v).zip(labels) {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = row.iter().map(|&x| (x - max).exp()).sum();
            loss += ((max - row[target]) + sum.ln()) / n;
            let mut tail = 0.;
            let offset = seed.len();
            for (i, &x) in row.iter().enumerate() {
                let p = (x - max).exp() / sum / n;
                if i != target {
                    tail += p;
                }
                seed.push(p);
            }
            seed[offset + target] = -tail;
        }
        if !loss.is_finite() {
            return Err(Error::NonFinite("relation loss".into()));
        }
        let mut grads =
            self.tape
                .backward_retaining(self.logits, seed, self.params.values().copied())?;
        let parameters = self
            .params
            .into_iter()
            .map(|(name, id)| {
                let g = grads[id.index()]
                    .take()
                    .unwrap_or_else(|| vec![0.; self.tape.node_value(id).numel()]);
                (name, g)
            })
            .collect();
        Ok((loss, parameters))
    }
}

// Block-diagonal projections keep each field's score independent of the
// other field. Zero at initialization and project the gradient before AdamW.
fn restrict_address(name: &str, width: usize, states: usize, data: &mut [f64]) {
    let split = match name {
        "init_target.weight" | "position_query_x.weight" | "address.weight" => states,
        "position_query_state.weight" => width / 2,
        _ => return,
    };
    let cols = data.len() / width;
    for (i, row) in data.chunks_exact_mut(cols).enumerate() {
        if i < width / 2 {
            row[split..].fill(0.);
        } else {
            row[..split].fill(0.);
        }
    }
}

pub struct RelationTrainer {
    reader: RelationReader,
    optimizer: AdamW,
}

impl RelationTrainer {
    pub fn reader(&self) -> &RelationReader {
        &self.reader
    }

    /// One AdamW step on mean final-state cross entropy. Returns pre-update loss.
    pub fn train_step(&mut self, batch: &RelationBatch, labels: &[usize], lr: f64) -> Result<f64> {
        let (loss, mut grads) = self.reader.graph(batch)?.loss_and_gradients(labels)?;
        if self.reader.mode == ReadMode::Factored {
            for (name, grad) in &mut grads {
                restrict_address(name, self.reader.core.width, self.reader.states, grad);
            }
        }
        self.optimizer
            .step_linked(lr, &grads, &mut self.reader.weights)?;
        Ok(loss)
    }
}

#[cfg(test)]
mod tests;
