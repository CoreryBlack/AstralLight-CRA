//! Event-level causal scan on the same tape and parameter leaves as the
//! slot-free token core. Event boundaries are public; relevance and timing
//! are not inputs. A batch can share repeated event encodings by row index.
use super::{GeneralCraLm, LmForward, TokenBatch, loss::terminal_loss, materialize_params_owned};
use crate::{
    Error, Mask, Result, Tensor,
    core::{evolution::ReadMode, pair::PairValue},
    tape::{
        Check::Full,
        NodeId,
        ops_elementwise::{add, affine, mul, sigmoid, tanh},
        ops_index::{gather_rows, reshape},
        ops_layernorm::layer_norm,
        ops_linear::linear,
    },
};
use std::collections::BTreeMap;

pub struct EventBatch {
    /// One independent token prefix per row, no feedback from other rows.
    pub events: TokenBatch,
    /// Time-major [steps][batch]. Integers are gather indices, never features.
    pub steps: Vec<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WorkingMode {
    #[default]
    Learned,
    /// Same proposal cell and output gates, always replace the previous state.
    Overwrite,
    /// Remove the entire history before one event (zero based).
    ClearBefore(usize),
    /// Counterfactual: no change at this event.
    SkipWrite(usize),
    /// Withhold only one exposure. The persistent state is not erased.
    MuteRead(usize),
    /// Read every coordinate without cue-dependent modulation.
    OpenRead,
    /// Control: allow the proposal to use the whole prior state on every step.
    UnfilteredProposal,
}

pub struct WorkingForward {
    graph: LmForward,
    outputs: Vec<NodeId>,
    states: Vec<NodeId>,
    writes: Vec<NodeId>,
    reads: Vec<NodeId>,
}

impl WorkingForward {
    pub fn logits(&self) -> &Tensor {
        self.logits_at(self.outputs.len() - 1).unwrap()
    }
    pub fn logits_at(&self, t: usize) -> Option<&Tensor> {
        self.outputs.get(t).map(|&i| self.graph.tape.node_value(i))
    }
    pub fn state(&self, t: usize) -> Option<&Tensor> {
        self.states.get(t).map(|&i| self.graph.tape.node_value(i))
    }
    pub fn write_gate(&self, t: usize) -> Option<&Tensor> {
        self.writes.get(t).map(|&i| self.graph.tape.node_value(i))
    }
    pub fn read_gate(&self, t: usize) -> Option<&Tensor> {
        self.reads.get(t).map(|&i| self.graph.tape.node_value(i))
    }
    pub(crate) fn backward(self, labels: &[i64]) -> Result<(f64, BTreeMap<String, Vec<f64>>)> {
        let b = self.logits().shape()[0];
        let loss = terminal_loss(
            self.logits(),
            &Mask::new(vec![b, 1], vec![true; b])?,
            labels,
        )?;
        let p = &self.graph.params;
        let g = self.graph.tape.backward_retaining(
            *self.outputs.last().unwrap(),
            loss.cotangent.data().to_vec(),
            p.values().copied(),
        )?;
        Ok((loss.mean, materialize_params_owned(&self.graph.tape, p, g)?))
    }
}

impl GeneralCraLm {
    /// Predict at the final event of each stream. At any earlier point a
    /// prefix call produces the causal prediction there. There is no event
    /// clock, fixed decay, lookup by role, or feedback on intervening events.
    pub fn forward_events(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
    ) -> Result<WorkingForward> {
        if !self.config().is_dynamic() || self.layer_count() != 1 {
            return Err(Error::Config(
                "working scan requires a single dynamic core".into(),
            ));
        }
        let b = batch.steps.first().map_or(0, Vec::len);
        let n = batch.steps.len();
        if b == 0
            || batch.steps.iter().any(|row| {
                row.len() != b || row.iter().any(|&i| i as usize >= batch.events.batch_size())
            })
        {
            return Err(Error::Shape(
                "expected nonempty rectangular event streams with valid indices".into(),
            ));
        }
        if matches!(mode,WorkingMode::ClearBefore(i)|WorkingMode::MuteRead(i)|WorkingMode::SkipWrite(i) if i>=n)
        {
            return Err(Error::Index("working intervention outside stream".into()));
        }
        let mut graph = self.forward_controlled(&batch.events, read)?;
        let w = self.config().width;
        let tokens = batch.events.token_count();
        let rows = batch.events.batch_size();
        let ends = batch
            .events
            .valid
            .data()
            .chunks_exact(tokens)
            .enumerate()
            .map(|(i, row)| {
                let t = row
                    .iter()
                    .rposition(|&x| x)
                    .ok_or_else(|| Error::Value("empty event".into()))?;
                u32::try_from(i * tokens + t).map_err(|_| Error::Overflow("event row".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        let tape = &mut graph.tape;
        let p = &graph.params;
        let cell = PairValue::from_params(p, "core.")?;
        let flat = reshape(
            tape,
            "event grid",
            &Full,
            graph.names["core.output"],
            vec![rows * tokens, w],
        )?;
        let raw = gather_rows(tape, "event endpoints", &Full, flat, &ends)?;
        let ones = tape.constant(vec![w], vec![1.; w])?;
        let zeros = tape.constant(vec![w], vec![0.; w])?;
        let encoded = layer_norm(tape, "event encoding", &Full, raw, ones, zeros, 1e-5)?;
        let drive = linear(
            tape,
            "event address",
            &Full,
            encoded,
            p["core.address.weight"],
            None,
        )?;
        let zero = tape.constant(vec![b, w], vec![0.; b * w])?;
        let mut state = zero;
        let mut states = Vec::new();
        let mut writes = Vec::new();
        let mut reads = Vec::new();
        let mut outputs = Vec::new();
        for (t, row) in batch.steps.iter().enumerate() {
            if mode == WorkingMode::ClearBefore(t) {
                state = zero;
            }
            let x = gather_rows(tape, "event", &Full, encoded, row)?;
            let query = linear(tape, "read logit", &Full, x, p["core.content.weight"], None)?;
            let gate = sigmoid(tape, "read", &Full, query)?;
            let exposed = match mode {
                WorkingMode::OpenRead => state,
                WorkingMode::MuteRead(i) if t == i => zero,
                _ => mul(tape, "active", &Full, state, gate)?,
            };
            let delta = linear(
                tape,
                "working readout",
                &Full,
                exposed,
                p["core.stream_output.weight"],
                None,
            )?;
            let hidden = add(tape, "working output", &Full, x, delta)?;
            let logits = linear(
                tape,
                "event logits",
                &Full,
                hidden,
                p["lm_head.weight"],
                Some(p["lm_head.bias"]),
            )?;
            outputs.push(reshape(
                tape,
                "event scores",
                &Full,
                logits,
                vec![b, 1, self.config().vocab_size],
            )?);
            reads.push(gate);
            // The same read influences both the current answer and the
            // next proposal. No indication of the scored step reaches the cell.
            let input = if mode == WorkingMode::UnfilteredProposal {
                state
            } else {
                exposed
            };
            let proposal = cell.apply(tape, input, x)?;
            let value = tanh(tape, "event proposal", &Full, proposal)?;
            let stimulus = gather_rows(tape, "event drive", &Full, drive, row)?;
            let prior = linear(
                tape,
                "event context",
                &Full,
                state,
                p["core.content.weight"],
                None,
            )?;
            let logit = add(tape, "write logit", &Full, stimulus, prior)?;
            let write = sigmoid(tape, "write", &Full, logit)?;
            if mode == WorkingMode::Overwrite {
                state = value;
            } else if mode != WorkingMode::SkipWrite(t) {
                let keep = affine(tape, "retain", &Full, write, -1., 1.)?;
                let old = mul(tape, "retained", &Full, state, keep)?;
                let new = mul(tape, "innovation", &Full, value, write)?;
                state = add(tape, "working state", &Full, old, new)?;
            }
            writes.push(write);
            states.push(state);
        }
        Ok(WorkingForward {
            graph,
            outputs,
            states,
            writes,
            reads,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_event_vjp_matches_finite_differences_including_shared_weights() -> Result<()> {
        let model = GeneralCraLm::fresh(10, 6, 4, 31)?;
        let stream = EventBatch {
            events: TokenBatch::from_i64(vec![3, 2], vec![2, 3, 4, 5, 6, 7], None)?,
            steps: vec![vec![0, 2], vec![1, 1], vec![0, 1], vec![2, 0]],
        };
        let f = |m: &GeneralCraLm| m.forward_events(&stream, ReadMode::Full, WorkingMode::Learned);
        let labels = [0, 7];
        let (_, grads) = f(&model)?.backward(&labels)?;
        let loss = |m: &GeneralCraLm| -> Result<f64> {
            Ok(terminal_loss(
                f(m)?.logits(),
                &Mask::new(vec![2, 1], vec![true; 2])?,
                &labels,
            )?
            .mean)
        };
        for name in [
            "core.address.weight",
            "core.content.weight",
            "core.stream_output.weight",
            "core.pair_value.0.weight",
            "token_embedding.weight",
            "lm_head.weight",
        ] {
            let g = &grads[name];
            let k = (0..g.len())
                .max_by(|&i, &j| g[i].abs().total_cmp(&g[j].abs()))
                .unwrap();
            assert!(g[k].abs() > 1e-8);
            let shift = |amount| {
                let mut m = model.clone();
                m.weights_mut().tensor_mut(name).unwrap().data_mut()[k] += amount;
                loss(&m)
            };
            let fd = (shift(1e-5)? - shift(-1e-5)?) / 2e-5;
            assert!((fd - g[k]).abs() < 1e-6, "{name}: {fd} vs {}", g[k]);
        }
        Ok(())
    }
}
