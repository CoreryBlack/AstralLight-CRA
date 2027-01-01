//! Event-level causal scan on the same tape and parameter leaves as the
//! slot-free token core. Event boundaries are public; relevance and timing
//! are not inputs. A batch can share repeated event encodings by row index.
use super::attention::{Attention, History};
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
    /// Local, transient associations between a context and its gated innovation.
    Linked,
    /// Recurrent coefficients for a shared, factored dynamic linear map.
    Plastic,
    /// Keep the previous coefficients at one event (chunk-local index).
    HoldPlastic(usize),
    /// Channel-local recurrent map with parameters tied to four embedding rows.
    LocalPlastic,
    HoldLocal(usize),
    /// Learned channel-wise persistence in a bounded address space.
    Adaptive,
    /// Native causal cross-event message, in addition to adaptive working memory.
    Attentive(Attention),
    /// The causal query also reads the previous working state.
    Contextual(Attention),
    /// Keys include the state when a value was written.
    Keyed(Attention),
    /// Only pre-write context is projected into the key.
    Prior(Attention),
    /// Pre-normalized residual feed-forward path reusing the pair MLP.
    FeedForward,
    /// State-aware attention followed by a shared pair MLP residual.
    Block(Attention),
    /// Matched address scaling without recurrent carry between writes.
    Direct,
    /// Remove only the associative state before a specified event.
    ClearTrace(usize),
    /// Causal intervention: withhold one link update, preserving the cell write.
    FreezeLinks(usize),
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

impl WorkingMode {
    fn route(self) -> Option<Attention> {
        match self {
            Self::Attentive(a)
            | Self::Contextual(a)
            | Self::Block(a)
            | Self::Keyed(a)
            | Self::Prior(a) => Some(a),
            _ => None,
        }
    }
    fn feed_forward(self) -> bool {
        matches!(self, Self::FeedForward | Self::Block(_))
    }
    fn state_query(self) -> bool {
        matches!(self, Self::Contextual(_) | Self::Block(_))
    }
}
pub struct WorkingForward {
    mode: WorkingMode,
    graph: LmForward,
    history: Option<History>,
    links: Vec<NodeId>,
    local: bool,
    adaptive: bool,
    bounded: bool,
    retention: Vec<NodeId>,
    traces: Vec<NodeId>,
    outputs: Vec<NodeId>,
    states: Vec<NodeId>,
    writes: Vec<NodeId>,
    reads: Vec<NodeId>,
}

impl WorkingForward {
    /// [batch, heads, number of currently visible events], oldest to newest.
    pub fn attention(&self, t: usize) -> Option<&Tensor> {
        self.history.as_ref()?.row(&self.graph.tape, t)
    }
    /// Bytes of detached K/V values needed at the next chunk, excluding the training tape.
    pub fn attention_cache_bytes(&self) -> usize {
        self.history
            .as_ref()
            .map_or(0, |z| z.bytes(&self.graph.tape))
    }
    pub fn retention(&self, t: usize) -> Option<&Tensor> {
        self.retention
            .get(t)
            .map(|&i| self.graph.tape.node_value(i))
    }
    pub(crate) fn action_gradient(self, grad: Vec<f64>) -> Result<BTreeMap<String, Vec<f64>>> {
        if grad.len() != self.logits().numel() || grad.iter().any(|x| !x.is_finite()) {
            return Err(Error::Value("invalid action gradient".into()));
        }
        let p = &self.graph.params;
        let g = self.graph.tape.backward_retaining(
            *self.outputs.last().unwrap(),
            grad,
            p.values().copied(),
        )?;
        materialize_params_owned(&self.graph.tape, p, g)
    }
    /// Coefficients in the existing address/output basis, not dense edges.
    pub fn trace(&self, t: usize) -> Option<&Tensor> {
        self.traces.get(t).map(|&i| self.graph.tape.node_value(i))
    }
    pub fn links(&self, t: usize) -> Option<&Tensor> {
        self.links.get(t).map(|&i| self.graph.tape.node_value(i))
    }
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
    /// Runtime selection for legacy event consumers. Not a checkpoint parameter.
    pub fn with_event_mode(mut self, mode: WorkingMode) -> Result<Self> {
        if !matches!(
            mode,
            WorkingMode::Learned
                | WorkingMode::Direct
                | WorkingMode::Adaptive
                | WorkingMode::Attentive(_)
                | WorkingMode::Contextual(_)
                | WorkingMode::Keyed(_)
                | WorkingMode::Prior(_)
                | WorkingMode::FeedForward
                | WorkingMode::Block(_)
                | WorkingMode::LocalPlastic
        ) {
            return Err(Error::Config(
                "interventions cannot be the event default".into(),
            ));
        }
        if let Some(a) = mode.route() {
            a.validate(self.config().width)?;
        }
        self.event_default = mode;
        Ok(self)
    }
    /// Predict at the final event of each stream. At any earlier point a
    /// prefix call produces the causal prediction there. There is no event
    /// clock, fixed decay, lookup by role, or feedback on intervening events.
    pub fn forward_events(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
    ) -> Result<WorkingForward> {
        self.continue_events(batch, read, mode, None)
    }

    /// Resume the same batch rows from an earlier decision. State and links
    /// are detached at this boundary. For BPTT train on an unbroken stream.
    /// Intervention indices are relative to the incoming chunk.
    pub fn continue_events(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
        previous: Option<&WorkingForward>,
    ) -> Result<WorkingForward> {
        self.scan(batch, read, mode, previous, None)
    }

    pub(crate) fn scan(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
        previous: Option<&WorkingForward>,
        plan: Option<&crate::train::native::Plan>,
    ) -> Result<WorkingForward> {
        self.scan_window(batch, read, mode, previous, plan, self.config().max_tokens)
    }
    /// Bound the visible *event* prefix independently of each event's token limit.
    /// The current event occupies one slot. A running stream cannot switch limits.
    pub fn continue_events_with_window(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
        previous: Option<&WorkingForward>,
        window: usize,
    ) -> Result<WorkingForward> {
        self.scan_window(batch, read, mode, previous, None, window)
    }
    fn scan_window(
        &self,
        batch: &EventBatch,
        read: ReadMode,
        mode: WorkingMode,
        previous: Option<&WorkingForward>,
        plan: Option<&crate::train::native::Plan>,
        window: usize,
    ) -> Result<WorkingForward> {
        if window == 0 {
            return Err(Error::Config("attention window cannot be zero".into()));
        }
        let mode = if mode == WorkingMode::Learned {
            self.event_default
        } else {
            mode
        };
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
        if matches!(mode,WorkingMode::ClearTrace(i)|WorkingMode::HoldLocal(i)|WorkingMode::HoldPlastic(i)|WorkingMode::FreezeLinks(i)|WorkingMode::ClearBefore(i)|WorkingMode::MuteRead(i)|WorkingMode::SkipWrite(i) if i>=n)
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
        use crate::tape::ops_pair::matmul;
        let mut links = Vec::new();
        let mut edges = if matches!(mode, WorkingMode::Linked | WorkingMode::FreezeLinks(_)) {
            let size = crate::tensor::numel(&[b, w, w])?;
            Some(tape.constant(vec![b, w, w], vec![0.; size])?)
        } else {
            None
        };
        let mut traces = Vec::new();
        let mut history = if let Some(att) = mode.route() {
            att.validate(w)?;
            Some(History::new(att, window))
        } else {
            None
        };
        let adaptive = history.is_some()
            || mode.feed_forward()
            || matches!(mode, WorkingMode::Adaptive | WorkingMode::ClearTrace(_));
        let bounded = adaptive || mode == WorkingMode::Direct;
        let mut retention = Vec::new();
        let mut trace = (bounded
            || matches!(
                mode,
                WorkingMode::Plastic
                    | WorkingMode::HoldPlastic(_)
                    | WorkingMode::LocalPlastic
                    | WorkingMode::HoldLocal(_)
            ))
        .then_some(zero);
        let local =
            bounded || matches!(mode, WorkingMode::LocalPlastic | WorkingMode::HoldLocal(_));
        let mut gains = Vec::new();
        if local {
            let n = self.config().max_tokens;
            if n < 4 {
                return Err(Error::Config(
                    "local recurrence needs four embedding rows".into(),
                ));
            }
            for i in n - 4..n {
                gains.push(gather_rows(
                    tape,
                    "shared coefficients",
                    &Full,
                    p["position_embedding.weight"],
                    &[i as u32],
                )?);
            }
        }
        let mut state = zero;
        if let Some(prev) = previous {
            let last = prev.states.len() - 1;
            let h = prev.state(last).unwrap();
            if (prev.mode.route().is_some() && prev.mode != mode)
                || prev.mode.state_query() != mode.state_query()
                || prev.mode.feed_forward() != mode.feed_forward()
                || prev.history.is_some() != history.is_some()
                || prev.bounded != bounded
                || prev.adaptive != adaptive
                || prev.local != local
                || h.shape() != [b, w]
                || prev.trace(last).is_some() != trace.is_some()
                || prev.links(last).is_some() != edges.is_some()
            {
                return Err(Error::Shape("incompatible continuation".into()));
            }
            if let (Some(current), Some(last)) = (&mut history, &prev.history) {
                current.restore(tape, last, &prev.graph.tape)?;
            }
            state = tape.constant(vec![b, w], h.data().to_vec())?;
            if let Some(z) = prev.trace(last) {
                trace = Some(tape.constant(vec![b, w], z.data().to_vec())?);
            }
            if let Some(a) = prev.links(last) {
                edges = Some(tape.constant(vec![b, w, w], a.data().to_vec())?);
            }
        }
        let mut states = Vec::new();
        let mut writes = Vec::new();
        let mut reads = Vec::new();
        let mut outputs = Vec::new();
        for (t, row) in batch.steps.iter().enumerate() {
            if mode == WorkingMode::ClearTrace(t) {
                trace = Some(zero);
            }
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
            // Read only past associations. Each batch row owns a separate graph.
            // Apply O diag(z) D without constructing a dense per-example matrix.
            let exposed = if let Some(z) = trace {
                let key = linear(
                    tape,
                    "plastic address",
                    &Full,
                    exposed,
                    p["core.address.weight"],
                    None,
                )?;
                let key = if bounded {
                    tanh(tape, "bounded address", &Full, key)?
                } else {
                    key
                };
                let code = mul(tape, "plastic coordinates", &Full, key, z)?;
                let message = linear(
                    tape,
                    "plastic interaction",
                    &Full,
                    code,
                    p["core.stream_output.weight"],
                    None,
                )?;
                let scaled = affine(
                    tape,
                    "plastic normalization",
                    &Full,
                    message,
                    1. / w as f64,
                    0.,
                )?;
                add(tape, "plastic exposure", &Full, exposed, scaled)?
            } else if let Some(matrix) = edges {
                let key = reshape(tape, "link query", &Full, exposed, vec![b, w, 1])?;
                let recalled = matmul(tape, "link retrieval", &Full, matrix, key)?;
                let recalled = reshape(tape, "link message", &Full, recalled, vec![b, w])?;
                let recalled = affine(tape, "link scale", &Full, recalled, 1. / w as f64, 0.)?;
                add(tape, "linked exposure", &Full, exposed, recalled)?
            } else {
                exposed
            };
            // Route normalized event values before the shared working projection.
            // Both the current prediction and the next state see this gated residual.
            let exposed = if let Some(prefix) = history.as_mut() {
                let key = match mode {
                    WorkingMode::Keyed(_) | WorkingMode::Prior(_) => {
                        // Capture context before applying this event's proposal. No role labels.
                        let h = if matches!(mode, WorkingMode::Prior(_)) {
                            state
                        } else {
                            add(tape, "write context and event", &Full, state, x)?
                        };
                        let h = layer_norm(tape, "key pre-norm", &Full, h, ones, zeros, 1e-5)?;
                        linear(
                            tape,
                            "address at write",
                            &Full,
                            h,
                            p["core.address.weight"],
                            None,
                        )?
                    }
                    _ => gather_rows(tape, "event key", &Full, drive, row)?,
                };
                let value = linear(
                    tape,
                    "event value",
                    &Full,
                    x,
                    p["core.stream_output.weight"],
                    None,
                )?;
                let q = if mode.state_query() {
                    let h = add(tape, "query and running context", &Full, x, state)?;
                    let h = layer_norm(tape, "causal query pre-norm", &Full, h, ones, zeros, 1e-5)?;
                    linear(
                        tape,
                        "context-dependent query",
                        &Full,
                        h,
                        p["core.content.weight"],
                        None,
                    )?
                } else {
                    query
                };
                let message = prefix.read(tape, q, key, value)?;
                let route = mul(tape, "gated event residual", &Full, gate, message)?;
                add(tape, "contextual exposure", &Full, exposed, route)?
            } else {
                exposed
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
            // A pre-norm feed-forward residual, weight-tied to the state proposal.
            // Neither feature reads a task identifier or correct output.
            let hidden = if mode.feed_forward() {
                let norm = layer_norm(tape, "pair pre-norm", &Full, hidden, ones, zeros, 1e-5)?;
                let change = cell.apply(tape, norm, x)?;
                add(tape, "shared feed-forward residual", &Full, hidden, change)?
            } else {
                hidden
            };
            // In the unified path the graph affects the hidden representation
            // before the shared LM head. Its learned pair operations participate in BPTT.
            let hidden = if let Some(plan) = plan.filter(|_| t + 1 == n) {
                let mut h = Vec::new();
                for ids in &plan.inputs {
                    h.push(gather_rows(tape, "graph input", &Full, encoded, ids)?);
                }
                for &(channel, left, right) in &plan.nodes {
                    let cue = gather_rows(
                        tape,
                        "graph channel",
                        &Full,
                        encoded,
                        &vec![channel as u32; b],
                    )?;
                    let l = add(tape, "routed left", &Full, h[left], cue)?;
                    let v = cell.apply(tape, l, h[right])?;
                    h.push(tanh(tape, "graph node", &Full, v)?);
                }
                let route = mul(tape, "graph read", &Full, h[plan.root], gate)?;
                add(tape, "graph contribution", &Full, hidden, route)?
            } else {
                hidden
            };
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
                if let Some(matrix) = edges {
                    let next = if mode == WorkingMode::FreezeLinks(t) {
                        matrix
                    } else {
                        use crate::tape::ops_elementwise::broadcast_mul;
                        let key = reshape(tape, "prior context", &Full, state, vec![b, 1, w])?;
                        let change = reshape(tape, "write vector", &Full, new, vec![b, w, 1])?;
                        let update = matmul(tape, "local association", &Full, change, key)?;
                        let retention =
                            reshape(tape, "link retention", &Full, keep, vec![b, w, 1])?;
                        let prior = broadcast_mul(
                            tape,
                            "remaining associations",
                            &Full,
                            matrix,
                            retention,
                        )?;
                        add(tape, "current associations", &Full, prior, update)?
                    };
                    links.push(next);
                    edges = Some(next);
                }
                let next = add(tape, "working state", &Full, old, new)?;
                if let Some(z) = trace {
                    let updated = if mode == WorkingMode::HoldPlastic(t)
                        || mode == WorkingMode::HoldLocal(t)
                    {
                        z
                    } else {
                        // No prescribed write mask, decay, or outer product.
                        let neg = affine(tape, "previous negative", &Full, state, -1., 0.)?;
                        let change = add(tape, "experienced change", &Full, next, neg)?;
                        let proposal = if local {
                            use crate::tape::ops_elementwise::broadcast_mul;
                            let mut total = zero;
                            for (gain, input) in gains.iter().zip([z, state, change, x]) {
                                let term =
                                    broadcast_mul(tape, "local component", &Full, *gain, input)?;
                                total = add(tape, "local recurrence", &Full, total, term)?;
                            }
                            total
                        } else {
                            cell.apply(tape, z, change)?
                        };
                        let candidate = tanh(tape, "plastic representation", &Full, proposal)?;
                        if adaptive {
                            // Reuse existing neural projections; neither elapsed time nor
                            // feedback identity nor a lifetime target enters this cell.
                            let past = linear(
                                tape,
                                "trace context",
                                &Full,
                                z,
                                p["core.address.weight"],
                                None,
                            )?;
                            let diff = linear(
                                tape,
                                "state transition",
                                &Full,
                                change,
                                p["core.content.weight"],
                                None,
                            )?;
                            let cue = add(tape, "retention cue", &Full, past, diff)?;
                            let cue = add(tape, "event persistence", &Full, cue, stimulus)?;
                            let hold = sigmoid(tape, "retention", &Full, cue)?;
                            retention.push(hold);
                            let old = mul(tape, "continued trace", &Full, z, hold)?;
                            let write = affine(tape, "trace acceptance", &Full, hold, -1., 1.)?;
                            let fresh = mul(tape, "admitted trace", &Full, candidate, write)?;
                            add(tape, "next trace", &Full, old, fresh)?
                        } else {
                            candidate
                        }
                    };
                    traces.push(updated);
                    trace = Some(updated);
                }
                state = next;
            }
            writes.push(write);
            states.push(state);
        }
        Ok(WorkingForward {
            mode,
            history,
            graph,
            bounded,
            adaptive,
            retention,
            local,
            traces,
            links,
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
        check_gradient(WorkingMode::Learned)
    }
    #[test]
    fn linked_gradient_matches_finite_differences() -> Result<()> {
        check_gradient(WorkingMode::Linked)
    }
    #[test]
    fn plastic_gradient_matches_finite_differences() -> Result<()> {
        check_gradient(WorkingMode::Plastic)?;
        check_gradient(WorkingMode::LocalPlastic)
    }
    #[test]
    fn adaptive_continuation_and_default_are_consistent() -> Result<()> {
        check_gradient(WorkingMode::Adaptive)?;
        check_gradient(WorkingMode::Direct)?;
        let m = GeneralCraLm::fresh(10, 6, 5, 31)?;
        let batch = |steps: Vec<Vec<u32>>| EventBatch {
            events: TokenBatch::from_i64(vec![3, 1], vec![2, 3, 4], None).unwrap(),
            steps,
        };
        let head = vec![vec![0, 0], vec![1, 2]];
        let tail = vec![vec![2, 1], vec![1, 1]];
        let full = batch([head.clone(), tail.clone()].concat());
        let all = m.forward_events(&full, ReadMode::Full, WorkingMode::Adaptive)?;
        let first = m.forward_events(&batch(head), ReadMode::Full, WorkingMode::Adaptive)?;
        let next = m.continue_events(
            &batch(tail),
            ReadMode::Full,
            WorkingMode::Adaptive,
            Some(&first),
        )?;
        assert_eq!(all.logits().data(), next.logits().data());
        assert_eq!(
            all.retention(3).unwrap().data(),
            next.retention(1).unwrap().data()
        );
        let reset = m.forward_events(&full, ReadMode::Full, WorkingMode::ClearTrace(2))?;
        assert_eq!(reset.state(1).unwrap().data(), all.state(1).unwrap().data());
        assert_ne!(reset.logits().data(), all.logits().data());
        let auto = m.with_event_mode(WorkingMode::Adaptive)?;
        assert_eq!(
            auto.forward_events(&full, ReadMode::Full, WorkingMode::Learned)?
                .logits()
                .data(),
            all.logits().data()
        );
        Ok(())
    }
    #[test]
    fn plastic_continuation_and_local_hold() -> Result<()> {
        let m = GeneralCraLm::fresh(10, 6, 4, 31)?;
        let run = |steps: Vec<Vec<u32>>, mode, prev: Option<&WorkingForward>| {
            m.continue_events(
                &EventBatch {
                    events: TokenBatch::from_i64(vec![3, 1], vec![2, 3, 4], None)?,
                    steps,
                },
                ReadMode::Full,
                mode,
                prev,
            )
        };
        let a = vec![vec![0, 0], vec![1, 1]];
        let b = vec![vec![0, 0], vec![1, 2], vec![2, 2]];
        let all = run([a.clone(), b.clone()].concat(), WorkingMode::Plastic, None)?;
        let first = run(a, WorkingMode::Plastic, None)?;
        let second = run(b.clone(), WorkingMode::Plastic, Some(&first))?;
        let held = run(b.clone(), WorkingMode::HoldPlastic(1), Some(&first))?;
        assert_eq!(all.logits().data(), second.logits().data());
        assert_eq!(
            all.trace(4).unwrap().data(),
            second.trace(2).unwrap().data()
        );
        assert_eq!(
            held.state(1).unwrap().data(),
            second.state(1).unwrap().data()
        );
        assert_eq!(held.trace(1).unwrap().data(), held.trace(0).unwrap().data());
        assert_ne!(held.logits().data(), second.logits().data());
        assert!(run(b.clone(), WorkingMode::Learned, Some(&first)).is_err());
        assert!(run(b, WorkingMode::HoldPlastic(3), None).is_err());
        Ok(())
    }
    #[test]
    fn continuation_is_causal_and_feedback_writes_are_local() -> Result<()> {
        let m = GeneralCraLm::fresh(10, 6, 4, 31)?;
        let run = |steps: Vec<Vec<u32>>, mode, prev: Option<&WorkingForward>| {
            m.continue_events(
                &EventBatch {
                    events: TokenBatch::from_i64(vec![3, 1], vec![2, 3, 4], None)?,
                    steps,
                },
                ReadMode::Full,
                mode,
                prev,
            )
        };
        let a = vec![vec![0, 0], vec![1, 1]];
        let b = vec![vec![0, 0], vec![1, 2], vec![2, 2]];
        let all = run([a.clone(), b.clone()].concat(), WorkingMode::Linked, None)?;
        let first = run(a, WorkingMode::Linked, None)?;
        let second = run(b.clone(), WorkingMode::Linked, Some(&first))?;
        assert_eq!(all.logits().data(), second.logits().data());
        assert_eq!(
            all.links(4).unwrap().data(),
            second.links(2).unwrap().data()
        );
        assert_eq!(first.logits().data(), all.logits_at(1).unwrap().data());
        let frozen = run(b.clone(), WorkingMode::FreezeLinks(1), Some(&first))?;
        assert_eq!(
            frozen.state(1).unwrap().data(),
            second.state(1).unwrap().data()
        );
        assert_eq!(
            frozen.links(0).unwrap().data(),
            frozen.links(1).unwrap().data()
        );
        assert_ne!(frozen.logits().data(), second.logits().data());
        let a = second.links(1).unwrap().data();
        assert_ne!(&a[..a.len() / 2], &a[a.len() / 2..]);
        assert!(run(b, WorkingMode::Learned, Some(&first)).is_err());
        Ok(())
    }
    #[test]
    fn causal_attention_has_shared_gradients() -> Result<()> {
        check_gradient(WorkingMode::Attentive(Attention::content(1)))?;
        check_gradient(WorkingMode::Attentive(Attention::content(3)))?;
        check_gradient(WorkingMode::FeedForward)?;
        check_gradient(WorkingMode::Contextual(Attention::content(3)))?;
        check_gradient(WorkingMode::Keyed(Attention::content(3)))?;
        check_gradient(WorkingMode::Prior(Attention::content(3)))?;
        check_gradient(WorkingMode::Block(Attention::content(3)))
    }
    fn check_gradient(mode: WorkingMode) -> Result<()> {
        let model = GeneralCraLm::fresh(10, 6, 4, 31)?;
        let stream = EventBatch {
            events: TokenBatch::from_i64(vec![3, 2], vec![2, 3, 4, 5, 6, 7], None)?,
            steps: vec![vec![0, 2], vec![1, 1], vec![0, 1], vec![2, 0]],
        };
        let f = |m: &GeneralCraLm| m.forward_events(&stream, ReadMode::Full, mode);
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
            "position_embedding.weight",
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
