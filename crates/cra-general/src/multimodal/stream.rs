//! Online decoder. The session owns state for exactly one prefix and borrows
//! immutable weights. Dropping it ends the sequence.
use super::{Batch, Decision, Decoder, Mixer, Policy, Routed, routing::gap};
use super::{lag, trace};
use crate::Tensor;
use crate::{Error, Result, Weights, math};

mod deferred;
mod inverse;
pub use inverse::InverseRead;
#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod prefill;
mod prepared;
pub use prepared::PreparedDecoder;
mod recompose;
mod roles;

struct Affine<'a> {
    weight: &'a [f64],
    bias: &'a [f64],
}
impl<'a> Affine<'a> {
    fn bind(weights: &'a Weights, name: &str) -> Self {
        Self {
            weight: weights.tensor(&format!("{name}.weight")).unwrap().data(),
            bias: weights.tensor(&format!("{name}.bias")).unwrap().data(),
        }
    }
    fn linear(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.bias.len());
        self.linear_into(x, &mut out);
        out
    }
    fn linear_into(&self, x: &[f64], out: &mut Vec<f64>) {
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if self.weight.len() >= 1024 {
            out.resize(self.bias.len(), 0.);
            if cra_accelerate::matvec(self.weight, x, out).is_some() {
                for (v, &shift) in out.iter_mut().zip(self.bias) {
                    *v += shift;
                }
                return;
            }
        }
        out.clear();
        out.extend(
            self.weight
                .chunks_exact(x.len())
                .zip(self.bias)
                .map(|(row, &b)| row.iter().zip(x).fold(b, |acc, (&w, &v)| acc + w * v)),
        );
    }
    fn project(&self, x: &[f64], permutation: Option<super::spans::Permutation>) -> Vec<f64> {
        let scores = self.linear(x);
        if let Some(p) = permutation {
            p.decode(&scores)
        } else {
            scores
        }
    }
    fn score(&self, x: &[f64]) -> Result<f64> {
        super::routing::score(self.weight, self.bias[0], x)
    }
    fn norm(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(x.len());
        self.append_norm(x, &mut out);
        out
    }
    fn append_norm(&self, x: &[f64], out: &mut Vec<f64>) {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        let inv = 1. / (var + 1e-5).sqrt();
        out.extend(
            x.iter()
                .enumerate()
                .map(|(i, v)| (v - mean) * inv * self.weight[i] + self.bias[i]),
        );
    }
}

enum History {
    Local(Vec<f64>),
    Lag(lag::Cache),
    Trace(trace::Cache),
    Dual(Vec<f64>),
    Slots(Vec<f64>),
    Kv(Vec<super::kv::Head>),
}

// Per-session scratch, shared by all layers. No entry is a causal state.
// Every consumer overwrites its range before reading, including after reset.
#[derive(Default)]
struct StepBuffers {
    norm: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    content: Vec<f64>,
    mixed: Vec<f64>,
    residual: Vec<f64>,
    expanded: Vec<f64>,
}

struct Layer<'a> {
    activation: super::Activation,
    norm1: Affine<'a>,
    attention: Option<(Affine<'a>, Affine<'a>)>,
    content: Option<Affine<'a>>,
    out: Affine<'a>,
    norm2: Affine<'a>,
    expand: Affine<'a>,
    contract: Affine<'a>,
    history: History,
    filter: Option<super::filter::Ring<'a>>,
    slow_mass: Vec<f64>,
    ordered_writes: bool,
}

impl Layer<'_> {
    fn step(
        &mut self,
        x: &mut [f64],
        output: bool,
        work: &mut StepBuffers,
        position: usize,
    ) -> Result<()> {
        let d = x.len();
        let StepBuffers {
            norm,
            q,
            k,
            content,
            mixed: y,
            residual,
            expanded,
        } = work;
        norm.clear();
        self.norm1.append_norm(x, norm);
        let skip_read = !output
            && matches!(
                self.history,
                History::Kv(_) | History::Lag(_) | History::Dual(_)
            );
        if let Some((query, key)) = &self.attention {
            if !skip_read {
                query.linear_into(norm, q);
            }
            key.linear_into(norm, k);
        } else {
            q.clear();
            k.clear();
        }
        let v: &[f64] = if let Some(source) = &self.content {
            source.linear_into(norm, content);
            content
        } else {
            norm
        };
        if !math::all_finite(k) || !math::all_finite(v) {
            return Err(Error::NonFinite("stream source".into()));
        }
        y.resize(d, 0.);
        y.fill(0.);
        match &mut self.history {
            History::Local(prev) => {
                for c in 0..d {
                    y[c] = (prev[c] + prev[c + d]) * 0.5;
                    prev[c] = prev[c + d];
                    prev[c + d] = v[c];
                }
            }
            History::Trace(cache) => cache.step(q, k, v, y),
            History::Dual(state) => {
                if state.is_empty() {
                    state.resize(2 * d, 0.);
                }
                let stride = k.len();
                let bias = self
                    .ordered_writes
                    .then(|| self.attention.as_ref().unwrap().1.bias);
                super::dual::gates(k, stride, &mut self.slow_mass, bias, position);
                if output {
                    for a in q.iter_mut() {
                        *a = math::sigmoid(*a);
                    }
                    super::dual::step(q, k, v, state, y);
                } else {
                    super::dual::append(k, v, state);
                }
            }
            History::Lag(cache) if !output => cache.append(k, v),
            History::Lag(cache) => cache.step(q, k, v, y)?,
            History::Slots(bank) => {
                let read = math::softmax_forward(q)?;
                for (j, row) in bank.chunks_exact_mut(d).enumerate() {
                    let gate = math::sigmoid(k[j]);
                    for c in 0..d {
                        y[c] += read[j] * row[c];
                        row[c] += gate * (v[c] - row[c]);
                    }
                }
                if !math::all_finite(bank) {
                    return Err(Error::NonFinite("stream slots".into()));
                }
            }
            History::Kv(heads) => {
                let width = d / heads.len();
                for (i, head) in heads.iter_mut().enumerate() {
                    let r = i * width..(i + 1) * width;
                    if output {
                        head.step(&q[r.clone()], &k[r.clone()], &v[r.clone()], &mut y[r])?;
                    } else {
                        head.append(&k[r.clone()], &v[r]);
                    }
                }
            }
        }
        if let Some(f) = self.filter.as_mut() {
            f.step(v, output.then_some(y), expanded);
        }
        if !output {
            return Ok(());
        }
        self.out.linear_into(y, residual);
        for (slot, &r) in x.iter_mut().zip(residual.iter()) {
            *slot += r;
        }
        norm.clear();
        self.norm2.append_norm(x, norm);
        self.expand.linear_into(norm, expanded);
        self.activation.apply(expanded);
        self.contract.linear_into(expanded, residual);
        for (slot, &r) in x.iter_mut().zip(residual.iter()) {
            *slot += r;
        }
        Ok(())
    }
}

struct Readout<'a> {
    utility: Affine<'a>,
    verify: Affine<'a>,
    norm: Affine<'a>,
    key: Affine<'a>,
    content: Option<Affine<'a>>,
    query: Affine<'a>,
    output: Affine<'a>,
    gate: Affine<'a>,
}
impl<'a> Readout<'a> {
    fn bind(decoder: &'a Decoder) -> Self {
        let get = |name| Affine::bind(&decoder.weights, name);
        Self {
            utility: get("utility"),
            verify: get("verify"),
            norm: get("rec.norm"),
            key: get("rec.address"),
            content: (!decoder.compact).then(|| get("rec.content")),
            query: get("rec.query"),
            output: get("rec.out"),
            gate: get("rec.gate"),
        }
    }
}

pub struct Session<'a> {
    decoder: &'a Decoder,
    role_rows: Option<&'a prepared::RoleRows>,
    layers: Vec<Layer<'a>>,
    buffers: StepBuffers,
    patch: Affine<'a>,
    patch_kernel: Option<&'a [f64]>,
    norm: Affine<'a>,
    head: Affine<'a>,
    readout: Option<Readout<'a>>,
    queried: bool,
    delay: usize,
    offset: usize,
    prior_len: usize,
    prior_skipped: usize,
    feedback_count: usize,
    route: Policy,
    decision: Option<Decision>,
    // A deferred text row costs one byte. Embeddings are only looked up
    // again if a later query actually opens the workspace.
    prefix: Vec<f64>,
    // Only a linked model with concept queries needs image embeddings
    // after their first write. Move the prefix out when it is retired.
    images: Vec<f64>,
    inverse: Option<Box<inverse::Evidence>>,
    pending_bytes: Vec<u8>,
    span_bytes: Vec<u8>,
    viable_roles: u32,
    suffix_bytes: Vec<u8>,
    suffix_read: Option<super::SuffixRead>,
    embeddings: &'a [f64],
    positions: &'a [f64],
    bank: Vec<f64>,
    log_mass: Vec<f64>,
    previous_key: Vec<f64>,
    source_sum: Vec<f64>,
    failed: bool,
    text_started: bool,
}

impl Decoder {
    pub fn session(&self) -> Session<'_> {
        let w = &self.weights;
        let cfg = self.config;
        let layers = (0..cfg.layers)
            .map(|i| {
                let get = |name: &str| Affine::bind(w, &format!("{i}.{name}"));
                Layer {
                    activation: self.activation,
                    slow_mass: vec![f64::NEG_INFINITY; self.salient_groups],
                    ordered_writes: self.ordered_writes,
                    norm1: get("norm1"),
                    attention: (!matches!(cfg.mixer, Mixer::Adaptive(_)))
                        .then(|| (get("query"), get("address"))),
                    content: (!cfg.mixer.identity_values()).then(|| get("content")),
                    filter: cfg.mixer.filter_window().map(|window| {
                        super::filter::Ring::new(
                            w.tensor(&format!("{i}.filter.weight")).unwrap().data(),
                            window * cfg.width,
                            &self.filter_lags,
                        )
                    }),
                    out: get("out"),
                    norm2: get("norm2"),
                    expand: get("expand"),
                    contract: get("contract"),
                    history: match cfg.mixer {
                        Mixer::Dual { .. }
                        | Mixer::Carry { .. }
                        | Mixer::Filtered { .. }
                        | Mixer::Selective { .. }
                        // An accepted evidence-only query never visits this
                        // layer. Allocate both memories at the first write.
                        | Mixer::Bilinear { .. } => History::Dual(Vec::new()),
                        Mixer::Trace { heads, .. } => {
                            History::Trace(trace::Cache::new(cfg.width, heads))
                        }
                        Mixer::Adaptive(_) => History::Local(vec![0.; 2 * cfg.width]),
                        Mixer::Lag { window, heads, .. } => {
                            History::Lag(lag::Cache::new(window, heads))
                        }
                        Mixer::Slots(s) => History::Slots(vec![0.; s * cfg.width]),
                        Mixer::Transformer(heads)
                        | Mixer::Relative(heads)
                        | Mixer::RelativeSlots { heads, .. } => History::Kv(
                            cfg.mixer
                                .distance_slopes(heads)
                                .into_iter()
                                .map(super::kv::Head::new)
                                .collect(),
                        ),
                    },
                }
            })
            .collect();
        Session {
            decoder: self,
            layers,
            buffers: StepBuffers::default(),
            patch: Affine::bind(w, "patch"),
            patch_kernel: self.patch_kernel(),
            norm: Affine::bind(w, "final"),
            head: if self.tied_embeddings() {
                Affine {
                    weight: w.tensor("bytes").unwrap().data(),
                    bias: w.tensor("head.bias").unwrap().data(),
                }
            } else {
                Affine::bind(w, "head")
            },
            readout: cfg.mixer.workspace().map(|_| Readout::bind(self)),
            role_rows: None,
            queried: false,
            delay: 0,
            offset: 0,
            prior_len: 0,
            prior_skipped: 0,
            feedback_count: 0,
            route: self.default_policy(),
            decision: None,
            prefix: Vec::new(),
            images: Vec::new(),
            inverse: self
                .inverse
                .as_ref()
                .map(|p| Box::new(inverse::Evidence::new(p.limit()))),
            pending_bytes: Vec::new(),
            span_bytes: Vec::new(),
            viable_roles: u32::MAX,
            suffix_bytes: Vec::new(),
            suffix_read: None,
            embeddings: w.tensor("bytes").unwrap().data(),
            positions: w.tensor("position").unwrap().data(),
            bank: Vec::new(),
            log_mass: Vec::new(),
            previous_key: Vec::new(),
            source_sum: Vec::new(),
            failed: false,
            text_started: false,
        }
    }
}

impl Session<'_> {
    /// Start an independent sequence with the same policy and buffers.
    /// No previous key, slot, pending source, decision or failure is visible.
    pub fn reset(&mut self) {
        self.offset = 0;
        self.prior_len = 0;
        self.prior_skipped = 0;
        self.feedback_count = 0;
        self.queried = false;
        self.delay = 0;
        self.failed = false;
        self.text_started = false;
        self.decision = None;
        self.viable_roles = u32::MAX;
        self.clear_evidence();
        self.suffix_bytes.clear();
        if let Some(inv) = &mut self.inverse {
            inv.clear();
        }
        self.suffix_read = None;
        for layer in &mut self.layers {
            layer.slow_mass.fill(f64::NEG_INFINITY);
            if let Some(f) = layer.filter.as_mut() {
                f.reset();
            }
            match &mut layer.history {
                History::Local(values) | History::Slots(values) => values.fill(0.),
                History::Dual(values) => values.clear(),
                History::Trace(cache) => cache.reset(),
                History::Lag(cache) => cache.reset(),
                History::Kv(heads) => heads.iter_mut().for_each(super::kv::Head::reset),
            }
        }
    }

    /// Live history payload, including pending byte IDs. Does not include
    /// slack capacity, temporary buffers, metadata or immutable weights.
    pub fn cached_bytes(&self) -> usize {
        self.cached_scalars() * std::mem::size_of::<f64>()
            + self.pending_bytes.len()
            + self.span_bytes.len()
            + self.suffix_bytes.len()
            + self.inverse.as_deref().map_or(0, inverse::Evidence::bytes)
    }

    /// Number of live f64 values in the per-layer cache and replay prefix. Excludes allocation
    /// slack, model, position table, output, temporary storage and metadata.
    pub fn cached_scalars(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                layer
                    .filter
                    .as_ref()
                    .map_or(0, super::filter::Ring::scalars)
                    + layer.slow_mass.len()
                    + match &layer.history {
                        History::Local(s) | History::Slots(s) | History::Dual(s) => s.len(),
                        History::Lag(cache) => cache.scalars(),
                        History::Trace(cache) => cache.scalars(),
                        History::Kv(heads) => heads.iter().map(super::kv::Head::scalars).sum(),
                    }
            })
            .sum::<usize>()
            + self.prefix.len()
            + self
                .inverse
                .as_deref()
                .map_or(0, inverse::Evidence::scalars)
            + self.images.len()
            + self.bank.len()
            + self.log_mass.len()
            + self.previous_key.len()
            + self.source_sum.len()
    }
    /// Consume a contiguous prefix of row-major patches followed by bytes.
    /// No predictions, neural gate calls or scratch writes occur until a query.
    /// A fully anchored, supported read may defer the main path until a veto
    /// or a continuation, which also defers its numerical checks.
    /// Further chunks append to the same causal state. A numerical failure
    /// invalidates the sequence until reset, just like a single-row step.
    pub fn prefill(&mut self, patches: &[f64], bytes: &[u8]) -> Result<()> {
        self.prefill_impl(patches, bytes, true)
    }
    /// Same input and routing semantics with eager main-path execution.
    pub fn prefill_eager(&mut self, patches: &[f64], bytes: &[u8]) -> Result<()> {
        self.prefill_impl(patches, bytes, false)
    }
    fn prefill_impl(&mut self, patches: &[f64], bytes: &[u8], delay: bool) -> Result<()> {
        let cfg = self.decoder.config;
        let n = (patches.len() / cfg.patch_width).saturating_add(bytes.len());
        if self.failed
            || (self.text_started && !patches.is_empty())
            || patches.len() % cfg.patch_width != 0
            || !math::all_finite(patches)
            || n > cfg.context - self.prior_len - self.offset
        {
            return Err(Error::Value("invalid prefill prefix".into()));
        }
        if delay && self.try_defer(patches, bytes, n)? {
            return Ok(());
        }
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        if self.offset == 0 && self.can_batch(n) {
            return self.initial_prefix(patches, bytes, n);
        }
        for row in patches.chunks_exact(cfg.patch_width) {
            self.prefill_patch(row)?;
        }
        for &id in bytes {
            self.prefill_byte(id)?;
        }
        Ok(())
    }

    /// Consume one image patch before the byte suffix.
    pub fn patch(&mut self, input: &[f64]) -> Result<Vec<f64>> {
        self.consume_patch(input, true)
    }
    /// Consume a prefix patch without requesting a prediction or opening scratch slots.
    pub fn prefill_patch(&mut self, input: &[f64]) -> Result<()> {
        self.consume_patch(input, false).map(drop)
    }
    fn project_patch(&self, input: &[f64]) -> Vec<f64> {
        if let Some(kernel) = self.patch_kernel {
            self.patch.linear(&super::patch::forward(
                input,
                kernel,
                self.decoder.patch_samples,
            ))
        } else {
            self.patch.linear(input)
        }
    }
    fn consume_patch(&mut self, input: &[f64], predict: bool) -> Result<Vec<f64>> {
        if self.text_started
            || input.len() != self.decoder.config.patch_width
            || !math::all_finite(input)
        {
            return Err(Error::Value("invalid image prefix patch".into()));
        }
        self.step(self.project_patch(input), predict, None)
    }
    /// Consume a byte and return logits for its successor.
    pub fn byte(&mut self, id: u8) -> Result<Vec<f64>> {
        self.consume_byte(id, true)
    }
    /// Feed a generated byte back to the same decoder. Only the verified
    /// argmax of a supported reconstruction can retire an evidence prefix.
    /// Rebased positions never extend the caller's total context budget.
    pub fn feedback(&mut self, id: u8) -> Result<Vec<f64>> {
        if !self.failed
            && self.prior_len + self.offset < self.decoder.config.context
            && self.decision.and_then(|a| a.continuation) == Some(id)
        {
            let consumed = self.prior_len + self.offset;
            let skipped = self.deferred_rows();
            let count = self.feedback_count + 1;
            self.reset();
            self.prior_len = consumed;
            self.prior_skipped = skipped;
            self.feedback_count = count;
        }
        self.byte(id)
    }
    pub fn feedback_count(&self) -> usize {
        self.feedback_count
    }
    /// Consume a prefix byte without predicting its successor.
    pub fn prefill_byte(&mut self, id: u8) -> Result<()> {
        self.consume_byte(id, false).map(drop)
    }
    fn consume_byte(&mut self, id: u8, predict: bool) -> Result<Vec<f64>> {
        let d = self.decoder.config.width;
        let i = id as usize * d;
        let row = &self.embeddings[i..i + d];
        self.text_started = true;
        let mut scores = self.step(row.to_vec(), predict, Some(id))?;
        // Delay this byte until after the decision. The next query may
        // use it, but no token can be evidence for its own routing.
        if self.viable_roles != 0
            && self.decoder.evidence_router
            && matches!(self.route, Policy::Learned { .. })
        {
            self.source_sum.resize(d, 0.);
            for (u, v) in self.source_sum.iter_mut().zip(row) {
                *u += v;
            }
        }
        self.retain_span(&[id]);
        if let Some(suffix) = &self.decoder.suffix {
            suffix.append(&mut self.suffix_bytes, &[id]);
            if predict && !self.decision.is_some_and(|d| d.merged) {
                self.failed = true;
                self.suffix_read = suffix.adjust(&self.suffix_bytes, &mut scores)?;
                self.failed = false;
            }
        }
        if predict && self.inverse.is_some() {
            self.failed = true;
            self.try_inverse(&mut scores)?;
            self.failed = false;
        }
        if let (Some(profile), Some(act)) = (&self.decoder.continuation, &mut self.decision) {
            act.continuation = profile.propose(act, &scores);
        }
        Ok(scores)
    }
    /// Most recent main-path cache contribution. None on a prefill or slot merge.
    pub fn suffix_read(&self) -> Option<super::SuffixRead> {
        self.suffix_read
    }
    pub fn decision(&self) -> Option<Decision> {
        self.decision
    }
    fn step(&mut self, mut x: Vec<f64>, predict: bool, token: Option<u8>) -> Result<Vec<f64>> {
        if self.failed || self.prior_len + self.offset >= self.decoder.config.context {
            return Err(Error::Value("session exhausted or invalidated".into()));
        }
        // A failed numerical check may leave some layers updated. Never
        // continue from a partially advanced prefix.
        self.failed = true;
        let deferred = self.delay != 0 && self.offset == self.delay && predict;
        if self.delay != 0 && !deferred {
            self.materialize()?;
            if self.viable_roles == 0 {
                self.clear_evidence();
            }
        }
        if let Some(e) = &mut self.inverse {
            if let Some(id) = token {
                e.append(&[], &[id], x.len());
            } else {
                e.append(&x, &[], x.len());
            }
        }
        let base = self.offset * x.len();
        let positions = self.positions;
        let retain = self.viable_roles != 0
            && self.decoder.config.mixer.workspace().is_some()
            && !matches!(self.route, Policy::Off);
        if self.decoder.context_router && matches!(self.route, Policy::Learned { .. }) {
            self.source_sum.resize(x.len(), 0.);
            for (u, v) in self.source_sum.iter_mut().zip(&x) {
                *u += v;
            }
        }
        let linked = self.decoder.rule == super::WriteRule::Linked;
        if retain && linked && token.is_none() {
            if !self.images.is_empty() {
                self.images.extend_from_slice(&x);
            }
            self.prefix.extend_from_slice(&x);
        }
        for (i, v) in x.iter_mut().enumerate() {
            *v += positions[base + i];
        }
        if retain {
            if !math::all_finite(&x) {
                return Err(Error::NonFinite("prefix embedding".into()));
            }
            if let Some(id) = token {
                self.pending_bytes.push(id);
            } else if !linked {
                self.prefix.extend_from_slice(&x);
            }
        }
        if deferred {
            self.suffix_read = None;
            let logits = self.answer_deferred(&mut x)?;
            if !math::all_finite(&logits) {
                return Err(Error::NonFinite("deferred logits".into()));
            }
            self.offset += 1;
            self.failed = false;
            return Ok(logits);
        }
        // On prefill, only the cache update in the final layer can
        // affect future steps. Do not pay for its row-wise residuals.
        let depth = self.layers.len();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.step(
                &mut x,
                predict || i + 1 < depth,
                &mut self.buffers,
                self.offset,
            )?;
        }
        self.decision = None;
        self.suffix_read = None;
        if !math::all_finite(&x) {
            return Err(Error::NonFinite("stream hidden state".into()));
        }
        let logits = if !predict {
            Vec::new()
        } else {
            let query = self.norm.norm(&x);
            let scores = if let Some(s) = self.decoder.config.mixer.workspace() {
                let (scores, decision) = self.route_output(&x, query, s)?;
                self.decision = Some(decision);
                self.queried = true;
                scores
            } else {
                self.head.linear(&query)
            };
            if !math::all_finite(&scores) {
                return Err(Error::NonFinite("stream logits".into()));
            }
            scores
        };
        self.offset += 1;
        self.failed = false;
        Ok(logits)
    }

    fn route_output(
        &mut self,
        x: &[f64],
        mut query: Vec<f64>,
        s: usize,
    ) -> Result<(Vec<f64>, Decision)> {
        // The learned policy and the Always/Off controls need just ONE
        // vocabulary projection. Only the margin ablations score both.
        let mut decision = Decision::default();
        let mut local = None;
        let mut context = Vec::new();
        let mut partition = None;
        let open = match self.route {
            Policy::Off => false,
            Policy::Always => true,
            Policy::Learned { .. }
                if self.viable_roles == 0 || self.decoder.covered(self.offset) =>
            {
                false
            }
            // A text-only linked bank needs at least two *past* bytes.
            Policy::Learned { .. }
                if self.decoder.text_evidence
                    && self.previous_key.is_empty()
                    && self.pending_bytes.len() < 3 =>
            {
                false
            }
            Policy::Learned { cost } => {
                if let Some(p) = self.decoder.spans.as_ref().filter(|p| p.prior()) {
                    partition = p.transfer(&self.span_bytes);
                    decision.role_gain = partition
                        .as_ref()
                        .and_then(|plan| p.prior_gain(plan, self.pending_bytes.last().copied()));
                    if p.supported_only() && decision.role_gain.is_none() {
                        return Ok((self.head.linear(&query), decision));
                    }
                }
                if !self.source_sum.is_empty() {
                    context = super::routing::normalized_sum(&self.source_sum)?;
                    if !self.decoder.evidence_router {
                        query.extend_from_slice(&context);
                    }
                }
                let router_input = if self.decoder.evidence_router {
                    &context
                } else {
                    &query
                };
                let gain = self.readout.as_ref().unwrap().utility.score(router_input)?;
                query.truncate(x.len());
                let gain = decision.role_gain.map_or(gain, |x| gain.max(x));
                decision.expected_gain = Some(gain);
                gain > cost
            }
            Policy::Checked | Policy::Adaptive { .. } => {
                let scores = self.head.linear(&query);
                let margin = gap(&scores)?;
                decision.local_gap = Some(margin);
                local = Some(scores);
                !matches!(self.route, Policy::Adaptive{gap} if margin>=gap)
            }
        };
        if !open {
            return Ok((local.unwrap_or_else(|| self.head.linear(&query)), decision));
        }
        decision.slot_count = s;
        decision.concept = self.image_hypothesis()?;
        let mut permutation = None;
        let (hidden, accepted) =
            match self.recompose(Some((x, &query)), &mut decision, partition)? {
                Some(v) => {
                    permutation = v.permutation;
                    (v.hidden, Some(v.gain))
                }
                None if decision.ambiguous && matches!(self.route, Policy::Learned { .. }) => {
                    if decision.reads == 0 && decision.concept.is_none() {
                        decision.slot_count = 0;
                    }
                    return Ok((self.head.linear(&query), decision));
                }
                None => {
                    if let Some((roles, symbol)) = self.decoder.roles(self.span_bytes.len()).zip(
                        decision
                            .concept
                            .or_else(|| self.pending_bytes.last().copied()),
                    ) {
                        (
                            self.read_roles(
                                &self.span_bytes,
                                symbol,
                                roles,
                                self.span_bytes.len(),
                                &mut decision,
                            )?,
                            None,
                        )
                    } else {
                        let pending = self.pending_sources(x.len());
                        // A delayed key is cached at the first source, without a value write.
                        let first_key =
                            self.decoder.rule.binds_next() && self.previous_key.is_empty();
                        decision.slot_writes += s * pending.saturating_sub(usize::from(first_key));
                        let depth = self.decoder.depth(self.span_bytes.len(), false);
                        decision.reads += depth;
                        (
                            self.reconstruct(x, &query, s, decision.concept, depth)?,
                            None,
                        )
                    }
                }
            };
        if let Some(base) = local {
            let scores = self.head.project(&hidden, permutation);
            let margin = gap(&scores)?;
            decision.candidate_gap = Some(margin);
            decision.merged = margin > decision.local_gap.unwrap();
            return Ok((if decision.merged { scores } else { base }, decision));
        }
        decision.merged = true;
        if matches!(self.route, Policy::Learned { .. }) {
            let verify = &self.readout.as_ref().unwrap().verify;
            let gain = if let Some(verified) = accepted {
                verified
            } else if self.decoder.evidence_router {
                context.extend_from_slice(&hidden);
                verify.score(&context)?
            } else {
                query.extend_from_slice(&hidden);
                query.extend_from_slice(&context);
                let gain = verify.score(&query)?;
                query.truncate(x.len());
                gain
            };
            decision.verified_gain = Some(gain);
            decision.merged = gain > 0.;
        }
        Ok((
            if decision.merged {
                self.head.project(&hidden, permutation)
            } else {
                self.head.linear(&query)
            },
            decision,
        ))
    }

    fn pending_sources(&self, d: usize) -> usize {
        let images = if self.decoder.text_evidence {
            0
        } else {
            self.prefix.len() / d
        };
        (images + self.pending_bytes.len()).saturating_sub(1)
    }

    fn image_hypothesis(&self) -> Result<Option<u8>> {
        if !self.decoder.concept_query {
            return Ok(None);
        }
        let images = if self.images.is_empty() {
            &self.prefix
        } else {
            &self.images
        };
        let d = self.decoder.config.width;
        let Some(&current) = self.pending_bytes.last() else {
            return Ok(None);
        };
        if images.is_empty() || self.offset <= images.len() / d {
            return Ok(None);
        }
        let mut view = self.decoder.routed_session(Policy::Off)?;
        for patch in images.chunks_exact(d) {
            view.step(patch.to_vec(), false, None)?;
        }
        let scores = view.byte(current)?;
        Ok(Some(super::concept::winner(&scores)))
    }

    // Catch up exactly once on pending embeddings. The current position
    // remains pending until a later query. The bank only summarizes source
    // embeddings, never a rejected hypothesis or a model output.
    fn reconstruct(
        &mut self,
        x: &[f64],
        query: &[f64],
        s: usize,
        concept: Option<u8>,
        depth: usize,
    ) -> Result<Vec<f64>> {
        let Readout {
            norm, key, content, ..
        } = self.readout.as_ref().unwrap();
        let d = x.len();
        let pending = self.pending_sources(d);
        let image_query = self.decoder.text_evidence && self.pending_bytes.is_empty();
        let bank = &mut self.bank;
        bank.resize(s * d, 0.);
        if self.decoder.rule != super::WriteRule::Gated {
            self.log_mass.resize(s, f64::NEG_INFINITY);
        }
        let patches = if self.decoder.text_evidence {
            0
        } else {
            self.prefix.len() / d
        };
        let mut scratch = Vec::new();
        let transition = self.decoder.rule.binds_next();
        let linked = self.decoder.rule == super::WriteRule::Linked;
        let mut query_prior = Vec::new();
        let end = pending + usize::from(transition);
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        let start = if linked
            && !self.queried
            && pending >= 8
            && super::workspace::pool::supported(end, s, d)
        {
            // No prior query can have created a bank. Initialize all
            // linked writes with one masked prefix reduction. The current
            // key is a query prior, never one of the stored successors.
            use cra_accelerate::{Op::*, product};
            let mut h = Vec::with_capacity(end * d);
            for row in self.prefix[..patches * d].chunks_exact(d) {
                norm.append_norm(row, &mut h);
            }
            for &id in &self.pending_bytes {
                let at = id as usize * d;
                norm.append_norm(&self.embeddings[at..at + d], &mut h);
            }
            let shape = || Error::Shape("prefix projection".into());
            let mut keys =
                product(&h, Plain, key.weight, Transpose, end, s, d).ok_or_else(shape)?;
            for row in keys.chunks_exact_mut(s) {
                for (v, b) in row.iter_mut().zip(key.bias) {
                    *v += b;
                }
            }
            if !math::all_finite(&keys) {
                return Err(Error::NonFinite("slot key".into()));
            }
            let n = pending - 1;
            let mut probs = vec![0.; n * s];
            super::workspace::links::weights(
                &keys[..n * s],
                s,
                self.decoder.rule,
                &mut probs,
                Some(&mut self.log_mass),
            )?;
            let values =
                product(&probs, Plain, &h[d..pending * d], Plain, s, d, n).ok_or_else(shape)?;
            if !math::all_finite(&values) {
                return Err(Error::NonFinite("slot projection".into()));
            }
            bank.copy_from_slice(&values);
            self.previous_key
                .extend_from_slice(&keys[n * s..pending * s]);
            query_prior.extend_from_slice(&keys[pending * s..]);
            end
        } else {
            0
        };
        #[cfg(not(all(feature = "accelerate", target_os = "macos")))]
        let start = 0;
        for i in start..end {
            let row = if image_query {
                &self.prefix[self.prefix.len() - d..]
            } else if i < patches {
                &self.prefix[i * d..(i + 1) * d]
            } else {
                let pos = (self.offset - pending + i) * d;
                let base = self.pending_bytes[i - patches] as usize * d;
                if linked {
                    &self.embeddings[base..base + d]
                } else {
                    scratch.resize(d, 0.);
                    for (c, x) in scratch.iter_mut().enumerate() {
                        *x = self.embeddings[base + c] + self.positions[pos + c];
                    }
                    &scratch
                }
            };
            let h = norm.norm(row);
            let mut k = key.linear(&h);
            if !math::all_finite(&k) {
                return Err(Error::NonFinite("slot key".into()));
            }
            if transition {
                if i == pending {
                    query_prior = k;
                    break;
                }
                std::mem::swap(&mut self.previous_key, &mut k);
                if k.is_empty() {
                    continue;
                }
            }
            let v = if linked {
                h
            } else {
                content.as_ref().unwrap().linear(&h)
            };
            if !math::all_finite(&v) {
                return Err(Error::NonFinite("slot projection".into()));
            }
            let source = self.offset - pending + i;
            for (i, (state, a)) in bank.chunks_exact_mut(d).zip(k).enumerate() {
                let w = match self.decoder.rule {
                    super::WriteRule::Gated => math::sigmoid(a),
                    super::WriteRule::Salient
                    | super::WriteRule::Anchored
                    | super::WriteRule::Transition
                    | super::WriteRule::Linked => super::workspace::normalized_gate(
                        &mut self.log_mass[i],
                        a + self.decoder.rule.bias(source, i),
                    ),
                };
                for (z, &val) in state.iter_mut().zip(&v) {
                    *z += w * (val - *z);
                }
            }
        }
        if let Some(&current) = self.pending_bytes.last() {
            if self.decoder.concept_query && self.images.is_empty() {
                std::mem::swap(&mut self.images, &mut self.prefix);
            }
            self.prefix.clear();
            self.pending_bytes.clear();
            self.pending_bytes.push(current);
        } else if !image_query {
            if self.decoder.concept_query && self.images.is_empty() {
                self.images.extend_from_slice(&self.prefix);
            }
            self.prefix.copy_within(pending * d.., 0);
            self.prefix.truncate(d);
        }
        let mut state = x.to_vec();
        let mut normalized = query.to_vec();
        let blend = self.decoder.query_blend;
        if blend > 0. || concept.is_some() {
            let current = if let Some(id) = concept.or_else(|| self.pending_bytes.last().copied()) {
                let at = id as usize * d;
                &self.embeddings[at..at + d]
            } else {
                &self.prefix[self.prefix.len() - d..]
            };
            let symbol = norm.norm(current);
            if concept.is_some() {
                query_prior = key.linear(&symbol);
            }
            if blend > 0. {
                for (z, v) in state.iter_mut().zip(symbol) {
                    *z = (1. - blend) * *z + blend * v;
                }
                normalized = self.norm.norm(&state);
            }
        }
        self.finish_read(
            roles::Memory::Dense(&self.bank),
            state,
            normalized,
            query_prior,
            concept.is_some() && blend == 0.,
            depth,
        )
    }

    fn finish_read(
        &self,
        bank: roles::Memory<'_>,
        mut state: Vec<f64>,
        mut normalized: Vec<f64>,
        mut query_prior: Vec<f64>,
        address_only: bool,
        depth: usize,
    ) -> Result<Vec<f64>> {
        let r = self.readout.as_ref().unwrap();
        let linked = self.decoder.rule == super::WriteRule::Linked;
        let d = state.len();
        let mut links = Vec::new();
        for hop in 0..depth {
            let address = if address_only && hop == 0 {
                query_prior.clone()
            } else {
                let mut address = r.query.linear(&normalized);
                if hop == 0 || linked {
                    for (x, p) in address.iter_mut().zip(&query_prior) {
                        *x += p;
                    }
                }
                address
            };
            let q = math::softmax_forward(&address)?;
            let mut read = vec![0.; d];
            bank.read(&q, &mut read, &mut links);
            if linked && hop + 1 < depth {
                query_prior = r.key.linear(&read);
            }
            normalized = self.apply_read(&mut state, normalized, read)?;
        }
        Ok(normalized)
    }

    /// The same residual update after an ordinary slot read or its
    /// value-independent, exactly factorized one-step equivalent.
    fn apply_read(
        &self,
        state: &mut [f64],
        mut normalized: Vec<f64>,
        mut read: Vec<f64>,
    ) -> Result<Vec<f64>> {
        let r = self.readout.as_ref().unwrap();
        if self.decoder.rule == super::WriteRule::Linked {
            if let Some(content) = &r.content {
                read = content.linear(&read);
            }
        }
        let delta = r.output.linear(&read);
        normalized.extend(read);
        let gate = r.gate.linear(&normalized);
        if !math::all_finite(&gate) {
            return Err(Error::NonFinite("slot gate".into()));
        }
        if self.decoder.compact {
            let gain = math::sigmoid(gate[0]);
            for (z, v) in state.iter_mut().zip(delta) {
                *z += gain * v;
            }
        } else {
            for ((z, g), v) in state.iter_mut().zip(gate).zip(delta) {
                *z += math::sigmoid(g) * v;
            }
        }
        Ok(self.norm.norm(state))
    }
}

impl Decoder {
    pub fn routed_session(&self, policy: Policy) -> Result<Session<'_>> {
        if self.config.mixer.workspace().is_none()
            && !(self.inverse.is_some() && matches!(policy, Policy::Off | Policy::Learned { .. }))
        {
            return Err(Error::Config("routing requires adaptive weights".into()));
        }
        policy.validate()?;
        let mut session = self.session();
        session.route = policy;
        if !matches!(policy, Policy::Learned { .. }) {
            session.inverse = None;
        }
        Ok(session)
    }

    /// Only selected positions incur a head or routing decision. Repeated
    /// requests for the same position reuse its answer.
    pub fn routed(&self, batch: &Batch, policy: Policy) -> Result<Routed> {
        let (b, p, l) = self.dimensions(batch)?;
        let w = self.config.patch_width;
        let mut targets = vec![Vec::new(); p + l];
        for (i, &j) in batch.positions.iter().enumerate() {
            targets[j].push(i);
        }
        let n = batch.positions.len();
        let mut logits = Tensor::zeros(vec![b * n, 256])?;
        let mut decisions = Vec::with_capacity(b * n);
        let mut inverse_reads = vec![None; b * n];
        for i in 0..b {
            let mut session = self.routed_session(policy)?;
            let mut row = vec![None; n];
            for (j, dest) in targets.iter().enumerate() {
                let scores = if j < p {
                    let a = (i * p + j) * w;
                    session.consume_patch(
                        &batch.patches.as_ref().unwrap().data()[a..a + w],
                        !dest.is_empty(),
                    )?
                } else {
                    session.consume_byte(batch.text[i * l + j - p], !dest.is_empty())?
                };
                for &k in dest {
                    let a = (i * n + k) * 256;
                    logits.data_mut()[a..a + 256].copy_from_slice(&scores);
                    row[k] = Some(session.decision().unwrap_or_default());
                    inverse_reads[i * n + k] = session.inverse_read();
                }
            }
            decisions.extend(row.into_iter().map(Option::unwrap));
        }
        Ok(Routed {
            logits,
            decisions,
            inverse_reads,
        })
    }
}
