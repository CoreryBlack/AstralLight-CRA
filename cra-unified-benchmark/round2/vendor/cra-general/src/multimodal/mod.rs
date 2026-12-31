//! Experimental shared image-prefix / byte decoder. Raw patches get one
//! trainable projection. All residual blocks and the 256-way output are shared.
//! Slots are sample-local gated prefix summaries, not the fixed CRA pair grid.
mod activation;
#[cfg(all(feature = "accelerate", target_os = "macos"))]
mod attention;
pub use activation::Activation;
mod bilinear;
mod concept;
mod continuation;
mod dual;
mod filter;
mod inverse;
pub use inverse::InverseMode;
mod knowledge;
mod kv;
mod lag;
mod loss;
pub use loss::PairLoss;
pub mod observation;
pub mod planning;
pub use knowledge::Knowledge;
mod direct;
pub(crate) mod mix;
pub(crate) mod patch;
mod routing;
mod spans;
pub use direct::RoleUpdate;
mod stream;
mod suffix;
pub use suffix::SuffixRead;
mod trace;
pub mod waveform;
pub(crate) mod workspace;
use crate::optim::{AdamW, AdamWConfig};
use crate::rng::{SplitMix64, fnv1a64};
use crate::tape::{
    Check::Full,
    ops_elementwise::{add, gelu, sigmoid, softmax},
    ops_index::{gather_rows, reshape},
    ops_layernorm::layer_norm,
    ops_linear::linear,
};
use crate::{Error, NodeId, Result, Tape, Tensor, Weights, math};
pub use routing::{Decision, Policy, ProbeStats, Routed, Utility};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub use stream::{InverseRead, PreparedDecoder, Session};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Mixer {
    Slots(usize),
    /// Two causal neighbours per layer, plus optional scratch slots at readout.
    Adaptive(usize),
    /// Read a learned mixture of the preceding window of values. A zero
    /// slot count disables the optional second, reconstructive exit.
    Lag {
        window: usize,
        heads: usize,
        slots: usize,
    },
    /// A fast path with delayed gated updates and optional reconstruction.
    Trace {
        heads: usize,
        slots: usize,
    },
    /// Two time scales per group, with optional reconstruction at readout.
    Dual {
        groups: usize,
        slots: usize,
    },
    /// Write normalized channels directly into the two time scales.
    /// Only the readout mixes the carried values across channels.
    Carry {
        groups: usize,
        slots: usize,
    },
    /// Carry plus an independently learned, finite impulse response
    /// filter per channel. No pairwise attention or fixed image stride.
    Filtered {
        groups: usize,
        window: usize,
        slots: usize,
    },
    /// Share write rates within a group but choose the two time scales
    /// independently for subgroups of its channels. The finite filter
    /// adds local detail in parallel with the read.
    Selective {
        groups: usize,
        read_groups: usize,
        window: usize,
        slots: usize,
    },
    /// Selective with three diagonal interactions among current input,
    /// recurrent read and finite filter output. All start at zero.
    Bilinear {
        groups: usize,
        read_groups: usize,
        window: usize,
        slots: usize,
    },
    Transformer(usize),
    /// Full causal attention with a geometric range of distance penalties.
    Relative(usize),
    /// Matched control. Use the same optional reconstruction readout on
    /// distance-biased attention as on the recurrent and local backbones.
    RelativeSlots {
        heads: usize,
        slots: usize,
    },
}

impl Mixer {
    fn identity_values(self) -> bool {
        matches!(
            self,
            Self::Carry { .. }
                | Self::Filtered { .. }
                | Self::Selective { .. }
                | Self::Bilinear { .. }
        )
    }
    fn interaction_rows(self) -> usize {
        if matches!(self, Self::Bilinear { .. }) {
            3
        } else {
            0
        }
    }
    fn filter_window(self) -> Option<usize> {
        match self {
            Self::Filtered { window, .. }
            | Self::Selective { window, .. }
            | Self::Bilinear { window, .. } => Some(window),
            _ => None,
        }
    }
    fn distance_slopes(self, heads: usize) -> Vec<f64> {
        (0..heads)
            .map(|i| {
                if matches!(self, Self::Relative(_) | Self::RelativeSlots { .. }) {
                    // One near head; interpolate log-linearly down to 1/64.
                    (-6. * i as f64 / (heads - 1).max(1) as f64).exp2()
                } else {
                    0.
                }
            })
            .collect()
    }
    /// Optional reconstruction capacity, separate from causal mixer state.
    pub fn workspace(self) -> Option<usize> {
        match self {
            Mixer::Adaptive(s) => Some(s),
            Mixer::Lag { slots, .. }
            | Mixer::Trace { slots, .. }
            | Mixer::Dual { slots, .. }
            | Mixer::Carry { slots, .. }
            | Mixer::Filtered { slots, .. }
            | Mixer::Selective { slots, .. }
            | Mixer::Bilinear { slots, .. }
            | Mixer::RelativeSlots { slots, .. }
                if slots > 0 =>
            {
                Some(slots)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Config {
    pub mixer: Mixer,
    pub width: usize,
    pub ff: usize,
    pub layers: usize,
    pub patch_width: usize,
    pub context: usize,
}

/// Equal-length examples. Patches are [B,P,patch_width], followed by text
/// [B,L] in row-major order. Select any positions in the combined prefix.
/// The caller supplies *next* byte targets, never the byte at that position.
pub struct Batch {
    pub size: usize,
    pub patches: Option<Tensor>,
    pub text: Vec<u8>,
    pub positions: Vec<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WriteRule {
    /// Gated update with trainable time scales.
    #[default]
    Gated,
    /// Per-slot softmax over past source positions.
    Salient,
    /// Give every slot a distinct early source prior. Later salient
    /// evidence may still replace it. No task or label is consulted.
    Anchored,
    /// Store a source under its predecessor's address, and reuse the
    /// current source address as an additive prior for the initial read.
    Transition,
    /// Store normalized successor embeddings under position-independent
    /// keys. A retrieved successor can be addressed again with the very
    /// same key map. Value projection happens per read, not per source.
    Linked,
}

impl WriteRule {
    fn binds_next(self) -> bool {
        matches!(self, Self::Transition | Self::Linked)
    }
    fn bias(self, row: usize, slot: usize) -> f64 {
        if self == Self::Anchored && row == slot {
            7. * std::f64::consts::LN_2
        } else {
            0.
        }
    }
}

#[derive(Clone)]
pub struct Decoder {
    config: Config,
    patch_samples: usize,
    activation: Activation,
    salient_groups: usize,
    ordered_writes: bool,
    filter_lags: Vec<usize>,
    rule: WriteRule,
    coverage_guard: bool,
    context_router: bool,
    compact: bool,
    concept_query: bool,
    query_blend: f64,
    text_evidence: bool,
    evidence_router: bool,
    spans: Option<spans::Profile>,
    continuation: Option<continuation::Profile>,
    inverse: Option<inverse::Profile>,
    suffix: Option<suffix::Calibration>,
    route_cost: Option<f64>,
    reads: usize,
    weights: Weights,
}
pub struct Trainer {
    decoder: Decoder,
    optimizer: AdamW,
    last_probe: Option<ProbeStats>,
}
type Nodes = BTreeMap<String, NodeId>;
struct Graph {
    tape: Tape,
    inputs: NodeId,
    params: Nodes,
    logits: NodeId,
    features: NodeId,
    route_inputs: Option<(NodeId, usize, Vec<u32>)>,
    /// Patch rows skipped by the evidence-only router, if enabled.
    evidence_after: Option<usize>,
}

fn zero(x: &usize) -> bool {
    *x == 0
}
#[derive(Serialize, Deserialize)]
struct Snapshot {
    version: u32,
    #[serde(default, skip_serializing_if = "zero")]
    patch_samples: usize,
    #[serde(default, skip_serializing_if = "zero")]
    salient_groups: usize,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    ordered_writes: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    filter_lags: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    suffix: Option<suffix::Calibration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    continuation: Option<continuation::Profile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    inverse: Option<inverse::Profile>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    spans: Option<spans::Profile>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    tied_embeddings: bool,
    #[serde(default, skip_serializing_if = "Activation::default_choice")]
    activation: Activation,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    coverage_guard: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    context_router: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    compact: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    concept_query: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    query_blend: Option<f64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    text_evidence: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    evidence_router: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rule: Option<WriteRule>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    route_cost: Option<f64>,
    config: Config,
    values: BTreeMap<String, Vec<f64>>,
}

impl Snapshot {
    // A single canonical schema decision for both export and restore.
    fn expected_version(&self) -> u32 {
        if self
            .inverse
            .as_ref()
            .is_some_and(inverse::Profile::has_readouts)
        {
            25
        } else if self.inverse.is_some() {
            24
        } else if !self.filter_lags.is_empty() {
            23
        } else if self.ordered_writes {
            22
        } else if self
            .spans
            .as_ref()
            .is_some_and(|s| s.anonymous_chains || !s.background.is_empty())
        {
            21
        } else if self.spans.as_ref().is_some_and(spans::Profile::renaming) {
            20
        } else if self
            .suffix
            .as_ref()
            .is_some_and(suffix::Calibration::counts)
        {
            19
        } else if self
            .spans
            .as_ref()
            .is_some_and(spans::Profile::supported_only)
        {
            18
        } else if let Some(profile) = &self.continuation {
            if profile.has_bands() { 17 } else { 16 }
        } else if self.patch_samples > 0 {
            15
        } else if self
            .suffix
            .as_ref()
            .is_some_and(suffix::Calibration::concentration)
        {
            14
        } else if self.spans.as_ref().is_some_and(spans::Profile::prior) {
            13
        } else if self.spans.as_ref().is_some_and(spans::Profile::flexible) {
            12
        } else if self.salient_groups > 0 {
            11
        } else if self.spans.as_ref().is_some_and(spans::Profile::adaptive) {
            10
        } else if self.suffix.is_some() {
            9
        } else if self.spans.as_ref().is_some_and(spans::Profile::sparse) {
            8
        } else if self.spans.as_ref().is_some_and(spans::Profile::grouping) {
            7
        } else if self.spans.is_some() {
            6
        } else if self.tied_embeddings {
            5
        } else if self.evidence_router {
            4
        } else if self.concept_query
            || self.text_evidence
            || self.query_blend.is_some()
            || !self.activation.default_choice()
        {
            3
        } else if self.context_router
            || self.coverage_guard
            || self.route_cost.is_some()
            || self.reads.is_some()
            || self.rule.is_some()
        {
            2
        } else {
            1
        }
    }
}

impl Config {
    /// Largest past offset reachable via the local causal mixer.
    /// Recurrent and full-attention mixers have no finite cut-off.
    pub fn local_radius(self) -> Option<usize> {
        match self.mixer {
            Mixer::Lag { window, .. } => Some(window.saturating_mul(self.layers)),
            Mixer::Adaptive(_) => Some(2 * self.layers),
            _ => None,
        }
    }
    pub fn validate(self) -> Result<()> {
        self.schema().map(drop)
    }

    fn schema(self) -> Result<BTreeMap<String, Vec<usize>>> {
        self.route_schema(false, false)
    }
    fn route_schema(
        self,
        context_router: bool,
        compact: bool,
    ) -> Result<BTreeMap<String, Vec<usize>>> {
        if context_router && self.mixer.workspace().is_none() {
            return Err(Error::Config("context router requires a workspace".into()));
        }
        let d = self.width;
        if [d, self.ff, self.layers, self.patch_width, self.context].contains(&0)
            || self.layers > 128
            || self.context > u32::MAX as usize
        {
            return Err(Error::Config("invalid multimodal dimensions".into()));
        }
        let q = match self.mixer {
            Mixer::Slots(s) | Mixer::Adaptive(s) if s > 0 => s,
            Mixer::Trace { heads, .. }
            | Mixer::Dual { groups: heads, .. }
            | Mixer::Carry { groups: heads, .. }
            | Mixer::Filtered { groups: heads, .. }
                if heads > 0 && d % heads == 0 =>
            {
                heads
            }
            Mixer::Selective {
                groups,
                read_groups,
                ..
            }
            | Mixer::Bilinear {
                groups,
                read_groups,
                ..
            } if groups > 0
                && read_groups > 0
                && read_groups % groups == 0
                && d % read_groups == 0 =>
            {
                read_groups
            }
            Mixer::Transformer(h)
            | Mixer::Relative(h)
            | Mixer::RelativeSlots {
                heads: h,
                slots: 1..,
            } if h > 0 && d % h == 0 => d,
            Mixer::Lag { window, heads, .. }
                if heads > 0 && d % heads == 0 && (2..=self.context).contains(&window) =>
            {
                heads
                    .checked_mul(window)
                    .ok_or_else(|| Error::Overflow("lag projection".into()))?
            }
            _ => return Err(Error::Config("invalid slots or attention heads".into())),
        };
        let k = match self.mixer {
            Mixer::Lag { heads, .. } => heads,
            Mixer::Dual { groups, .. }
            | Mixer::Carry { groups, .. }
            | Mixer::Filtered { groups, .. }
            | Mixer::Selective { groups, .. }
            | Mixer::Bilinear { groups, .. } => groups
                .checked_mul(2)
                .ok_or_else(|| Error::Overflow("dual write projection".into()))?,
            _ => q,
        };
        let mut shapes = BTreeMap::new();
        shapes.insert("bytes".into(), vec![256, d]);
        shapes.insert("position".into(), vec![self.context, d]);
        let mut pair = |name: &str, n: usize, m: Option<usize>| {
            shapes.insert(format!("{name}.weight"), m.map_or(vec![n], |m| vec![n, m]));
            shapes.insert(format!("{name}.bias"), vec![n]);
        };
        pair("patch", d, Some(self.patch_width));
        for i in 0..self.layers {
            if !matches!(self.mixer, Mixer::Adaptive(_)) {
                pair(&format!("{i}.query"), q, Some(d));
                pair(&format!("{i}.address"), k, Some(d));
            }
            for (key, n, m) in [
                ("norm1", d, None),
                ("content", d, Some(d)),
                ("out", d, Some(d)),
                ("norm2", d, None),
                ("expand", self.ff, Some(d)),
                ("contract", d, Some(self.ff)),
            ] {
                if key != "content" || !self.mixer.identity_values() {
                    pair(&format!("{i}.{key}"), n, m);
                }
            }
        }
        if let Some(s) = self.mixer.workspace() {
            let extra = usize::from(context_router);
            pair(
                "utility",
                1,
                Some(
                    d.checked_mul(1 + extra)
                        .ok_or_else(|| Error::Shape("utility width".into()))?,
                ),
            );
            pair(
                "verify",
                1,
                Some(
                    d.checked_mul(2 + extra)
                        .ok_or_else(|| Error::Shape("verify width".into()))?,
                ),
            );
            pair("rec.norm", d, None);
            pair("rec.query", s, Some(d));
            pair("rec.address", s, Some(d));
            if !compact {
                pair("rec.content", d, Some(d));
            }
            pair("rec.out", d, Some(d));
            pair(
                "rec.gate",
                if compact { 1 } else { d },
                Some(
                    d.checked_mul(2)
                        .ok_or_else(|| Error::Shape("gate width".into()))?,
                ),
            );
        }
        pair("final", d, None);
        pair("head", 256, Some(d));
        if let Some(window) = self.mixer.filter_window() {
            if window == 0 || window >= self.context {
                return Err(Error::Config(
                    "filter requires a lag inside the context".into(),
                ));
            }
            for i in 0..self.layers {
                let rows = window
                    .checked_add(self.mixer.interaction_rows())
                    .ok_or_else(|| Error::Overflow("filter rows".into()))?;
                shapes.insert(format!("{i}.filter.weight"), vec![rows, d]);
            }
        }
        for shape in shapes.values() {
            crate::tensor::numel(shape)?;
        }
        Ok(shapes)
    }
}

impl Decoder {
    pub fn new(config: Config, seed: u64) -> Result<Self> {
        Self::initialized(config, seed, 1., 1.)
    }
    /// Scale only initial position values and residual output matrices.
    /// Both parameters disappear into the weights before the first update.
    pub fn initialized(
        config: Config,
        seed: u64,
        position_scale: f64,
        residual_scale: f64,
    ) -> Result<Self> {
        if !position_scale.is_finite()
            || position_scale < 0.
            || !residual_scale.is_finite()
            || residual_scale <= 0.
        {
            return Err(Error::Config("invalid decoder initialization scale".into()));
        }
        let mut tensors = BTreeMap::new();
        for (name, shape) in config.schema()? {
            let mut tensor = Tensor::zeros(shape.clone())?;
            if shape.len() == 2
                && !name.ends_with(".filter.weight")
                && !matches!(name.as_str(), "utility.weight" | "verify.weight")
            {
                let bound = match name.as_str() {
                    "bytes" | "position" => 0.2,
                    _ => (6. / (shape[0] + shape[1]) as f64).sqrt(),
                };
                let bound = bound
                    * if name == "position" {
                        position_scale
                    } else if (name.ends_with(".out.weight") || name.ends_with(".contract.weight"))
                        && !name.starts_with("rec.")
                    {
                        residual_scale
                    } else {
                        1.
                    };
                if !bound.is_finite() {
                    return Err(Error::NonFinite("initialization scale".into()));
                }
                let mut rng = SplitMix64::new(seed ^ fnv1a64(&name));
                for x in tensor.data_mut() {
                    *x = rng.uniform(bound);
                }
            } else if shape.len() == 1 && name.ends_with(".weight") {
                tensor.data_mut().fill(1.);
            } else if name.ends_with("address.bias")
                && !name.starts_with("rec.")
                && matches!(
                    config.mixer,
                    Mixer::Dual { .. }
                        | Mixer::Carry { .. }
                        | Mixer::Filtered { .. }
                        | Mixer::Selective { .. }
                        | Mixer::Bilinear { .. }
                )
            {
                for pair in tensor.data_mut().chunks_exact_mut(2) {
                    pair.copy_from_slice(&[1., -3.]);
                }
            } else if name.ends_with("address.bias")
                && (matches!(config.mixer, Mixer::Slots(_) | Mixer::Trace { .. })
                    || name.starts_with("rec."))
            {
                // A spread of initial time scales. Every gate remains trainable.
                for (i, x) in tensor.data_mut().iter_mut().enumerate() {
                    *x = 1. - 4. * i as f64 / (shape[0] - 1).max(1) as f64;
                }
            }
            tensors.insert(name, tensor);
        }
        Ok(Self {
            config,
            patch_samples: 0,
            continuation: None,
            inverse: None,
            context_router: false,
            evidence_router: false,
            spans: None,
            suffix: None,
            activation: Activation::Gelu,
            salient_groups: 0,
            ordered_writes: false,
            filter_lags: vec![],
            compact: false,
            query_blend: 0.,
            text_evidence: false,
            concept_query: false,
            rule: WriteRule::Gated,
            coverage_guard: false,
            route_cost: None,
            reads: 1,
            weights: Weights::from_tensors(tensors),
        })
    }
    /// Condition both stop-gradient regressions on the causal sum of
    /// unpositioned source embeddings as well as the final hidden state.
    /// The extra coefficients start at zero. The vocabulary head and both
    /// candidate outputs are unaffected by this operation.
    pub fn with_context_router(mut self, enabled: bool) -> Result<Self> {
        if enabled && self.evidence_router {
            return Err(Error::Config("choose one routing context".into()));
        }
        if enabled != self.context_router {
            let shapes = self.config.route_schema(enabled, self.compact)?;
            for name in ["utility.weight", "verify.weight"] {
                let w = self
                    .weights
                    .tensor_mut(name)
                    .ok_or_else(|| Error::Config("missing routing head".into()))?;
                let mut data = w.data().to_vec();
                data.resize(shapes[name][1], 0.);
                *w = Tensor::from_vec(shapes[name].clone(), data)?;
            }
            self.context_router = enabled;
        }
        Ok(self)
    }
    pub fn context_router(&self) -> bool {
        self.context_router
    }

    /// Persist the cost threshold with the model so reload and online
    /// decoding apply exactly the policy evaluated during development.
    pub fn with_route_cost(mut self, cost: f64) -> Result<Self> {
        if self.config.mixer.workspace().is_none() {
            return Err(Error::Config("route cost requires reconstruction".into()));
        }
        Policy::Learned { cost }.validate()?;
        self.route_cost = Some(cost);
        Ok(self)
    }
    /// Re-evaluate the read weights after merging each tentative residual.
    /// The frozen prefix is written once regardless of the read count.
    pub fn with_reconstruction_reads(mut self, reads: usize) -> Result<Self> {
        if !(1..=128).contains(&reads) || (reads > 1 && self.config.mixer.workspace().is_none()) {
            return Err(Error::Config("invalid reconstruction read count".into()));
        }
        if self.adaptive_reads() && reads != self.reads {
            return Err(Error::Config(
                "disable adaptive reads before changing depth".into(),
            ));
        }
        self.reads = reads;
        Ok(self)
    }
    /// Suppress optional reads while every source is reachable on the
    /// bounded main path. Beyond that radius the gain estimate still decides.
    /// Explicit Always/Off controls bypass the guard for counterfactuals.
    pub fn with_coverage_guard(mut self, enabled: bool) -> Result<Self> {
        if enabled
            && (self.config.local_radius().is_none() || self.config.mixer.workspace().is_none())
        {
            return Err(Error::Config(
                "coverage requires a finite-window model with a workspace".into(),
            ));
        }
        self.coverage_guard = enabled;
        Ok(self)
    }
    pub fn coverage_guard(&self) -> bool {
        self.coverage_guard
    }
    fn covered(&self, position: usize) -> bool {
        self.coverage_guard && self.config.local_radius().is_some_and(|r| position <= r)
    }
    /// Reduce a linked read to a single value projection and one scalar
    /// gate per hop. Select this architecture before training. It drops
    /// the extra projection and keeps the first row of the previous gate.
    pub fn compact_readout(mut self) -> Result<Self> {
        if self.rule != WriteRule::Linked {
            return Err(Error::Config("compact readout needs linked writes".into()));
        }
        if self.compact {
            return Ok(self);
        }
        let schema = self
            .config
            .input_schema(self.context_router, true, self.patch_samples)?;
        let mut tensors = BTreeMap::new();
        for (name, shape) in schema {
            if name == "head.weight" && self.tied_embeddings() {
                continue;
            }
            let t = self.weights.tensor(&name).unwrap();
            let value = if shape == t.shape() {
                t.clone()
            } else {
                let n = crate::tensor::numel(&shape)?;
                Tensor::from_vec(shape, t.data()[..n].to_vec())?
            };
            tensors.insert(name, value);
        }
        self.weights = Weights::from_tensors(tensors);
        self.compact = true;
        Ok(self)
    }
    pub fn is_compact(&self) -> bool {
        self.compact
    }
    pub fn with_write_rule(mut self, rule: WriteRule) -> Result<Self> {
        if (self.compact || self.concept_query || self.query_blend > 0. || self.text_evidence)
            && rule != WriteRule::Linked
        {
            return Err(Error::Config(
                "the selected reconstruction options require linked writes".into(),
            ));
        }
        if rule != WriteRule::Gated && self.config.mixer.workspace().is_none() {
            return Err(Error::Config("write rule requires reconstruction".into()));
        }
        self.rule = rule;
        Ok(self)
    }
    pub fn write_rule(&self) -> WriteRule {
        self.rule
    }
    pub fn reconstruction_reads(&self) -> usize {
        self.reads
    }
    pub fn route_cost(&self) -> Option<f64> {
        self.route_cost
    }
    fn default_policy(&self) -> Policy {
        self.route_cost
            .map(|cost| Policy::Learned { cost })
            .unwrap_or_default()
    }
    pub fn config(&self) -> Config {
        self.config
    }
    /// Use a single parameter for both the byte lookup and the output
    /// projection. Both uses point to the same tape leaf, so their gradients
    /// are added before clipping and AdamW. The output bias stays separate.
    pub fn tie_embeddings(mut self) -> Self {
        if !self.tied_embeddings() {
            self.weights = Weights::from_tensors(
                self.weights
                    .iter()
                    .filter(|(name, _)| name.as_str() != "head.weight")
                    .map(|(name, t)| (name.clone(), t.clone()))
                    .collect(),
            );
        }
        self
    }
    pub fn tied_embeddings(&self) -> bool {
        self.weights.tensor("head.weight").is_none()
    }
    pub fn parameters(&self) -> usize {
        self.weights.iter().map(|(_, x)| x.numel()).sum::<usize>() + self.inverse_readout_size().0
    }
    pub fn trainer(self, config: AdamWConfig) -> Result<Trainer> {
        let optimizer = AdamW::new_linked(config, &self.weights)?;
        Ok(Trainer {
            decoder: self,
            optimizer,
            last_probe: None,
        })
    }
    pub fn logits(&self, batch: &Batch) -> Result<Tensor> {
        if self.config.mixer.workspace().is_some() || self.inverse.is_some() {
            return Ok(self.routed(batch, self.default_policy())?.logits);
        }
        let graph = self.graph(batch)?;
        let mut scores = graph.tape.node_value(graph.logits).clone();
        if let Some(suffix) = &self.suffix {
            for (i, row) in scores.data_mut().chunks_exact_mut(256).enumerate() {
                suffix.adjust(suffix::text_prefix(batch, i), row)?;
            }
        }
        Ok(scores)
    }
    /// Inference weights, excluding optimizer and training examples.
    pub fn to_json(&self) -> Result<String> {
        let mut snap = Snapshot {
            coverage_guard: self.coverage_guard,
            context_router: self.context_router,
            compact: self.compact,
            concept_query: self.concept_query,
            activation: self.activation,
            query_blend: (self.query_blend != 0.).then_some(self.query_blend),
            text_evidence: self.text_evidence,
            evidence_router: self.evidence_router,
            tied_embeddings: self.tied_embeddings(),
            spans: self.spans.clone(),
            suffix: self.suffix.clone(),
            salient_groups: self.salient_groups,
            ordered_writes: self.ordered_writes,
            filter_lags: self.filter_lags.clone(),
            patch_samples: self.patch_samples,
            continuation: self.continuation.clone(),
            inverse: self.inverse.clone(),
            version: 0,
            reads: (self.reads != 1).then_some(self.reads),
            rule: (self.rule != WriteRule::Gated).then_some(self.rule),
            route_cost: self.route_cost,
            config: self.config,
            values: self
                .weights
                .iter()
                .map(|(k, t)| (k.clone(), t.data().to_vec()))
                .collect(),
        };
        snap.version = snap.expected_version();
        serde_json::to_string(&snap).map_err(|e| Error::Value(e.to_string()))
    }
    pub fn from_json(data: &str) -> Result<Self> {
        let mut snap: Snapshot =
            serde_json::from_str(data).map_err(|e| Error::Value(e.to_string()))?;
        let mut schema =
            snap.config
                .input_schema(snap.context_router, snap.compact, snap.patch_samples)?;
        if snap.tied_embeddings {
            schema.remove("head.weight");
        }
        if let Some(profile) = &snap.inverse {
            profile.validate(snap.config.context, snap.config.width)?;
        }
        if let Some(profile) = &snap.continuation {
            profile.validate(snap.config.context)?;
        }
        if snap.version != snap.expected_version() || schema.keys().ne(snap.values.keys()) {
            return Err(Error::Config("invalid multimodal snapshot".into()));
        }
        let mut tensors = BTreeMap::new();
        for (key, shape) in schema {
            tensors.insert(
                key.clone(),
                Tensor::from_vec(shape, snap.values.remove(&key).unwrap())?,
            );
        }
        let model = Self {
            config: snap.config,
            patch_samples: snap.patch_samples,
            continuation: snap.continuation,
            inverse: snap.inverse,
            activation: snap.activation,
            salient_groups: 0,
            ordered_writes: false,
            filter_lags: vec![],
            context_router: snap.context_router,
            evidence_router: false,
            spans: None,
            suffix: None,
            compact: snap.compact,
            concept_query: false,
            query_blend: 0.,
            text_evidence: false,
            rule: WriteRule::Gated,
            coverage_guard: false,
            route_cost: None,
            reads: 1,
            weights: Weights::from_tensors(tensors),
        }
        .with_reconstruction_reads(snap.reads.unwrap_or(1))?
        .with_write_rule(snap.rule.unwrap_or_default())?
        .with_concept_query(snap.concept_query)?
        .with_query_blend(snap.query_blend.unwrap_or(0.))?
        .with_text_evidence(snap.text_evidence)?
        .with_evidence_router(snap.evidence_router)?
        .with_coverage_guard(snap.coverage_guard)?
        .restore_profile(snap.spans)?
        .restore_suffix(snap.suffix)?
        .with_salient_groups(snap.salient_groups)?
        .with_ordered_writes(snap.ordered_writes)?
        .with_filter_lags(snap.filter_lags)?;
        match snap.route_cost {
            Some(cost) => model.with_route_cost(cost),
            None => Ok(model),
        }
    }

    fn dimensions(&self, batch: &Batch) -> Result<(usize, usize, usize)> {
        let cfg = self.config;
        let b = batch.size;
        if b == 0 || batch.text.len() % b != 0 || batch.positions.is_empty() {
            return Err(Error::Shape("invalid byte batch or empty selection".into()));
        }
        let l = batch.text.len() / b;
        let p = match &batch.patches {
            None => 0,
            Some(x) => match x.shape() {
                &[n, p, w] if n == b && p > 0 && w == cfg.patch_width => p,
                _ => return Err(Error::Shape("invalid patch dimensions".into())),
            },
        };
        let t = p + l;
        if t > cfg.context || batch.positions.iter().any(|&i| i >= t) || b > u32::MAX as usize / t {
            return Err(Error::Shape(
                "context length or target position out of range".into(),
            ));
        }
        Ok((b, p, l))
    }

    fn graph(&self, batch: &Batch) -> Result<Graph> {
        self.training_graph(batch, true)
    }

    fn training_graph(&self, batch: &Batch, compare: bool) -> Result<Graph> {
        self.update_graph(batch, if compare { Exit::Both } else { Exit::Main })
    }

    fn update_graph(&self, batch: &Batch, exit: Exit) -> Result<Graph> {
        let compare = matches!(exit, Exit::Both);
        let direct = matches!(exit, Exit::Reconstruction(_));
        let cfg = self.config;
        let d = cfg.width;
        let (b, p, l) = self.dimensions(batch)?;
        let t = p + l;
        let mut tape = Tape::new();
        #[cfg(all(feature = "accelerate", target_os = "macos"))]
        {
            tape.accelerate = true;
        }
        let mut params = Nodes::new();
        for name in self.weights.names() {
            params.insert(
                name.clone(),
                tape.leaf_shared(name, &Full, self.weights.shared_tensor(name).unwrap())?,
            );
        }
        let project = |tape: &mut Tape, name: &str, x: NodeId| {
            linear(
                tape,
                name,
                &Full,
                x,
                params[&format!("{name}.weight")],
                Some(params[&format!("{name}.bias")]),
            )
        };
        let norm = |tape: &mut Tape, name: &str, x: NodeId| {
            layer_norm(
                tape,
                name,
                &Full,
                x,
                params[&format!("{name}.weight")],
                params[&format!("{name}.bias")],
                1e-5,
            )
        };
        let ids: Vec<_> = batch.text.iter().map(|&x| x as u32).collect();
        let text = gather_rows(&mut tape, "bytes", &Full, params["bytes"], &ids)?;
        let input = if let Some(image) = &batch.patches {
            let raw = tape.constant(vec![b * p, cfg.patch_width], image.data().to_vec())?;
            let pixels = if self.patch_samples == 0 {
                raw
            } else {
                patch::pool(&mut tape, raw, params["patch.kernel"], self.patch_samples)?
            };
            let patches = project(&mut tape, "patch", pixels)?;
            let left = reshape(&mut tape, "images", &Full, patches, vec![b, p * d])?;
            let right = reshape(&mut tape, "text", &Full, text, vec![b, l * d])?;
            let both =
                crate::tape::ops_elementwise::concat_last(&mut tape, "prefix", &Full, left, right)?;
            reshape(&mut tape, "input", &Full, both, vec![b * t, d])?
        } else {
            text
        };
        let mut x = if direct {
            input
        } else {
            let positions: Vec<_> = (0..t as u32).collect::<Vec<_>>().repeat(b);
            let pos = gather_rows(&mut tape, "position", &Full, params["position"], &positions)?;
            add(&mut tape, "embedding", &Full, input, pos)?
        };
        let source = if self.rule == WriteRule::Linked {
            input
        } else {
            x
        };
        let selection: Vec<u32> = (0..b)
            .flat_map(|i| batch.positions.iter().map(move |&j| (i * t + j) as u32))
            .collect();
        let all = batch.positions.iter().copied().eq(0..t);
        let layers = if direct { 0 } else { cfg.layers };
        for i in 0..layers {
            let h = norm(&mut tape, &format!("{i}.norm1"), x)?;
            let v = if cfg.mixer.identity_values() {
                h
            } else {
                project(&mut tape, &format!("{i}.content"), h)?
            };
            // The last attention block needs all keys/values but only
            // requested queries. Retain dense BLAS when supervision is dense.
            let sparse = i + 1 == cfg.layers
                && !all
                && batch.positions.len() <= t / 2
                && matches!(
                    cfg.mixer,
                    Mixer::Transformer(_) | Mixer::Relative(_) | Mixer::RelativeSlots { .. }
                );
            let mixed = if matches!(cfg.mixer, Mixer::Adaptive(_)) {
                routing::local(&mut tape, v, b, t)?
            } else {
                let queries = if sparse {
                    gather_rows(&mut tape, "attention queries", &Full, h, &selection)?
                } else {
                    h
                };
                let mut q = project(&mut tape, &format!("{i}.query"), queries)?;
                let mut k = project(&mut tape, &format!("{i}.address"), h)?;
                if matches!(cfg.mixer, Mixer::Slots(_)) {
                    q = softmax(&mut tape, "read", &Full, q)?;
                    k = sigmoid(&mut tape, "write", &Full, k)?;
                } else if matches!(
                    cfg.mixer,
                    Mixer::Trace { .. }
                        | Mixer::Dual { .. }
                        | Mixer::Carry { .. }
                        | Mixer::Filtered { .. }
                        | Mixer::Selective { .. }
                        | Mixer::Bilinear { .. }
                ) {
                    q = sigmoid(&mut tape, "recent", &Full, q)?;
                    k = if self.salient_groups > 0 {
                        let bias = self
                            .ordered_writes
                            .then(|| params[&format!("{i}.address.bias")]);
                        workspace::mixed_gates(&mut tape, k, t, self.salient_groups, bias)?
                    } else {
                        sigmoid(&mut tape, "write", &Full, k)?
                    };
                }
                mix::mix(
                    &mut tape,
                    cfg.mixer,
                    t,
                    [q, k, v],
                    cfg.mixer
                        .filter_window()
                        .is_some()
                        .then(|| params[&format!("{i}.filter.weight")]),
                    &self.filter_lags,
                    sparse.then_some(selection.as_slice()),
                )?
            };
            // After the final temporal mixer, each row is independent.
            // Compact both residual paths before the output and MLP.
            let mixed = if i + 1 == cfg.layers && !all {
                x = gather_rows(&mut tape, "requested residuals", &Full, x, &selection)?;
                if sparse {
                    mixed
                } else {
                    gather_rows(&mut tape, "requested outputs", &Full, mixed, &selection)?
                }
            } else {
                mixed
            };
            let out = project(&mut tape, &format!("{i}.out"), mixed)?;
            x = add(&mut tape, "mixer residual", &Full, x, out)?;
            let h = norm(&mut tape, &format!("{i}.norm2"), x)?;
            let h = project(&mut tape, &format!("{i}.expand"), h)?;
            let h = self.activation.train(&mut tape, h)?;
            let h = project(&mut tape, &format!("{i}.contract"), h)?;
            x = add(&mut tape, "ff residual", &Full, x, h)?;
        }
        let features = x;
        // Train both exits against the same labels. The discrete inference
        // decision is never used as a surrogate gradient.
        let features = if (compare || direct) && cfg.mixer.workspace().is_some() {
            use crate::tape::ops_elementwise::{concat_last, mul};
            let src = norm(&mut tape, "rec.norm", source)?;
            let roles = self.training_roles(batch);
            let mut packed = None;
            let key_input = if let Some(layout) = roles {
                let (key_indices, value_indices, query_indices) = layout.indices(b, t);
                packed = Some((layout.count() + 1, value_indices, query_indices));
                gather_rows(&mut tape, "selected link sources", &Full, src, &key_indices)?
            } else {
                src
            };
            let source_keys = project(&mut tape, "rec.address", key_input)?;
            let transition = self.rule.binds_next();
            let linked = self.rule == WriteRule::Linked;
            let v = if linked {
                src
            } else {
                project(&mut tape, "rec.content", src)?
            };
            let current_keys = packed
                .as_ref()
                .map_or(selection.as_slice(), |(_, _, q)| q.as_slice());
            let bank = if let Some((time, values, queries)) = &packed {
                let selected = gather_rows(&mut tape, "selected successors", &Full, src, values)?;
                workspace::bank(
                    &mut tape,
                    source_keys,
                    selected,
                    *time,
                    queries,
                    WriteRule::Salient,
                )?
            } else if self.text_evidence && p > 0 {
                workspace::text_bank(&mut tape, source_keys, v, t, p, &selection)?
            } else {
                workspace::bank(&mut tape, source_keys, v, t, &selection, self.rule)?
            };
            let concepts = self.concepts(batch, p, l)?;
            let concept = if let Some(c) = &concepts {
                let ids = gather_rows(&mut tape, "hypothesis", &Full, params["bytes"], &c.ids)?;
                Some(norm(&mut tape, "rec.norm", ids)?)
            } else {
                None
            };
            let mut candidate = features;
            if self.query_blend > 0. {
                use crate::tape::ops_elementwise::scale;
                let base = gather_rows(&mut tape, "query symbols", &Full, src, &selection)?;
                let symbol = match (&concepts, concept) {
                    (Some(c), Some(h)) if c.all() => h,
                    (Some(c), Some(h)) => c.substitute(&mut tape, base, h)?,
                    _ => base,
                };
                candidate = if self.query_blend == 1. {
                    symbol
                } else {
                    let a = scale(
                        &mut tape,
                        "main contribution",
                        &Full,
                        features,
                        1. - self.query_blend,
                    )?;
                    let b = scale(
                        &mut tape,
                        "symbol contribution",
                        &Full,
                        symbol,
                        self.query_blend,
                    )?;
                    add(&mut tape, "initial hypothesis", &Full, a, b)?
                };
            }
            let mut successor = None;
            let reads = match exit {
                Exit::Reconstruction(n) => n,
                _ => self.probe_depth(batch),
            };
            for hop in 0..reads {
                let query = norm(&mut tape, "final", candidate)?;
                let direct = |tape: &mut Tape| {
                    let q = project(tape, "rec.query", query)?;
                    if transition && hop == 0 {
                        let prior =
                            gather_rows(tape, "current key", &Full, source_keys, current_keys)?;
                        add(tape, "match predecessor", &Full, q, prior)
                    } else if let Some(next) = successor {
                        let prior = project(tape, "rec.address", next)?;
                        add(tape, "follow evidence", &Full, q, prior)
                    } else {
                        Ok(q)
                    }
                };
                let q = if let Some(c) = concepts.as_ref().filter(|_| hop == 0) {
                    let mut address = project(&mut tape, "rec.address", concept.unwrap())?;
                    if self.query_blend > 0. {
                        let q = project(&mut tape, "rec.query", query)?;
                        address = add(&mut tape, "match concept", &Full, q, address)?;
                    }
                    if c.all() {
                        address
                    } else {
                        let q = direct(&mut tape)?;
                        c.substitute(&mut tape, q, address)?
                    }
                } else {
                    direct(&mut tape)?
                };
                let q = softmax(&mut tape, "slot read", &Full, q)?;
                let read = bank.read(&mut tape, q)?;
                let read = if linked {
                    successor = Some(read);
                    if self.compact {
                        read
                    } else {
                        project(&mut tape, "rec.content", read)?
                    }
                } else {
                    read
                };
                let pair = concat_last(&mut tape, "joint evidence", &Full, query, read)?;
                let gate = project(&mut tape, "rec.gate", pair)?;
                let gate = sigmoid(&mut tape, "accept features", &Full, gate)?;
                let delta = project(&mut tape, "rec.out", read)?;
                let gate_mul = if self.compact {
                    crate::tape::ops_elementwise::broadcast_mul
                } else {
                    mul
                };
                let delta = gate_mul(&mut tape, "chosen features", &Full, gate, delta)?;
                candidate = add(&mut tape, "reconstructed residual", &Full, candidate, delta)?;
            }
            if direct {
                candidate
            } else {
                let both = concat_last(&mut tape, "both exits", &Full, features, candidate)?;
                reshape(
                    &mut tape,
                    "interleaved exits",
                    &Full,
                    both,
                    vec![2 * selection.len(), d],
                )?
            }
        } else {
            features
        };
        let features = norm(&mut tape, "final", features)?;
        let logits = if self.tied_embeddings() {
            linear(
                &mut tape,
                "head",
                &Full,
                features,
                params["bytes"],
                Some(params["head.bias"]),
            )?
        } else {
            project(&mut tape, "head", features)?
        };
        Ok(Graph {
            tape,
            inputs: input,
            params,
            logits,
            features,
            route_inputs: (compare && (self.context_router || self.evidence_router))
                .then_some((input, t, selection)),
            evidence_after: self.evidence_router.then_some(p),
        })
    }
}

#[derive(Clone, Copy)]
enum Exit {
    Main,
    Both,
    // Single normalized, fully anchored candidate. See direct.rs.
    Reconstruction(usize),
}

impl Graph {
    fn gradients(self, targets: &[u8]) -> Result<(f64, BTreeMap<String, Vec<f64>>)> {
        self.paired_gradients(targets, PairLoss::default())
    }
    fn paired_gradients(
        self,
        targets: &[u8],
        objective: PairLoss<'_>,
    ) -> Result<(f64, BTreeMap<String, Vec<f64>>)> {
        let (loss, seed) = objective.seed(self.tape.node_value(self.logits).data(), targets)?;
        let mut grads =
            self.tape
                .backward_retaining(self.logits, seed, self.params.values().copied())?;
        let mut result = BTreeMap::new();
        for (name, id) in self.params {
            let values = grads[id.index()]
                .take()
                .unwrap_or_else(|| vec![0.; self.tape.node_value(id).numel()]);
            result.insert(name, values);
        }
        Ok((loss, result))
    }
}

impl Trainer {
    /// Detached counterfactual measurements from the most recent update.
    /// None if that update skipped the second path.
    pub fn last_probe(&self) -> Option<ProbeStats> {
        self.last_probe
    }
    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }
    pub fn train(&mut self, batch: &Batch, targets: &[u8], lr: f64) -> Result<f64> {
        self.train_with_probe(batch, targets, lr, Some(Utility::Accuracy))
    }

    /// With no probe, build only the primary path. The optional parameters
    /// receive zero data gradients and share the same AdamW clock/decay.
    /// With a probe, compare both exits on the same examples and labels.
    pub fn train_with_probe(
        &mut self,
        batch: &Batch,
        targets: &[u8],
        lr: f64,
        probe: Option<Utility>,
    ) -> Result<f64> {
        self.train_paired(batch, targets, lr, probe, PairLoss::default())
    }

    /// Optional comparison between paired responses, using only existing
    /// targets. A probed example compares corresponding exits separately.
    pub fn train_paired(
        &mut self,
        batch: &Batch,
        targets: &[u8],
        lr: f64,
        probe: Option<Utility>,
        objective: PairLoss<'_>,
    ) -> Result<f64> {
        let probe = probe.filter(|_| {
            let p = batch
                .patches
                .as_ref()
                .and_then(|x| x.shape().get(1))
                .copied()
                .unwrap_or(0);
            let has_link = batch.positions.iter().any(|&i| i.saturating_sub(p) >= 2);
            self.decoder.config.mixer.workspace().is_some()
                && (!self.decoder.text_evidence || has_link)
                && !batch.positions.iter().all(|&p| self.decoder.covered(p))
        });
        objective.validate(targets)?;
        let expand = |links: &[(usize, usize)]| {
            links
                .iter()
                .flat_map(|&(a, b)| [(2 * a, 2 * b), (2 * a + 1, 2 * b + 1)])
                .collect::<Vec<_>>()
        };
        let (same, different);
        let objective = if probe.is_some() {
            same = expand(objective.same);
            different = expand(objective.different);
            PairLoss {
                same: &same,
                different: &different,
                ..objective
            }
        } else {
            objective
        };
        let graph = self.decoder.training_graph(batch, probe.is_some())?;
        let inverse = if let Some(mode) = self.decoder.inverse_mode() {
            inverse::measure(batch, &graph, targets, probe.is_some(), mode)?
        } else {
            Vec::new()
        };
        let observations = if self.decoder.continuation.is_some() {
            continuation::measure(batch, &graph, targets, probe.is_some())?
        } else {
            Vec::new()
        };
        let calibration = self
            .decoder
            .suffix
            .as_ref()
            .map(|s| s.calibrate(batch, &graph, targets, probe.is_some()))
            .transpose()?;
        let dual;
        let targets = if probe.is_some() {
            dual = targets.iter().flat_map(|&y| [y, y]).collect::<Vec<_>>();
            &dual[..]
        } else {
            targets
        };
        let route = if let Some(utility) = probe {
            Some(routing::utility_gradients(
                &graph,
                &self.decoder.weights,
                targets,
                utility,
            )?)
        } else {
            None
        };
        let (loss, mut grads) = if objective.agreement == 0. && objective.contrast == 0. {
            graph.gradients(targets)?
        } else {
            graph.paired_gradients(targets, objective)?
        };
        let gain = route.map(|r| {
            grads.extend(r.gradients);
            r.stats
        });
        self.apply_gradients(lr, &grads)?;
        if let (Some(profile), Some(stats)) = (&mut self.decoder.spans, gain) {
            profile.observe(batch, stats);
        }
        if let Some(profile) = &mut self.decoder.continuation {
            profile.observe(observations, batch.text.len() / batch.size);
        }
        if let Some(profile) = &mut self.decoder.inverse {
            profile.observe(inverse);
        }
        self.decoder.suffix = calibration;
        self.last_probe = gain;
        Ok(loss)
    }
}

#[cfg(test)]
mod tests;
