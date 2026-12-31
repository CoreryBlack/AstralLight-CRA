//! Stateful causal inference with a read-only language model.
//!
//! A first pass measures the query's two native reads. Persistent moments
//! supply a bounded message for the first round of the final layer. A nonzero
//! message triggers a second pass through selection, gating and decoding. No scores
//! are added to the logits. Feedback can arrive later, but cannot be passed
//! to predict(). Only actual receipts belong in observe().

use super::{GeneralCraLm, TokenBatch, core_parameter_prefix};
use crate::cognition::{Agenda, Fault, Outcome};
use crate::{
    Error, Result, Selection, Tape, Tensor,
    core::experience::{Associations, Readout},
};
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::sync::Arc;

pub(super) struct Recording<'a> {
    pub message: Option<&'a Tensor>,
    pub selection: Option<Selection>,
}

/// Last target's activations, before any feedback for this event.
#[derive(Debug, Clone, PartialEq)]
pub struct Activity {
    pub logits: Vec<f64>,
    /// Last target's source mass, averaged across slots. Each selected pair
    /// contributes half its gated weight to each endpoint. The mass is used
    /// for scheduling only. It does not identify a correct answer.
    pub source_mass: Vec<f64>,
    pub positions: Vec<f64>,
    pub pairs: Vec<f64>,
    pub gates: Vec<f64>,
    pub slots: Vec<f64>,
    /// One ranked list of valid (left source, right source) addresses per slot.
    pub routes: Vec<Vec<(u32, u32)>>,
}

impl Activity {
    pub fn choice(&self) -> usize {
        // Stable first-index tie breaking, including signed zero.
        (1..self.logits.len()).fold(0, |a, b| {
            if self.logits[b] > self.logits[a] {
                b
            } else {
                a
            }
        })
    }
    fn cues(&self) -> [&[f64]; 2] {
        [&self.positions, &self.pairs]
    }

    /// Map disjoint prefix spans to graph inputs. The last token is the
    /// query itself, so it cannot become a source.
    pub fn agenda(&self, sources: &[Range<usize>]) -> Outcome<Agenda> {
        let mut end = 0;
        let mut mass = Vec::with_capacity(sources.len());
        for range in sources {
            if range.start < end || range.is_empty() || range.end >= self.source_mass.len() {
                return Err(Fault::Invalid);
            }
            let weights = &self.source_mass[range.clone()];
            if weights.iter().any(|w| *w < 0.) {
                return Err(Fault::Invalid);
            }
            mass.push(weights.iter().sum());
            end = range.end;
        }
        Agenda::new(mass)
    }

    /// Each input already occupies a single position in a field prediction.
    pub fn field_agenda(&self) -> Outcome<Agenda> {
        let (_, sources) = self.source_mass.split_last().ok_or(Fault::Invalid)?;
        Agenda::new(sources.to_vec())
    }
}

/// An immutable, single-use eligibility trace. It is not serialized with the
/// session. Dropping it or delaying its receipt never reinforces a prediction.
#[derive(Debug)]
pub struct Prediction {
    owner: Arc<()>,
    base: Activity,
    recalled: Option<Activity>,
    message: Vec<f64>,
}

impl Prediction {
    pub fn prior(&self) -> &Activity {
        &self.base
    }
    pub fn output(&self) -> &Activity {
        self.recalled.as_ref().unwrap_or(&self.base)
    }
    pub fn message(&self) -> &[f64] {
        &self.message
    }
}

pub struct Session<'a> {
    model: &'a GeneralCraLm,
    owner: Arc<()>,
    bank: Associations,
    prefix: String,
}

fn identity(m: &GeneralCraLm) -> Result<[u8; 32]> {
    if m.config().is_dynamic() {
        return Err(Error::Config(
            "slot sessions require the fixed layout; use native observe".into(),
        ));
    }
    if m.evolution().active() {
        Ok(Sha256::digest(m.snapshot()?).into())
    } else {
        Ok(m.identity())
    }
}

impl GeneralCraLm {
    /// Create an independent individual attached to the frozen weights.
    pub fn session(&self, rank: usize) -> Result<Session<'_>> {
        Session::attach(self, Associations::new(rank, identity(self)?)?)
    }

    /// Restore only measured moments. The model and rank must match.
    pub fn resume_session(&self, rank: usize, bytes: &[u8]) -> Result<Session<'_>> {
        Session::attach(self, Associations::restore(rank, identity(self)?, bytes)?)
    }
}

// Back-project an observed symbol through the two fixed linear maps which
// carry slot activity to the vocabulary. These are transposes, not inverses
// or gradient steps. The source LM (including its head) remains immutable.
fn transpose_read(w: &Tensor, v: &[f64]) -> Result<Vec<f64>> {
    if w.shape() != [v.len(), v.len()] {
        return Err(Error::Shape("non-square read projection".into()));
    }
    let mut out = vec![0.0; v.len()];
    for (&a, row) in v.iter().zip(w.data().chunks_exact(v.len())) {
        for (target, b) in out.iter_mut().zip(row) {
            *target += a * b;
        }
    }
    Ok(out)
}

// Each new token takes two thirds of the mass. Splitting evenly would
// collapse the first two positions of every field under reversal.
fn symbol_weights(count: usize) -> impl Iterator<Item = (usize, f64)> {
    (0..count).rev().scan(1., |rest, i| {
        let weight = if i == 0 { *rest } else { *rest * (2. / 3.) };
        *rest -= weight;
        Some((i, weight))
    })
}

impl<'a> Session<'a> {
    fn attach(model: &'a GeneralCraLm, bank: Associations) -> Result<Self> {
        if bank.rank() > model.config().width {
            return Err(Error::Config("experience rank exceeds hidden width".into()));
        }
        let prefix = core_parameter_prefix(model.layer_count(), model.layer_count() - 1);
        Ok(Self {
            model,
            bank,
            owner: Arc::new(()),
            prefix,
        })
    }
    pub fn state(&self) -> &Associations {
        &self.bank
    }
    pub fn snapshot(&self) -> Vec<u8> {
        self.bank.snapshot()
    }
    pub fn model(&self) -> &GeneralCraLm {
        self.model
    }

    fn measure(
        &self,
        batch: &TokenBatch,
        features: Option<&Tensor>,
        message: Option<&Tensor>,
    ) -> Result<Activity> {
        let mut recording = Recording {
            message,
            selection: None,
        };
        let f = self.model.forward_on_tape_with_input(
            batch,
            Tape::new(),
            true,
            false,
            super::ForwardInput {
                continuous_features: features,
                recording: Some(&mut recording),
                ..Default::default()
            },
        )?;
        let cfg = self.model.config();
        let t = batch.token_count();
        let slots = cfg.slots;
        let width = cfg.width;
        let last = |name: &str, n: usize| -> Result<Vec<f64>> {
            let z = f
                .value(&format!("{}{name}", self.prefix))
                .ok_or_else(|| Error::Value(format!("unavailable {name}")))?;
            if z.numel() != t * n {
                return Err(Error::Shape(format!(
                    "unexpected {name} shape {:?}",
                    z.shape()
                )));
            }
            Ok(z.data()[(t - 1) * n..].to_vec())
        };
        let s = recording
            .selection
            .ok_or_else(|| Error::Value("missing selection".into()))?;
        let gates = last("pair_gate", slots)?;
        let positional = last("position_weights", slots * t)?;
        let selected = last("selected_weights", slots * s.k)?;
        let mut source_mass = vec![0.; t];
        let mut routes = vec![vec![]; slots];
        for (i, slot) in routes.iter_mut().enumerate() {
            let g = gates[i];
            for (j, m) in source_mass.iter_mut().enumerate() {
                *m += (1. - g) * positional[i * t + j] / slots as f64;
            }
            let start = ((t - 1) * slots + i) * s.k;
            for j in start..start + s.k {
                if s.valid[j] {
                    let k = s.indices[j] as usize;
                    slot.push(((k / t) as u32, (k % t) as u32));
                    let share = 0.5 * g * selected[i * s.k + (j - start)] / slots as f64;
                    source_mass[k / t] += share;
                    source_mass[k % t] += share;
                }
            }
        }
        let logits = f.logits().data()[(t - 1) * cfg.vocab_size..].to_vec();
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite("experience logits".into()));
        }
        Ok(Activity {
            logits,
            source_mass,
            positions: last("position_read", slots * width)?,
            pairs: last("pair_read", slots * width)?,
            gates,
            slots: last("slot_state", slots * width)?,
            routes,
        })
    }

    /// The input is a single unpadded, causal prefix, with no answer token.
    pub fn predict(&self, tokens: &[i64]) -> Result<Prediction> {
        self.predict_with_readout(tokens, Readout::Both)
    }

    /// Controlled removal of one or both cue channels, without modifying state.
    pub fn predict_with_readout(&self, tokens: &[i64], mode: Readout) -> Result<Prediction> {
        if !(1..=self.model.config().max_tokens).contains(&tokens.len()) {
            return Err(Error::Value("invalid prefix length".into()));
        }
        let batch = TokenBatch::from_i64(vec![1, tokens.len()], tokens.to_vec(), None)?;
        self.predict_input(batch, None, mode)
    }

    /// Bind each multi-token object to one address, followed by a separate
    /// query. A geometrically weighted token mixture uses the network's
    /// existing continuous-input path. The mixture is lossy. Exact operands
    /// remain in the execution graph, indexed by the same source positions.
    pub fn predict_fields(
        &self,
        fields: &[impl AsRef<[i64]>],
        query: &[i64],
    ) -> Result<Prediction> {
        let c = self.model.config();
        let t = fields
            .len()
            .checked_add(1)
            .ok_or_else(|| Error::Overflow("field count".into()))?;
        if fields.is_empty() || t > c.max_tokens {
            return Err(Error::Value("invalid field count".into()));
        }
        let mut features = Tensor::zeros(vec![1, t, c.vocab_size])?;
        let rows = features.data_mut().chunks_exact_mut(c.vocab_size);
        for (row, group) in rows.zip(fields.iter().map(AsRef::as_ref).chain([query])) {
            if group.is_empty() {
                return Err(Error::Value("empty field".into()));
            }
            for (i, weight) in symbol_weights(group.len()) {
                let id = group[i];
                if id < 0 || id as usize >= c.vocab_size {
                    return Err(Error::Index("field token outside vocabulary".into()));
                }
                row[id as usize] += weight;
            }
        }
        let batch = TokenBatch::from_i64(vec![1, t], vec![0; t], None)?;
        self.predict_input(batch, Some(&features), Readout::Both)
    }

    fn predict_input(
        &self,
        batch: TokenBatch,
        features: Option<&Tensor>,
        mode: Readout,
    ) -> Result<Prediction> {
        let c = self.model.config();
        let t = batch.token_count();
        let base = self.measure(&batch, features, None)?;
        let message = self.bank.recall(base.cues(), c.width, mode)?;
        let recalled = if message.iter().all(|&x| x == 0.) {
            None
        } else {
            let mut offset = Tensor::zeros(vec![1, t, c.slots, c.width])?;
            let begin = (t - 1) * c.slots * c.width;
            for slot in offset.data_mut()[begin..].chunks_exact_mut(c.width) {
                slot.copy_from_slice(&message);
            }
            Some(self.measure(&batch, features, Some(&offset))?)
        };
        Ok(Prediction {
            owner: self.owner.clone(),
            base,
            recalled,
            message,
        })
    }

    /// Commit the external next-token observation exactly once. A prediction
    /// from another individual, even at the same model hash, is invalid.
    pub fn observe(&mut self, p: Prediction, observed: usize) -> Result<()> {
        self.observe_sequence(p, &[observed as i64])
    }

    /// Encode an ordered, multi-symbol receipt as a single bounded observation.
    /// The same ordered mixture as input fields avoids a token archive.
    /// This projection is lossy and must never certify an answer.
    pub fn observe_sequence(&mut self, p: Prediction, observed: &[i64]) -> Result<()> {
        if !Arc::ptr_eq(&p.owner, &self.owner) {
            return Err(Error::Value("event belongs to another session".into()));
        }
        let c = self.model.config();
        if observed.is_empty()
            || observed
                .iter()
                .any(|&x| x < 0 || x as usize >= c.vocab_size)
        {
            return Err(Error::Index("observed token outside vocabulary".into()));
        }
        let weights = self.model.weights();
        let required = |name: &str| {
            weights
                .tensor(name)
                .ok_or_else(|| Error::Shape(format!("missing {name}")))
        };
        let head = required("lm_head.weight")?.data();
        let token = |i: usize| &head[i * c.width..(i + 1) * c.width];
        let mut read = vec![0.; c.width];
        for (i, weight) in symbol_weights(observed.len()) {
            for (x, y) in read.iter_mut().zip(token(observed[i] as usize)) {
                *x += weight * y;
            }
        }
        let input = transpose_read(required(&format!("{}output.weight", self.prefix))?, &read)?;
        let state = transpose_read(
            required(&format!("{}state_payload.weight", self.prefix))?,
            &input,
        )?;
        self.bank.observe(p.base.cues(), &state)
    }
}
