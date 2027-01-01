//! An image and the current byte form a second, shorter causal view.
//! The vocabulary prediction on that view is only an address hypothesis.
//! It never becomes a source or an observed target. Its read has to pass
//! the usual residual gate and the same learned verification as any read.
use super::*;
use crate::tape::ops_elementwise::broadcast_mul;

pub(super) fn winner(row: &[f64]) -> u8 {
    (0..256).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap() as u8
}

pub(super) struct Concepts {
    pub ids: Vec<u32>,
    eligible: Vec<bool>,
}

impl Concepts {
    pub fn all(&self) -> bool {
        self.eligible.iter().all(|&x| x)
    }

    /// Mixed selections can include the patches themselves, the first
    /// text position, and positions that have a text context to remove.
    pub fn substitute(&self, tape: &mut Tape, ordinary: NodeId, concept: NodeId) -> Result<NodeId> {
        let mask = |t: &mut Tape, flag| {
            t.constant(
                vec![self.ids.len(), 1],
                self.eligible
                    .iter()
                    .map(|&x| f64::from(u8::from(x == flag)))
                    .collect(),
            )
        };
        let yes = mask(tape, true)?;
        let no = mask(tape, false)?;
        let a = broadcast_mul(tape, "selected concept", &Full, concept, yes)?;
        let b = broadcast_mul(tape, "selected direct query", &Full, ordinary, no)?;
        add(tape, "first read query", &Full, a, b)
    }
}

impl Decoder {
    /// For linked memory, let an image-conditioned prediction address the
    /// first read when intervening text is present. This costs one additional
    /// main-path image+byte prediction per eligible *opened* query. The
    /// auxiliary call has no workspace and cannot recursively open memory.
    pub fn with_concept_query(mut self, enabled: bool) -> Result<Self> {
        if enabled && self.rule != WriteRule::Linked {
            return Err(Error::Config(
                "concept queries require linked writes".into(),
            ));
        }
        self.concept_query = enabled;
        Ok(self)
    }

    pub fn concept_query(&self) -> bool {
        self.concept_query
    }

    /// Fraction of the initial reconstruction state taken from the
    /// normalized input symbol instead of the main hidden state. At one,
    /// an explicit symbol and a predicted concept use the same query.
    /// The choice of routing features is independent of this blend.
    /// Predictions never become evidence.
    pub fn with_query_blend(mut self, blend: f64) -> Result<Self> {
        if !(0.0..=1.0).contains(&blend) || (blend != 0. && self.rule != WriteRule::Linked) {
            return Err(Error::Config(
                "query blend requires linked writes and a fraction in [0,1]".into(),
            ));
        }
        if blend != 1. && self.spans.is_some() {
            return Err(Error::Config("disable recomposition first".into()));
        }
        self.query_blend = blend;
        Ok(self)
    }
    pub fn query_blend(&self) -> f64 {
        self.query_blend
    }

    /// In the optional linked branch, store only links between *text*
    /// positions. Images still enter the main path, the decision and the
    /// visual hypothesis. A patch never becomes a predecessor of a byte.
    pub fn with_text_evidence(mut self, enabled: bool) -> Result<Self> {
        if !enabled && self.evidence_router {
            return Err(Error::Config("disable evidence routing first".into()));
        }
        if enabled && self.rule != WriteRule::Linked {
            return Err(Error::Config("text evidence requires linked writes".into()));
        }
        self.text_evidence = enabled;
        Ok(self)
    }
    pub fn text_evidence(&self) -> bool {
        self.text_evidence
    }

    /// Estimate the benefit of opening the bank from the past text alone.
    /// The verifier receives that same summary and the proposed state.
    /// Replacing the main feature (instead of concatenating a third feature)
    /// lets a new image/question use a policy learned on the same text.
    /// Both learned regressions still use counterfactual targets during training.
    pub fn with_evidence_router(mut self, enabled: bool) -> Result<Self> {
        if enabled && (!self.text_evidence || self.context_router) {
            return Err(Error::Config(
                "evidence routing requires text evidence and no context router".into(),
            ));
        }
        if !enabled && self.spans.is_some() {
            return Err(Error::Config("disable recomposition first".into()));
        }
        self.evidence_router = enabled;
        Ok(self)
    }
    pub fn evidence_router(&self) -> bool {
        self.evidence_router
    }

    /// Use the current model, without labels or a teacher. The argmax
    /// decision is detached. The selected byte embedding, its address and
    /// the subsequent reconstruction still receive their normal gradients.
    pub(super) fn concepts(&self, batch: &Batch, p: usize, l: usize) -> Result<Option<Concepts>> {
        if !self.concept_query || p == 0 || !batch.positions.iter().any(|&j| j > p) {
            return Ok(None);
        }
        let count = batch.positions.len();
        let mut ids = vec![0; batch.size * count];
        let mut eligible = vec![false; ids.len()];
        for (a, &j) in batch.positions.iter().enumerate() {
            if j <= p {
                continue;
            }
            let view = Batch {
                size: batch.size,
                patches: batch.patches.clone(),
                text: batch.text.chunks_exact(l).map(|row| row[j - p]).collect(),
                positions: vec![p],
            };
            let graph = self.training_graph(&view, false)?;
            for (i, scores) in graph
                .tape
                .node_value(graph.logits)
                .data()
                .chunks_exact(256)
                .enumerate()
            {
                let w = i * count + a;
                eligible[w] = true;
                ids[w] = winner(scores) as u32;
            }
        }
        Ok(Some(Concepts { ids, eligible }))
    }
}
