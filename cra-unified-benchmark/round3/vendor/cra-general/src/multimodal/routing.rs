//! Routing is per requested output. The optional local coverage guard
//! precedes gain estimation. No inference labels or task IDs are consulted.
//! The lazy bank lives for a single causal session.
use super::*;
use crate::tape::{ops_elementwise::scale, ops_index::scatter_add_rows};

#[derive(Clone, Copy, Debug)]
pub enum Policy {
    Off,
    /// Predict net accuracy gain, charge a cost per decision and verify
    /// the tentative residual using both exits before accepting it.
    Learned {
        cost: f64,
    },
    /// Raw candidate, even if less confident.
    Always,
    /// Compute every candidate, with the same rollback as Adaptive.
    Checked,
    /// Open when the top two local logits are closer than this gap.
    Adaptive {
        gap: f64,
    },
}
impl Default for Policy {
    fn default() -> Self {
        Self::Learned { cost: 0.08 }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decision {
    pub expected_gain: Option<f64>,
    /// Historical gain of the weakest matching role group, when available.
    pub role_gain: Option<f64>,
    pub verified_gain: Option<f64>,
    /// Gaps are only computed for the two margin-based controls.
    pub local_gap: Option<f64>,
    pub candidate_gap: Option<f64>,
    pub merged: bool,
    pub slot_count: usize,
    /// One write per pending source per opened slot.
    pub slot_writes: usize,
    /// Optional prediction from the shorter view, used only for addressing.
    pub concept: Option<u8>,
    /// Number of segments in a complete recomposed candidate. Zero on fallback.
    pub segments: usize,
    /// Evidence reordered by stable co-occurrence groups for this attempt.
    pub regrouped: bool,
    /// Recognized and applied learned role groups irrespective of group width.
    pub transferred: bool,
    /// An unfamiliar alphabet was reversibly mapped into a learned role space.
    pub renamed: bool,
    /// A verified winner that can start a calibrated standalone continuation.
    /// Only consumed by Session::feedback, never by a supplied prefix.
    pub continuation: Option<u8>,
    /// A missing or non-unique address vetoed the learned merge. The main
    /// path still emits a distribution. Forced-open controls bypass the veto.
    pub ambiguous: bool,
    /// Source links projected under a learned periodic role, before per-slot fanout.
    pub selected_links: usize,
    /// Subset read with precomputed coefficients. Such a read may merge
    /// while slot_count, slot_writes and reads are all zero on this request.
    pub precomputed_links: usize,
    /// Actual slot read passes, including any abandoned intermediate candidates.
    pub reads: usize,
    /// Extra vocabulary projections, including abandoned reads. Excludes concept.
    pub intermediate: usize,
    /// Peak live session payload of an isolated segment, excluding allocator space.
    pub segment_cache_bytes: usize,
}

pub struct Routed {
    pub logits: Tensor,
    /// Batch-major in the same order as Batch::positions, including duplicates.
    pub decisions: Vec<Decision>,
    /// Same order as decisions, including non-workspace mixers.
    pub inverse_reads: Vec<Option<InverseRead>>,
}

pub(super) fn gap(row: &[f64]) -> Result<f64> {
    let (mut first, mut second) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &v in row {
        if !v.is_finite() {
            return Err(Error::NonFinite("routed logits".into()));
        }
        if v > first {
            second = first;
            first = v
        } else if v > second {
            second = v
        }
    }
    Ok(first - second)
}

impl Policy {
    pub(super) fn validate(self) -> Result<()> {
        if let Self::Learned { cost } = self {
            if !cost.is_finite() || cost < 0. {
                return Err(Error::Config("invalid route cost".into()));
            }
        }
        if let Self::Adaptive { gap } = self {
            if !gap.is_finite() || gap < 0. {
                return Err(Error::Config("invalid route gap".into()));
            }
        }
        Ok(())
    }
}

// Fixed two-tap causal filter, zero padded at sequence boundaries.
pub(super) fn local(tape: &mut Tape, v: NodeId, b: usize, t: usize) -> Result<NodeId> {
    let mut src = Vec::new();
    let mut dst = Vec::new();
    for i in 0..b * t {
        for lag in 1..=2.min(i % t) {
            src.push((i - lag) as u32);
            dst.push(i as u32);
        }
    }
    let x = gather_rows(tape, "neighbours", &Full, v, &src)?;
    let x = scatter_add_rows(tape, "local sum", &Full, x, &dst, b * t)?;
    scale(tape, "two tap", &Full, x, 0.5)
}

// Stop-gradient auxiliary regressions. Each target compares the two
// counterfactual answers for the SAME training example (+1 fix, -1 harm).
// Neither head can influence the hidden states it is trying to assess.
pub(super) fn estimate(weights: &Weights, name: &str, x: &[f64]) -> Result<f64> {
    let w = weights.tensor(&format!("{name}.weight")).unwrap().data();
    let b = weights.tensor(&format!("{name}.bias")).unwrap().data()[0];
    score(w, b, x)
}
pub(super) fn score(w: &[f64], b: f64, x: &[f64]) -> Result<f64> {
    debug_assert_eq!(w.len(), x.len());
    let score = w.iter().zip(x).fold(b, |a, (&u, &v)| a + u * v);
    if !score.is_finite() {
        return Err(Error::NonFinite("route estimate".into()));
    }
    Ok(score)
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Utility {
    #[default]
    Accuracy,
    /// Combine discrete fixes/harms with a bounded change in log likelihood.
    Hybrid,
}
impl Utility {
    fn reward(self, pair: &[f64], label: u8) -> (f64, f64) {
        let winner = |x: &[f64]| (0..256).max_by(|&i, &j| x[i].total_cmp(&x[j])).unwrap() as u8;
        let correct = |x: &[f64]| f64::from(u8::from(winner(x) == label));
        let (local, candidate) = pair.split_at(256);
        let primary = correct(local);
        let change = correct(candidate) - primary;
        let gain = match self {
            Self::Accuracy => change,
            Self::Hybrid => {
                let log_prob = |x: &[f64]| {
                    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    x[label as usize] - max - x.iter().map(|&s| (s - max).exp()).sum::<f64>().ln()
                };
                0.5 * (change + (log_prob(candidate) - log_prob(local)).tanh())
            }
        };
        (gain, primary)
    }
}

// Normalization keeps the magnitude independent of the number of
// sources. Accumulate in prefix order in both training and streaming.
pub(super) fn normalized_sum(sum: &[f64]) -> Result<Vec<f64>> {
    let norm = (sum.iter().map(|x| x * x).sum::<f64>() / sum.len() as f64 + 1e-5).sqrt();
    if !norm.is_finite() {
        return Err(Error::NonFinite("router context".into()));
    }
    Ok(sum.iter().map(|x| x / norm).collect())
}
pub(super) fn contexts(graph: &Graph, d: usize) -> Result<Vec<f64>> {
    let Some((id, time, positions)) = &graph.route_inputs else {
        return Ok(vec![]);
    };
    let raw = graph.tape.node_value(*id).data();
    let mut contexts = Vec::with_capacity(positions.len() * d);
    let mut sum = vec![0.; d];
    let mut cursor = 0;
    for &index in positions {
        let at = index as usize;
        let start = at / time * time + graph.evidence_after.unwrap_or(0);
        let end = if graph.evidence_after.is_some() {
            at.max(start)
        } else {
            at + 1
        };
        if cursor <= start || cursor > end {
            cursor = start;
            sum.fill(0.);
        }
        for row in raw[cursor * d..end * d].chunks_exact(d) {
            for (x, &v) in sum.iter_mut().zip(row) {
                *x += v;
            }
        }
        cursor = end;
        contexts.extend(normalized_sum(&sum)?);
    }
    Ok(contexts)
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeStats {
    pub mean_gain: f64,
    pub primary_accuracy: f64,
}
pub(super) struct Feedback {
    pub gradients: BTreeMap<String, Vec<f64>>,
    pub stats: ProbeStats,
}

pub(super) fn utility_gradients(
    graph: &Graph,
    weights: &Weights,
    targets: &[u8],
    utility: Utility,
) -> Result<Feedback> {
    let logits = graph.tape.node_value(graph.logits);
    if logits.shape()[0] != targets.len() {
        return Err(Error::Shape("wrong route target count".into()));
    }
    let features = graph.tape.node_value(graph.features);
    let d = features.shape()[1];
    let mut grads = BTreeMap::new();
    let mut hits = 0.;
    let rewards: Vec<_> = logits
        .data()
        .chunks_exact(512)
        .zip(targets.chunks_exact(2))
        .map(|(pair, y)| {
            let (gain, hit) = utility.reward(pair, y[0]);
            hits += hit;
            gain
        })
        .collect();
    let context = contexts(graph, d)?;
    let extra = if context.is_empty() || graph.evidence_after.is_some() {
        0
    } else {
        d
    };
    for (name, width) in [("utility", d), ("verify", 2 * d)] {
        let mut dw = vec![0.; width + extra];
        let mut input = Vec::with_capacity(width + extra);
        let mut db = 0.;
        for (i, (x, &reward)) in features
            .data()
            .chunks_exact(2 * d)
            .zip(&rewards)
            .enumerate()
        {
            input.clear();
            if graph.evidence_after.is_some() {
                input.extend_from_slice(&context[i * d..(i + 1) * d]);
                input.extend_from_slice(&x[d..width]);
            } else {
                input.extend_from_slice(&x[..width]);
                input.extend_from_slice(&context[i * extra..(i + 1) * extra]);
            }
            let error = (estimate(weights, name, &input)? - reward) * 2. / targets.len() as f64;
            db += error;
            for (v, &a) in dw.iter_mut().zip(&input) {
                *v += a * error;
            }
        }
        grads.insert(format!("{name}.weight"), dw);
        grads.insert(format!("{name}.bias"), vec![db]);
    }
    Ok(Feedback {
        gradients: grads,
        stats: ProbeStats {
            mean_gain: rewards.iter().sum::<f64>() / rewards.len() as f64,
            primary_accuracy: hits / rewards.len() as f64,
        },
    })
}
