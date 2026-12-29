//! Independent f64 oracle for the packed continuous dual-read path.
//!
//! This file deliberately has no crate imports or device code.  Callers may feed
//! already-projected q/k/v/relation_q/left/right rows, or use the small named
//! projection helpers below.  Pair choices are supplied as a reference-ID ledger;
//! this module never proposes, sorts, or truncates pairs.

use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    pub rows: usize,
    pub cols: usize,
    /// Row-major coefficients.
    pub data: Vec<f64>,
}

impl Dense {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, String> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(data.len()) {
            return Err("invalid dense matrix shape".into());
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err("non-finite dense matrix value".into());
        }
        Ok(Self { rows, cols, data })
    }

    pub fn apply(&self, x: &[f64]) -> Result<Vec<f64>, String> {
        if x.len() != self.cols {
            return Err("dense input width mismatch".into());
        }
        Ok((0..self.rows)
            .map(|r| dot(&self.data[r * self.cols..(r + 1) * self.cols], x))
            .collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairRef {
    pub left: u64,
    pub right: u64,
}

#[derive(Clone, Debug)]
pub struct Fixture {
    pub batch: usize,
    pub context: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub state_width: usize,
    pub relation_width: usize,
    /// `None` marks padding. Segment IDs are only meaningful for valid rows.
    pub segment_ids: Vec<Option<u32>>,
    /// Stable caller-owned identities; pair endpoints refer to these IDs.
    pub reference_ids: Vec<u64>,
    /// Packed row-major tensors with first dimension `batch * context`.
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub relation_q: Vec<f64>,
    pub left: Vec<f64>,
    pub right: Vec<f64>,
    /// Explicit row-major pair ledger and its separately supplied counts.
    pub pairs: Vec<Vec<PairRef>>,
    pub pair_counts: Vec<usize>,
    pub pair_value_w: Dense, // [value_width, 2 * value_width + relation_width]
    /// Per-row pre-bias pair gate logits; scalar bias is added before sigmoid.
    pub gate_logits: Vec<f64>,
    pub gate_bias: f64,
    pub state: Vec<f64>,     // [batch * context, state_width]
    pub delta_w: Dense,      // [state_width, value_width]
    pub write_gate_w: Dense, // [state_width, state_width + value_width]
    pub write_gate_bias: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct PairTrace {
    pub left_row: usize,
    pub right_row: usize,
    pub feature: Vec<f64>,
    pub value_input: Vec<f64>,
    pub projected_value: Vec<f64>,
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub struct ReadTrace {
    pub candidates: Vec<usize>,
    pub position_weights: Vec<f64>,
    pub position_read: Vec<f64>,
    pub pair_traces: Vec<PairTrace>,
    pub pair_read: Vec<f64>,
    pub mix_gate: f64,
    pub mixed_read: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Forward {
    pub reads: Vec<Option<ReadTrace>>,
    pub states: Vec<Option<Vec<f64>>>,
}

#[derive(Clone, Debug)]
pub struct ReadCotangent {
    pub mixed_read: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct ReadGradients {
    pub dq: Vec<f64>,
    pub dk: Vec<f64>,
    pub dv: Vec<f64>,
    pub d_relation_q: Vec<f64>,
    pub d_left: Vec<f64>,
    pub d_right: Vec<f64>,
    pub d_pair_value_w: Vec<f64>,
    /// Derivative with respect to the pre-bias gate logit.
    pub d_gate: f64,
    pub d_gate_bias: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn softmax(scores: &[f64]) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let z: f64 = p.iter().sum();
    for x in &mut p {
        *x /= z;
    }
    p
}
fn row(x: &[f64], i: usize, width: usize) -> &[f64] {
    &x[i * width..(i + 1) * width]
}
fn add_scaled(dst: &mut [f64], src: &[f64], scale: f64) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += scale * s;
    }
}

impl Fixture {
    pub fn rows(&self) -> usize {
        self.batch * self.context
    }

    fn validate(&self) -> Result<BTreeMap<u64, usize>, String> {
        let n = self.rows();
        if n == 0
            || self.batch == 0
            || self.context == 0
            || self.key_width == 0
            || self.value_width == 0
            || self.state_width == 0
            || self.relation_width == 0
        {
            return Err("fixture dimensions must be nonzero".into());
        }
        let shapes = [
            (self.segment_ids.len(), n),
            (self.reference_ids.len(), n),
            (self.q.len(), n * self.key_width),
            (self.k.len(), n * self.key_width),
            (self.v.len(), n * self.value_width),
            (self.relation_q.len(), n * self.relation_width),
            (self.left.len(), n * self.relation_width),
            (self.right.len(), n * self.relation_width),
            (self.pairs.len(), n),
            (self.pair_counts.len(), n),
            (self.gate_logits.len(), n),
            (self.state.len(), n * self.state_width),
            (self.write_gate_bias.len(), self.state_width),
        ];
        if shapes.iter().any(|(actual, expected)| actual != expected)
            || self.pair_value_w.rows != self.value_width
            || self.pair_value_w.cols != 2 * self.value_width + self.relation_width
            || self.delta_w.rows != self.state_width
            || self.delta_w.cols != self.value_width
            || self.write_gate_w.rows != self.state_width
            || self.write_gate_w.cols != self.state_width + self.value_width
        {
            return Err("fixture tensor shape mismatch".into());
        }
        let mut ids = BTreeMap::new();
        for (i, id) in self.reference_ids.iter().copied().enumerate() {
            if ids.insert(id, i).is_some() {
                return Err("reference IDs must be unique".into());
            }
        }
        if self
            .pair_counts
            .iter()
            .zip(&self.pairs)
            .any(|(n, p)| *n != p.len())
        {
            return Err("pair count does not match supplied ledger".into());
        }
        if !self.gate_bias.is_finite() {
            return Err("non-finite pair gate bias".into());
        }
        Ok(ids)
    }
}

/// Forward all valid packed rows. Position candidates are valid causal rows in
/// the same batch and segment. The supplied relation ledger is authoritative.
pub fn forward(f: &Fixture) -> Result<Forward, String> {
    let ids = f.validate()?;
    let n = f.rows();
    let mut reads = vec![None; n];
    let mut states = vec![None; n];
    for query in 0..n {
        let Some(segment) = f.segment_ids[query] else {
            continue;
        };
        let batch = query / f.context;
        let start = batch * f.context;
        let candidates: Vec<usize> = (start..=query)
            .filter(|&i| f.segment_ids[i] == Some(segment))
            .collect();
        if candidates.is_empty() {
            return Err("valid query has no position keys".into());
        }
        let scale = (f.key_width as f64).sqrt();
        let position_weights = softmax(
            &candidates
                .iter()
                .map(|&i| dot(row(&f.q, query, f.key_width), row(&f.k, i, f.key_width)) / scale)
                .collect::<Vec<_>>(),
        );
        let mut position_read = vec![0.0; f.value_width];
        for (&i, &weight) in candidates.iter().zip(&position_weights) {
            add_scaled(&mut position_read, row(&f.v, i, f.value_width), weight);
        }

        let mut pair_traces = Vec::with_capacity(f.pair_counts[query]);
        let available: BTreeMap<usize, ()> = candidates.iter().map(|&i| (i, ())).collect();
        for pair in &f.pairs[query] {
            let li = *ids
                .get(&pair.left)
                .ok_or("pair left reference ID not found")?;
            let ri = *ids
                .get(&pair.right)
                .ok_or("pair right reference ID not found")?;
            if !available.contains_key(&li) || !available.contains_key(&ri) {
                return Err("pair endpoint is outside the valid causal segment prefix".into());
            }
            let feature: Vec<f64> = row(&f.left, li, f.relation_width)
                .iter()
                .zip(row(&f.right, ri, f.relation_width))
                .map(|(a, b)| a * b)
                .collect();
            let value_input = [
                row(&f.v, li, f.value_width),
                row(&f.v, ri, f.value_width),
                feature.as_slice(),
            ]
            .concat();
            let projected_value = f.pair_value_w.apply(&value_input)?;
            pair_traces.push(PairTrace {
                left_row: li,
                right_row: ri,
                feature,
                value_input,
                projected_value,
                weight: 0.0,
            });
        }
        let mut pair_read = vec![0.0; f.value_width];
        let mix_gate = if pair_traces.is_empty() {
            // Exact identity branch: no sigmoid, scaling, or arithmetic perturbation.
            0.0
        } else {
            let rq = row(&f.relation_q, query, f.relation_width);
            let pair_weights = softmax(
                &pair_traces
                    .iter()
                    .map(|p| dot(rq, &p.feature) / (f.relation_width as f64).sqrt())
                    .collect::<Vec<_>>(),
            );
            for (trace, weight) in pair_traces.iter_mut().zip(pair_weights) {
                trace.weight = weight;
                add_scaled(&mut pair_read, &trace.projected_value, weight);
            }
            sigmoid(f.gate_logits[query] + f.gate_bias)
        };
        let mixed_read = if pair_traces.is_empty() {
            position_read.clone()
        } else {
            position_read
                .iter()
                .zip(&pair_read)
                .map(|(p, r)| (1.0 - mix_gate) * p + mix_gate * r)
                .collect()
        };
        let delta = f.delta_w.apply(&mixed_read)?;
        let write_input = [row(&f.state, query, f.state_width), mixed_read.as_slice()].concat();
        let gates: Vec<f64> = f
            .write_gate_w
            .apply(&write_input)?
            .iter()
            .zip(&f.write_gate_bias)
            .map(|(g, b)| sigmoid(g + b))
            .collect();
        let state_after: Vec<f64> = row(&f.state, query, f.state_width)
            .iter()
            .zip(gates.iter().zip(delta))
            .map(|(s, (g, d))| s + g * d)
            .collect();
        reads[query] = Some(ReadTrace {
            candidates,
            position_weights,
            position_read,
            pair_traces,
            pair_read,
            mix_gate,
            mixed_read,
        });
        states[query] = Some(state_after);
    }

    Ok(Forward { reads, states })
}

/// Analytic VJP for a single row's mixed read. Gradients are returned in packed
/// tensor layout and accumulated in deterministic ledger order; repeated pair
/// endpoints therefore add into the same dV/dLeft/dRight rows.
pub fn vjp(
    f: &Fixture,
    out: &Forward,
    query: usize,
    cotangent: &ReadCotangent,
) -> Result<ReadGradients, String> {
    let _ = f.validate()?;
    if query >= f.rows() || cotangent.mixed_read.len() != f.value_width {
        return Err("VJP cotangent shape mismatch".into());
    }
    let trace = out
        .reads
        .get(query)
        .and_then(Option::as_ref)
        .ok_or("VJP query row is padding or absent")?;
    let n = f.rows();
    let mut g = ReadGradients {
        dq: vec![0.0; f.key_width],
        dk: vec![0.0; n * f.key_width],
        dv: vec![0.0; n * f.value_width],
        d_relation_q: vec![0.0; f.relation_width],
        d_left: vec![0.0; n * f.relation_width],
        d_right: vec![0.0; n * f.relation_width],
        d_pair_value_w: vec![0.0; f.pair_value_w.data.len()],
        d_gate: 0.0,
        d_gate_bias: 0.0,
    };
    let has_pairs = !trace.pair_traces.is_empty();
    let d_position: Vec<f64> = cotangent
        .mixed_read
        .iter()
        .map(|x| x * if has_pairs { 1.0 - trace.mix_gate } else { 1.0 })
        .collect();
    let d_pairs: Vec<f64> = cotangent
        .mixed_read
        .iter()
        .map(|x| x * trace.mix_gate)
        .collect();
    if has_pairs {
        g.d_gate = dot(
            &cotangent.mixed_read,
            &trace
                .pair_read
                .iter()
                .zip(&trace.position_read)
                .map(|(r, p)| r - p)
                .collect::<Vec<_>>(),
        ) * trace.mix_gate
            * (1.0 - trace.mix_gate);
        g.d_gate_bias = g.d_gate;
    }
    let inv_scale = 1.0 / (f.key_width as f64).sqrt();
    let q = row(&f.q, query, f.key_width);
    // Position softmax VJP and its shared key/value accumulation.
    for (&i, &weight) in trace.candidates.iter().zip(&trace.position_weights) {
        let centered: Vec<f64> = row(&f.v, i, f.value_width)
            .iter()
            .zip(&trace.position_read)
            .map(|(v, mean)| v - mean)
            .collect();
        let ds = weight * dot(&d_position, &centered);
        add_scaled(&mut g.dq, row(&f.k, i, f.key_width), ds * inv_scale);
        add_scaled(
            &mut g.dk[i * f.key_width..(i + 1) * f.key_width],
            q,
            ds * inv_scale,
        );
        add_scaled(
            &mut g.dv[i * f.value_width..(i + 1) * f.value_width],
            &d_position,
            weight,
        );
    }
    if has_pairs {
        let inv_scale = 1.0 / (f.relation_width as f64).sqrt();
        let rq = row(&f.relation_q, query, f.relation_width);
        for pair in &trace.pair_traces {
            let centered: Vec<f64> = pair
                .projected_value
                .iter()
                .zip(&trace.pair_read)
                .map(|(v, mean)| v - mean)
                .collect();
            let ds = pair.weight * dot(&d_pairs, &centered);
            add_scaled(&mut g.d_relation_q, &pair.feature, ds * inv_scale);
            let d_feature: Vec<f64> = rq.iter().map(|x| x * ds * inv_scale).collect();
            let mut d_input = vec![0.0; 2 * f.value_width + f.relation_width];
            for (o, &cotangent) in d_pairs.iter().enumerate() {
                let d_projected = pair.weight * cotangent;
                for c in 0..d_input.len() {
                    g.d_pair_value_w[o * d_input.len() + c] += d_projected * pair.value_input[c];
                    d_input[c] += f.pair_value_w.data[o * d_input.len() + c] * d_projected;
                }
            }
            add_scaled(
                &mut g.dv[pair.left_row * f.value_width..(pair.left_row + 1) * f.value_width],
                &d_input[..f.value_width],
                1.0,
            );
            add_scaled(
                &mut g.dv[pair.right_row * f.value_width..(pair.right_row + 1) * f.value_width],
                &d_input[f.value_width..2 * f.value_width],
                1.0,
            );
            let l = row(&f.left, pair.left_row, f.relation_width);
            let r = row(&f.right, pair.right_row, f.relation_width);
            for c in 0..f.relation_width {
                g.d_left[pair.left_row * f.relation_width + c] +=
                    d_input[2 * f.value_width + c] * r[c] + d_feature[c] * r[c];
                g.d_right[pair.right_row * f.relation_width + c] +=
                    d_input[2 * f.value_width + c] * l[c] + d_feature[c] * l[c];
            }
        }
    }
    Ok(g)
}

/// Deterministic batch=2, context=6 synthetic fixture. Widths 4/3 exercise
/// rectangular value projections; widths 64/64 provide the formal-width case.
pub fn deterministic_fixture(key_width: usize, value_width: usize) -> Fixture {
    assert!(key_width > 0 && value_width > 0);
    let batch = 2;
    let context = 6;
    let n = batch * context;
    let state_width = value_width;
    let relation_width = (key_width / 2).max(1);
    let segment_ids = vec![
        Some(10),
        Some(10),
        Some(10),
        None,
        Some(11),
        Some(11),
        Some(20),
        Some(20),
        Some(21),
        Some(21),
        Some(21),
        None,
    ];
    let reference_ids: Vec<u64> = (0..n)
        .map(|i| 0xCA00_0000_0000_0000u64 + (i as u64 * 37 + 11))
        .collect();
    let vals = |len: usize, salt: usize, amp: f64| -> Vec<f64> {
        (0..len)
            .map(|i| {
                (((i * 17 + salt * 29 + 3) as f64) * 0.173).sin() * amp
                    + (((i * 7 + salt) as f64) * 0.071).cos() * amp * 0.31
            })
            .collect()
    };
    let mut pairs = vec![Vec::new(); n];
    for query in 0..n {
        let Some(seg) = segment_ids[query] else {
            continue;
        };
        let start = (query / context) * context;
        let candidates: Vec<usize> = (start..=query)
            .filter(|&i| segment_ids[i] == Some(seg))
            .collect();
        // Forced ordered pairs; the final endpoint repeats across entries on
        // purpose to exercise deterministic accumulation in the VJP.
        if candidates.len() >= 2 {
            let a = candidates[0];
            let b = *candidates.last().unwrap();
            pairs[query].push(PairRef {
                left: reference_ids[a],
                right: reference_ids[b],
            });
            if candidates.len() >= 3 {
                pairs[query].push(PairRef {
                    left: reference_ids[candidates[1]],
                    right: reference_ids[b],
                });
            }
        }
    }
    let pair_counts = pairs.iter().map(Vec::len).collect();
    let pair_input = 2 * value_width + relation_width;
    Fixture {
        batch,
        context,
        key_width,
        value_width,
        state_width,
        relation_width,
        segment_ids,
        reference_ids,
        q: vals(n * key_width, 1, 0.37),
        k: vals(n * key_width, 2, 0.29),
        v: vals(n * value_width, 3, 0.41),
        relation_q: vals(n * relation_width, 4, 0.33),
        left: vals(n * relation_width, 5, 0.27),
        right: vals(n * relation_width, 6, 0.26),
        pairs,
        pair_counts,
        pair_value_w: Dense::new(
            value_width,
            pair_input,
            vals(value_width * pair_input, 7, 0.19),
        )
        .unwrap(),
        gate_logits: vals(n, 8, 0.42),
        gate_bias: -0.13,
        state: vals(n * state_width, 9, 0.21),
        delta_w: Dense::new(
            state_width,
            value_width,
            vals(state_width * value_width, 10, 0.16),
        )
        .unwrap(),
        write_gate_w: Dense::new(
            state_width,
            state_width + value_width,
            vals(state_width * (state_width + value_width), 11, 0.14),
        )
        .unwrap(),
        write_gate_bias: vals(state_width, 12, 0.11),
    }
}

pub fn small_fixture() -> Fixture {
    deterministic_fixture(4, 3)
}
pub fn formal_width_fixture() -> Fixture {
    deterministic_fixture(64, 64)
}

/// Pool an explicit list of final states and their latest reads. The score is
/// dot(pool_q, pool_w * final_state); output is the weighted latest read.
pub fn pool_latest(
    states: &[Vec<f64>],
    latest_reads: &[Vec<f64>],
    pool_q: &[f64],
    pool_w: &Dense,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    if states.is_empty()
        || states.len() != latest_reads.len()
        || pool_w.cols == 0
        || pool_q.len() != pool_w.rows
    {
        return Err("invalid pool inputs".into());
    }
    let keys: Vec<Vec<f64>> = states
        .iter()
        .map(|s| pool_w.apply(s))
        .collect::<Result<_, _>>()?;
    let weights = softmax(&keys.iter().map(|k| dot(pool_q, k)).collect::<Vec<_>>());
    let read_width = latest_reads.first().ok_or("empty latest reads")?.len();
    if latest_reads.iter().any(|r| r.len() != read_width) {
        return Err("latest read width mismatch".into());
    }
    let mut pooled = vec![0.0; read_width];
    for (read, weight) in latest_reads.iter().zip(&weights) {
        add_scaled(&mut pooled, read, *weight);
    }
    Ok((weights, pooled))
}
