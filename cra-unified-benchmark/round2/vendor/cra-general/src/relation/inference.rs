//! Inference snapshot for structured position reads. Fold the linear maps
//! across dot products and weighted sums. No activations depend on a previous
//! call, and training continues to use the original tape.
use super::{ReadMode, RelationBatch, RelationReader};
use crate::{Error, Result, Tensor, math};

/// Immutable CPU snapshot. Recompile after changing weights. Reassociation
/// changes FP rounding, so near ties may differ from taped execution.
pub struct CompiledReader {
    limit: usize,
    states: usize,
    init: Tensor,
    bias: Vec<f64>,
    slot: Vec<f64>,
    direct: Tensor,
    indirect: Tensor,
    output: Tensor,
}

impl RelationReader {
    pub fn compile_position(&self) -> Result<CompiledReader> {
        if self.mode == ReadMode::Full {
            return Err(Error::Config(
                "pair and write paths cannot be folded into a position read".into(),
            ));
        }
        let get = |name| self.weights.tensor(name).expect("position parameter");
        let w = self.core.width;
        let k = self.core.input_width - self.states;
        // score = key^T A^T (Qx + S tanh(Ix+b+slot)) / sqrt(w)
        let mut address_t = Tensor::zeros(vec![k, w])?;
        for (i, &x) in get("address.weight").data().iter().enumerate() {
            address_t.data_mut()[(i % k) * w + i / k] = x * math::inv_sqrt(w);
        }
        let payload = product(get("read_payload.weight"), get("content.weight"))?;
        Ok(CompiledReader {
            limit: self.core.max_tokens,
            states: self.states,
            init: get("init_target.weight").clone(),
            bias: get("init_target.bias").data().to_vec(),
            slot: get("slot_ids").data().to_vec(),
            direct: product(&address_t, get("position_query_x.weight"))?,
            indirect: product(&address_t, get("position_query_state.weight"))?,
            output: product(get("output.weight"), &payload)?,
        })
    }
}

fn product(left: &Tensor, right: &Tensor) -> Result<Tensor> {
    let inner = left.shape()[1];
    let cols = right.shape()[1];
    debug_assert_eq!(inner, right.shape()[0]);
    let mut result = Tensor::zeros(vec![left.shape()[0], cols])?;
    for (row, out) in left
        .data()
        .chunks_exact(inner)
        .zip(result.data_mut().chunks_exact_mut(cols))
    {
        for (&weight, source) in row.iter().zip(right.data().chunks_exact(cols)) {
            for (y, &x) in out.iter_mut().zip(source) {
                *y += weight * x;
            }
        }
    }
    if !result.is_finite() {
        return Err(Error::NonFinite("compiled projection".into()));
    }
    Ok(result)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0., |s, (&x, &y)| s + x * y)
}

fn normalize(x: &mut [f64]) -> Result<()> {
    if !math::all_finite(x) {
        return Err(Error::NonFinite("compiled scores".into()));
    }
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for val in x.iter_mut() {
        *val = (*val - max).exp();
        sum += *val;
    }
    for val in x {
        *val /= sum;
    }
    Ok(())
}

impl CompiledReader {
    /// State and relation feature widths, then maximum number of fact rows.
    pub(crate) fn dimensions(&self) -> (usize, usize, usize) {
        (
            self.states,
            self.init.shape()[1] - self.states,
            self.limit - 1,
        )
    }

    /// Reuse one scratch buffer per intermediate across all rows and hops.
    pub fn logits(&self, batch: &RelationBatch) -> Result<Tensor> {
        self.execute(batch, false)
    }

    /// For deterministic transitions on discrete states, feed the winning
    /// class back as a one-hot vector. Ties use the lowest index. This changes
    /// multi-hop semantics and is never used for the differentiable trainer.
    pub fn greedy_logits(&self, batch: &RelationBatch) -> Result<Tensor> {
        self.execute(batch, true)
    }

    fn execute(&self, batch: &RelationBatch, greedy: bool) -> Result<Tensor> {
        let v = self.states;
        let k = self.init.shape()[1];
        let r = k - v;
        let w = self.bias.len();
        let (b, f) = batch.validate(v, k, self.limit)?;
        let mut result = Tensor::zeros(vec![b, v])?;
        let mut input = vec![0.; k];
        let mut hidden = vec![0.; w];
        let mut query = vec![0.; k];
        let mut scores = vec![0.; f];
        let mut read = vec![0.; v];
        for (i, output) in result.data_mut().chunks_exact_mut(v).enumerate() {
            let keys = &batch.keys.data()[i * f * k..(i + 1) * f * k];
            let values = &batch.values.data()[i * f * v..(i + 1) * f * v];
            input[..v].copy_from_slice(&batch.start.data()[i * v..(i + 1) * v]);
            for (hop, step) in batch.steps.iter().enumerate() {
                if hop > 0 {
                    if greedy {
                        let best = (1..v)
                            .fold(0, |best, i| if output[i] > output[best] { i } else { best });
                        input[..v].fill(0.);
                        input[best] = 1.;
                    } else {
                        input[..v].copy_from_slice(output);
                        normalize(&mut input[..v])?;
                    }
                }
                input[v..].copy_from_slice(&step.data()[i * r..(i + 1) * r]);
                for (j, row) in self.init.data().chunks_exact(k).enumerate() {
                    let pre = self.bias[j] + dot(row, &input) + self.slot[j];
                    if !pre.is_finite() {
                        return Err(Error::NonFinite("compiled slot".into()));
                    }
                    hidden[j] = pre.tanh();
                }
                for (j, q) in query.iter_mut().enumerate() {
                    *q = dot(&self.direct.data()[j * k..(j + 1) * k], &input)
                        + dot(&self.indirect.data()[j * w..(j + 1) * w], &hidden);
                }
                for (score, key) in scores.iter_mut().zip(keys.chunks_exact(k)) {
                    *score = dot(&query, key);
                }
                normalize(&mut scores)?;
                read.fill(0.);
                for (&p, value) in scores.iter().zip(values.chunks_exact(v)) {
                    for (y, &x) in read.iter_mut().zip(value) {
                        *y += p * x;
                    }
                }
                for (y, row) in output.iter_mut().zip(self.output.data().chunks_exact(v)) {
                    *y = dot(row, &read);
                }
                if !math::all_finite(output) {
                    return Err(Error::NonFinite("compiled logits".into()));
                }
            }
        }
        Ok(result)
    }
}

// JSON stores just the inference matrices, with explicit dimensions. Deserialize
// into the wire format first so invalid shapes cannot reach the hot loop.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u32,
    max_tokens: usize,
    states: usize,
    key_width: usize,
    init: Vec<f64>,
    bias: Vec<f64>,
    slot: Vec<f64>,
    direct: Vec<f64>,
    indirect: Vec<f64>,
    output: Vec<f64>,
}

impl CompiledReader {
    /// Serialize inference weights only, excluding examples and optimizer state.
    pub fn to_json(&self) -> Result<String> {
        let snapshot = Snapshot {
            version: 1,
            max_tokens: self.limit,
            states: self.states,
            key_width: self.init.shape()[1],
            init: self.init.data().to_vec(),
            bias: self.bias.clone(),
            slot: self.slot.clone(),
            direct: self.direct.data().to_vec(),
            indirect: self.indirect.data().to_vec(),
            output: self.output.data().to_vec(),
        };
        serde_json::to_string(&snapshot).map_err(|err| Error::Value(err.to_string()))
    }

    /// Restore a versioned inference snapshot. This cannot resume training.
    pub fn from_json(json: &str) -> Result<Self> {
        let snapshot: Snapshot =
            serde_json::from_str(json).map_err(|err| Error::Value(err.to_string()))?;
        let (v, k, w) = (snapshot.states, snapshot.key_width, snapshot.bias.len());
        if snapshot.version != 1
            || snapshot.max_tokens < 2
            || v < 2
            || k <= v
            || w == 0
            || snapshot.slot.len() != w
        {
            return Err(Error::Config("invalid relation inference snapshot".into()));
        }
        Ok(Self {
            limit: snapshot.max_tokens,
            states: v,
            init: Tensor::from_vec(vec![w, k], snapshot.init)?,
            bias: snapshot.bias,
            slot: snapshot.slot,
            direct: Tensor::from_vec(vec![k, k], snapshot.direct)?,
            indirect: Tensor::from_vec(vec![k, w], snapshot.indirect)?,
            output: Tensor::from_vec(vec![v, v], snapshot.output)?,
        })
    }
}
