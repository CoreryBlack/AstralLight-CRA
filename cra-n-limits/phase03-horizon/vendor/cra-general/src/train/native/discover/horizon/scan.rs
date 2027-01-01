//! Fixed-width inference kernel for the native prior-context working scan.
//! The same model handles both ports. Reuse the encodings of event types,
//! never a sequence response. All training gradients remain on the full tape.
mod train;
use super::super::W;
use crate::{
    Error, Result,
    core::evolution::ReadMode,
    lm::{GeneralCraLm, TokenBatch, port_cell::V, working::EventBatch},
    math::{erf::gelu, sigmoid, softmax_forward},
};
pub use train::Fused;
type Row = [f64; W];
const HEADS: usize = 4;
const WIDTH: usize = W / HEADS;

fn stat(x: Row) -> (Row, f64) {
    let mean = x.iter().sum::<f64>() / W as f64;
    let v = x.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / W as f64;
    let inv = 1. / (v + 1e-5).sqrt();
    (x.map(|y| (y - mean) * inv), inv)
}
fn normalize(x: Row) -> Row {
    stat(x).0
}
#[inline]
fn affine<const N: usize, const M: usize>(
    weight: &[f64],
    b: Option<&[f64]>,
    a: [f64; N],
) -> [f64; M] {
    let mut y = [0.; M];
    if let Some(z) = b {
        y.copy_from_slice(z)
    }
    assert_eq!(weight.len(), N * M);
    for (row, out) in weight.chunks_exact(N).zip(&mut y) {
        for j in 0..N {
            *out += a[j] * row[j];
        }
    }
    y
}
#[derive(Clone, Copy)]
struct Event {
    input: Row,
    stimulus: Row,
    query: Row,
    gate: Row,
    value: Row,
}
struct Weights<'a> {
    address: &'a [f64],
    content: &'a [f64],
    output: &'a [f64],
    gain: &'a [f64],
    l: &'a [f64],
    r: &'a [f64],
    a: &'a [f64],
    b: &'a [f64],
    c: &'a [f64],
    d: &'a [f64],
    w: &'a [f64],
    bias: &'a [f64],
}
impl<'a> Weights<'a> {
    fn load(lm: &'a GeneralCraLm) -> Self {
        let get = |key: &str| lm.weights().tensor(key).unwrap().data();
        Self {
            address: get("core.address.weight"),
            content: get("core.content.weight"),
            output: get("core.stream_output.weight"),
            gain: &get("position_embedding.weight")[W..],
            l: get("core.pair_left_role"),
            r: get("core.pair_right_role"),
            a: get("core.pair_value.0.weight"),
            b: get("core.pair_value.0.bias"),
            c: get("core.pair_value.2.weight"),
            d: get("core.pair_value.2.bias"),
            w: get("lm_head.weight"),
            bias: get("lm_head.bias"),
        }
    }
    fn bind(&self, left: Row, right: Row) -> Row {
        let mut xy = [0.; 2 * W];
        for k in 0..W {
            xy[k] = left[k] + self.l[k];
            xy[k + W] = right[k] + self.r[k];
        }
        let hidden: Row = affine(self.a, Some(self.b), xy);
        affine(self.c, Some(self.d), hidden.map(gelu))
    }
}
pub(in crate::train::native::discover) struct Kernel {
    events: [Event; V],
    pub(in crate::train::native::discover) prior: bool,
}
impl Kernel {
    pub(in crate::train::native::discover) fn new(lm: &GeneralCraLm) -> Result<Self> {
        assert_eq!((lm.config().max_tokens, lm.config().width), (5, W));
        let batch = TokenBatch::from_i64(vec![V, 1], (0..V as i64).collect(), None)?;
        let tape = lm.forward_controlled(&batch, ReadMode::Full)?;
        Ok(Self::encode(lm, tape.value("core.output").unwrap().data()))
    }
    fn encode(lm: &GeneralCraLm, flat: &[f64]) -> Self {
        let w = Weights::load(lm);
        let events = std::array::from_fn(|k| {
            let input = normalize(flat[k * W..(k + 1) * W].try_into().unwrap());
            let query: Row = affine(w.content, None, input);
            Event {
                input,
                query,
                gate: query.map(sigmoid),
                stimulus: affine(w.address, None, input),
                value: affine(w.output, None, input),
            }
        });
        Self {
            events,
            prior: true,
        }
    }
    fn record<const TRAIN: bool>(
        &self,
        p: &Weights,
        seq: &[usize],
        window: usize,
        ticks: &mut Vec<train::Tick>,
    ) -> Result<[f64; V]> {
        let mut state = [0.; W];
        let mut trace = [0.; W];
        let mut keys = Vec::<Row>::with_capacity(seq.len());
        let mut score = [0.; 64];
        for (i, &z) in seq.iter().enumerate() {
            let e = &self.events[z];
            let mut h: Row = std::array::from_fn(|t| state[t] * e.gate[t]);
            let key: Row = affine(p.address, None, h);
            let code: Row = std::array::from_fn(|t| key[t].tanh() * trace[t]);
            let interaction: Row = affine(p.output, None, code);
            for j in 0..W {
                h[j] += interaction[j] * (1. / W as f64);
            }
            // Training is the native prior-state model. "cut" replaces
            // only its memory key with the event's own address at inference.
            keys.push(if TRAIN || self.prior {
                affine(p.address, None, normalize(state))
            } else {
                e.stimulus
            });
            let start = (i + 1).saturating_sub(window);
            let mut weights = if TRAIN {
                vec![[0.; HEADS]; i + 1]
            } else {
                vec![]
            };
            let mut message = [0.; W];
            for head in 0..HEADS {
                let rr = head * WIDTH..(head + 1) * WIDTH;
                for s in start..=i {
                    let dot: f64 = rr.clone().map(|j| e.query[j] * keys[s][j]).sum();
                    score[s] = dot * (1. / (WIDTH as f64).sqrt());
                }
                let weight = softmax_forward(&score[start..=i])?;
                if TRAIN {
                    for (s, &a) in weight.iter().enumerate() {
                        weights[s + start][head] = a;
                    }
                }
                for j in rr {
                    let mut msg = 0.;
                    for (s, a) in weight.iter().enumerate() {
                        msg += a * self.events[seq[s + start]].value[j];
                    }
                    message[j] = msg;
                    h[j] += e.gate[j] * msg;
                }
            }
            if TRAIN {
                ticks.push(train::Tick {
                    state,
                    trace,
                    h,
                    key: *keys.last().unwrap(),
                    d: key.map(f64::tanh),
                    message,
                    weights,
                    id: z,
                });
            }
            if i + 1 == seq.len() {
                let mut hidden: Row = affine(p.output, None, h);
                for j in 0..W {
                    hidden[j] += e.input[j];
                }
                return Ok(affine(p.w, Some(p.bias), hidden));
            }
            let step = p.bind(h, e.input).map(f64::tanh);
            let prior: Row = affine(p.content, None, state);
            let mut change = [0.; W];
            let mut next = [0.; W];
            for j in 0..W {
                let write = sigmoid(e.stimulus[j] + prior[j]);
                next[j] = state[j] * (1. - write) + step[j] * write;
                change[j] = next[j] - state[j];
            }
            let past: Row = affine(p.address, None, trace);
            let diff: Row = affine(p.content, None, change);
            for j in 0..W {
                let hold = sigmoid(past[j] + diff[j] + e.stimulus[j]);
                let v = p.gain[j] * trace[j]
                    + p.gain[W + j] * state[j]
                    + p.gain[2 * W + j] * change[j]
                    + p.gain[3 * W + j] * e.input[j];
                trace[j] = trace[j] * hold + v.tanh() * (1. - hold);
            }
            state = next;
        }
        Err(Error::Shape("empty event stream".into()))
    }
    pub(in crate::train::native::discover) fn logits(
        &self,
        lm: &GeneralCraLm,
        b: &EventBatch,
        window: usize,
    ) -> Result<Vec<[f64; V]>> {
        let n = b.steps.first().map_or(0, Vec::len);
        if n == 0
            || window == 0
            || b.steps.len() > 64
            || b.events.shape != [V, 1]
            || !b.events.ids.iter().copied().eq(0..V as i64)
            || b.events.valid.data().iter().any(|x| !*x)
            || b.steps
                .iter()
                .any(|s| s.len() != n || s.iter().any(|&j| j as usize >= V))
        {
            return Err(Error::Shape("invalid compact route stream".into()));
        }
        let p = Weights::load(lm);
        (0..n)
            .map(|i| {
                let seq = b.steps.iter().map(|s| s[i] as usize).collect::<Vec<_>>();
                self.record::<false>(&p, &seq, window, &mut vec![])
            })
            .collect()
    }
    pub(in crate::train::native::discover) fn respond(
        &self,
        lm: &GeneralCraLm,
        b: &EventBatch,
        window: usize,
    ) -> Result<(Vec<u8>, usize)> {
        let scores = self.logits(lm, b, window)?;
        let mut v = Vec::with_capacity(scores.len());
        for r in scores {
            if !r.iter().all(|u| u.is_finite()) {
                return Err(Error::Value("nonfinite prediction".into()));
            }
            v.push((0..V).max_by(|&i, &j| r[i].total_cmp(&r[j])).unwrap() as u8);
        }
        Ok((
            v,
            b.steps.len() * (size_of::<Row>() + size_of::<usize>()) + 64 * size_of::<f64>(),
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::port_cell::events;
    use crate::train::native::discover::Family;
    #[test]
    fn tape_and_kernel_agree_with_and_without_truncation() -> Result<()> {
        for s in [0, 69, 305] {
            let lm = GeneralCraLm::fresh(V, W, 5, s)?;
            for family in [Family::Prior, Family::Heads] {
                let mut k = Kernel::new(&lm)?;
                k.prior = family == Family::Prior;
                for n in [1, 2, 3, 5, 6, 14, 37, 63, 64] {
                    let b = events(
                        &(0..4)
                            .map(|j| (0..n).map(|t| (t * t + j * 3 + t * j) % V).collect())
                            .collect::<Vec<_>>(),
                    )?;
                    for w in [1, 5, 64] {
                        let v = k.logits(&lm, &b, w)?;
                        let slow = lm.continue_events_with_window(
                            &b,
                            ReadMode::Full,
                            family.mode(0),
                            None,
                            w,
                        )?;
                        assert_eq!(v.as_flattened(), slow.logits().data(), "{s} {w} {n}");
                    }
                }
            }
        }
        Ok(())
    }
}
