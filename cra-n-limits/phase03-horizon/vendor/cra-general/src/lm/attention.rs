//! Causal content routing between events in the CRA working scan.
//! The projections are parameters of the original cell. A cache holds only past
//! keys and values from the same stream. Detachment is restricted to chunk boundaries.
use crate::{
    Error, Result, Tensor,
    rng::SplitMix64,
    tape::{
        Check::Full,
        NodeId, Tape,
        ops_elementwise::{affine, concat_last, softmax},
        ops_index::{permute, reshape},
        ops_pair::matmul,
    },
};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routing {
    Content,
    Uniform,
    /// Fixed per head and lag, independent of input. Used as a negative control.
    Random(u64),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attention {
    pub heads: usize,
    pub routing: Routing,
}
impl Attention {
    pub fn content(heads: usize) -> Self {
        Self {
            heads,
            routing: Routing::Content,
        }
    }
    pub(crate) fn validate(self, width: usize) -> Result<()> {
        if self.heads == 0 || self.heads > width || width % self.heads != 0 {
            return Err(Error::Config(
                "attention heads must divide the working width".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
struct Entry {
    key: NodeId,
    value: NodeId,
}

pub(super) struct History {
    pub(super) config: Attention,
    window: usize,
    entries: VecDeque<Entry>,
    rows: Vec<NodeId>,
}
impl History {
    pub(super) fn new(config: Attention, window: usize) -> Self {
        Self {
            config,
            window,
            entries: VecDeque::new(),
            rows: Vec::new(),
        }
    }
    pub(super) fn bytes(&self, tape: &Tape) -> usize {
        self.entries
            .iter()
            .map(|r| (tape.node_value(r.key).numel() + tape.node_value(r.value).numel()) * 8)
            .sum()
    }
    pub(super) fn row<'a>(&self, tape: &'a Tape, t: usize) -> Option<&'a Tensor> {
        self.rows.get(t).map(|&k| tape.node_value(k))
    }
    pub(super) fn restore(&mut self, tape: &mut Tape, prev: &Self, old: &Tape) -> Result<()> {
        if self.config != prev.config || self.window != prev.window {
            return Err(Error::Shape("changed event routing on continuation".into()));
        }
        let mut detached = |id| {
            let t = old.node_value(id);
            tape.constant(t.shape().to_vec(), t.data().to_vec())
        };
        for e in &prev.entries {
            self.entries.push_back(Entry {
                key: detached(e.key)?,
                value: detached(e.value)?,
            });
        }
        Ok(())
    }

    /// Includes the current event. The time dimension is built from the prefix
    /// only. No operation combines the batch or head dimensions.
    pub(super) fn read(
        &mut self,
        tape: &mut Tape,
        query: NodeId,
        key: NodeId,
        value: NodeId,
    ) -> Result<NodeId> {
        let (batch, width) = (tape.node_shape(query)[0], tape.node_shape(query)[1]);
        let h = self.config.heads;
        let d = width / h;
        self.entries.push_back(Entry { key, value });
        let count = self.entries.len();
        let stack = |tape: &mut Tape, keys: bool| -> Result<NodeId> {
            let mut all = self
                .entries
                .iter()
                .map(|v| if keys { v.key } else { v.value });
            // Keep the short path allocation-free. Use a balanced concatenation
            // tree for larger prefixes, avoiding a quadratic copy per step.
            fn join(t: &mut Tape, x: &[NodeId]) -> Result<NodeId> {
                if x.len() == 1 {
                    return Ok(x[0]);
                }
                let (u, v) = x.split_at(x.len() / 2);
                let a = join(t, u)?;
                let b = join(t, v)?;
                concat_last(t, "event prefix", &Full, a, b)
            }
            let memory = if count <= 5 {
                let mut row = all.next().expect("includes self");
                for id in all {
                    row = concat_last(tape, "event prefix", &Full, row, id)?;
                }
                row
            } else {
                join(tape, &all.collect::<Vec<_>>())?
            };
            let memory = reshape(tape, "event heads", &Full, memory, vec![batch, count, h, d])?;
            permute(
                tape,
                "separate event sources",
                &Full,
                memory,
                if keys {
                    vec![0, 2, 3, 1]
                } else {
                    vec![0, 2, 1, 3]
                },
            )
        };
        let scores = match self.config.routing {
            Routing::Content => {
                let q = reshape(tape, "shared query", &Full, query, vec![batch, h, 1, d])?;
                let keys = stack(tape, true)?;
                let sim = matmul(tape, "event query and key", &Full, q, keys)?;
                let sim = affine(
                    tape,
                    "event attention scale",
                    &Full,
                    sim,
                    1. / (d as f64).sqrt(),
                    0.,
                )?;
                reshape(tape, "event scores", &Full, sim, vec![batch * h, count])?
            }
            routing => {
                let mut fixed = vec![0.; h * count];
                if let Routing::Random(seed) = routing {
                    for (i, row) in fixed.chunks_exact_mut(count).enumerate() {
                        let mut rng =
                            SplitMix64::new(seed ^ (i as u64).wrapping_mul(0x9e3779b97f4a7c15));
                        for s in row.iter_mut().rev() {
                            *s = rng.uniform(1.);
                        }
                    }
                }
                tape.constant(vec![batch * h, count], fixed.repeat(batch))?
            }
        };
        let weights = softmax(tape, "relative event attention", &Full, scores)?;
        let vis = reshape(
            tape,
            "event attention map",
            &Full,
            weights,
            vec![batch, h, count],
        )?;
        self.rows.push(vis);
        let w = reshape(tape, "causal routing", &Full, vis, vec![batch, h, 1, count])?;
        let values = stack(tape, false)?;
        let message = matmul(tape, "weighted event message", &Full, w, values)?;
        if self.entries.len() == self.window {
            self.entries.pop_front();
        }
        reshape(
            tape,
            "joined event heads",
            &Full,
            message,
            vec![batch, width],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        core::evolution::ReadMode,
        lm::{
            GeneralCraLm, TokenBatch,
            working::{EventBatch, WorkingMode},
        },
    };
    fn batch(frames: &[[u32; 2]]) -> EventBatch {
        EventBatch {
            events: TokenBatch::from_i64(vec![5, 1], vec![1, 2, 3, 4, 5], None).unwrap(),
            steps: frames.iter().map(|x| x.to_vec()).collect(),
        }
    }
    #[test]
    fn prefix_capacity_is_independent_of_event_length() -> Result<()> {
        let m = GeneralCraLm::fresh(12, 8, 5, 144)?;
        let mode = WorkingMode::Prior(Attention::content(2));
        let stream: Vec<_> = (0..41).map(|j| [j % 5, (j + 2) % 5]).collect();
        let run = |r: &[[u32; 2]], n: usize, prev| {
            m.continue_events_with_window(&batch(r), ReadMode::Full, mode, prev, n)
        };
        assert!(run(&stream, 0, None).is_err());
        let full = run(&stream, 40, None)?;
        let limited = run(&stream, 5, None)?;
        let prefix = run(&stream[..7], 40, None)?;
        assert!(run(&stream[7..], 5, Some(&prefix)).is_err());
        let rest = run(&stream[7..], 40, Some(&prefix))?;
        for i in 0..41 {
            if i < 5 {
                assert_eq!(
                    full.logits_at(i).unwrap().data(),
                    limited.logits_at(i).unwrap().data()
                );
            }
            if i >= 7 {
                assert_eq!(
                    full.logits_at(i).unwrap().data(),
                    rest.logits_at(i - 7).unwrap().data()
                );
            }
            assert_eq!(full.attention(i).unwrap().shape(), [2, 2, (i + 1).min(40)]);
        }
        assert_eq!(full.attention_cache_bytes(), 39 * 2 * 2 * 8 * 8);
        assert_ne!(full.logits().data(), limited.logits().data());
        Ok(())
    }
    #[test]
    fn attention_is_causal_batch_isolated_and_chunk_invariant() -> Result<()> {
        let m = GeneralCraLm::fresh(12, 8, 5, 144)?;
        let steps = [
            [0, 1],
            [1, 4],
            [2, 4],
            [1, 2],
            [4, 0],
            [1, 3],
            [4, 0],
            [3, 2],
            [2, 1],
            [3, 1],
        ];
        for route in [Routing::Content, Routing::Uniform, Routing::Random(897)] {
            let a = Attention {
                heads: 2,
                routing: route,
            };
            for mode in [
                WorkingMode::Attentive(a),
                WorkingMode::Contextual(a),
                WorkingMode::Block(a),
                WorkingMode::Keyed(a),
                WorkingMode::Prior(a),
            ] {
                let full = m.forward_events(&batch(&steps), ReadMode::Full, mode)?;
                let mut other = steps;
                for (j, q) in other.iter_mut().enumerate() {
                    q[1] = (q[1] + 3) % 5;
                    if j >= 7 {
                        q[0] = (q[0] + 1) % 5;
                    }
                }
                let comparison = m.forward_events(&batch(&other), ReadMode::Full, mode)?;
                let mut varied = false;
                for t in 0..steps.len() {
                    let a = full.attention(t).unwrap();
                    let visible = (t + 1).min(5);
                    assert_eq!(a.shape(), [2, 2, visible]);
                    for row in a.data().chunks_exact(visible) {
                        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
                        varied |= row.iter().any(|x| (*x - 1. / visible as f64).abs() > 1e-6);
                    }
                    if t < 7 {
                        assert_eq!(
                            &full.logits_at(t).unwrap().data()[..12],
                            &comparison.logits_at(t).unwrap().data()[..12]
                        );
                    }
                }
                assert_eq!(varied, route != Routing::Uniform);
                assert_eq!(full.attention_cache_bytes(), 4 * 2 * 8 * 2 * 8);
                let prefix = m.forward_events(&batch(&steps[..6]), ReadMode::Full, mode)?;
                let cont =
                    m.continue_events(&batch(&steps[6..]), ReadMode::Full, mode, Some(&prefix))?;
                for i in 0..4 {
                    assert_eq!(
                        full.logits_at(i + 6).unwrap().data(),
                        cont.logits_at(i).unwrap().data()
                    );
                    assert_eq!(
                        full.attention(i + 6).unwrap().data(),
                        cont.attention(i).unwrap().data()
                    );
                    assert_eq!(
                        full.state(i + 6).unwrap().data(),
                        cont.state(i).unwrap().data()
                    );
                }
                assert!(
                    m.continue_events(
                        &batch(&steps[6..]),
                        ReadMode::Full,
                        WorkingMode::Adaptive,
                        Some(&prefix)
                    )
                    .is_err()
                );
                assert!(
                    m.continue_events(
                        &batch(&steps[6..]),
                        ReadMode::Full,
                        WorkingMode::Attentive(Attention::content(1)),
                        Some(&prefix)
                    )
                    .is_err()
                );
            }
        }
        for h in [0, 3, 16] {
            assert!(
                m.forward_events(
                    &batch(&steps),
                    ReadMode::Full,
                    WorkingMode::Attentive(Attention::content(h))
                )
                .is_err()
            );
        }
        Ok(())
    }
    #[test]
    fn attention_matches_independent_head_sum() -> Result<()> {
        let mut tape = Tape::new();
        let mut ctx = History::new(Attention::content(2), 4);
        let keys = [
            [0.4, -0.5, 0.1, 0.8],
            [-0.5, 0.3, 0.1, 1.0],
            [1.4, 0.7, -1.0, 0.2],
        ];
        let vals = [
            [0.8, -1.1, 0.6, 0.2],
            [0.7, -0.2, 0.4, 1.1],
            [-0.1, 0.9, -0.5, -0.1],
        ];
        for t in 0..3 {
            let q = tape.constant(vec![1, 4], vals[t].to_vec())?;
            let k = tape.constant(vec![1, 4], keys[t].to_vec())?;
            let v = tape.constant(vec![1, 4], vals[t].to_vec())?;
            let out = ctx.read(&mut tape, q, k, v)?;
            for h in 0..2 {
                let a = (0..=t)
                    .map(|i| {
                        ((vals[t][h * 2] * keys[i][h * 2]
                            + vals[t][h * 2 + 1] * keys[i][h * 2 + 1])
                            / 2f64.sqrt())
                        .exp()
                    })
                    .collect::<Vec<_>>();
                for j in h * 2..h * 2 + 2 {
                    let wanted = a.iter().zip(&vals).map(|(x, v)| x * v[j]).sum::<f64>()
                        / a.iter().sum::<f64>();
                    assert!((tape.node_value(out).data()[j] - wanted).abs() < 1e-12);
                }
            }
        }
        Ok(())
    }
}
