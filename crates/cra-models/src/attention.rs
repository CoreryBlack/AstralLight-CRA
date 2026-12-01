use std::collections::BTreeMap;

use cra_reference::{FixedConfig, FixedLayer, HeadWeights, PairWeights, PoolWeights, WriteWeights};

use crate::Config;
use crate::weights::{Factory, Linear, dot};

const ROPE: f64 = 10_000.0;

pub(crate) struct Dense {
    head_width: usize,
    heads: Vec<DenseHead>,
    output: Linear,
}

struct DenseHead {
    query: Linear,
    key: Linear,
    value: Linear,
}

type KeyValue = (Vec<f64>, Vec<f64>);
type Prefixes = BTreeMap<u32, Vec<KeyValue>>;

pub(crate) struct DenseCache(Vec<Prefixes>);

impl DenseCache {
    pub fn rows_per_head(&self) -> Vec<usize> {
        self.0
            .iter()
            .map(|head| head.values().map(Vec::len).sum())
            .collect()
    }
}

impl DenseHead {
    fn append(&self, row: &[f64], prefix: &mut Vec<KeyValue>, target: &mut Vec<f64>) {
        let ordinal = prefix.len();
        let mut key = self.key.apply(row);
        let mut query = self.query.apply(row);
        rotate(&mut key, ordinal);
        rotate(&mut query, ordinal);
        prefix.push((key, self.value.apply(row)));
        let width = query.len();
        let scale = (width as f64).sqrt().recip();
        let scores = prefix
            .iter()
            .map(|(k, _)| dot(&query, k) * scale)
            .collect::<Vec<_>>();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
        let denom: f64 = weights.iter().sum();
        for i in 0..width {
            target.push(
                prefix
                    .iter()
                    .zip(&weights)
                    .map(|((_, v), w)| v[i] * w / denom)
                    .sum(),
            );
        }
    }
}

impl Dense {
    pub fn new(cfg: Config, block: &str, factory: &mut Factory) -> Self {
        let k = cfg.width / cfg.heads;
        let heads = (0..cfg.heads)
            .map(|index| {
                let base = format!("{block}.attention.head.{index}");
                DenseHead {
                    query: factory.linear(format!("{base}.query"), k, cfg.width),
                    key: factory.linear(format!("{base}.key"), k, cfg.width),
                    value: factory.linear(format!("{base}.value"), k, cfg.width),
                }
            })
            .collect();
        Self {
            head_width: k,
            heads,
            output: factory.linear(format!("{block}.attention.output"), cfg.width, cfg.width),
        }
    }

    pub fn cache(&self) -> DenseCache {
        DenseCache((0..self.heads.len()).map(|_| Prefixes::new()).collect())
    }

    pub fn stream_step(&self, cache: &mut DenseCache, segment: u32, row: &[f64]) -> Vec<f64> {
        let mut concat = Vec::with_capacity(self.heads.len() * self.head_width);
        for (head, prefixes) in self.heads.iter().zip(&mut cache.0) {
            head.append(row, prefixes.entry(segment).or_default(), &mut concat);
        }
        self.output.apply(&concat)
    }

    pub fn forward(&self, x: &[Vec<f64>], segments: &[Option<u32>]) -> Vec<Vec<f64>> {
        let mut batch = vec![Vec::with_capacity(self.heads.len() * self.head_width); x.len()];
        for head in &self.heads {
            let mut cache = Prefixes::new();
            for ((row, segment), target) in x.iter().zip(segments).zip(&mut batch) {
                let Some(segment) = segment else { continue };
                head.append(row, cache.entry(*segment).or_default(), target);
            }
        }
        batch
            .iter()
            .map(|row| {
                if row.is_empty() {
                    vec![0.0; self.heads.len() * self.head_width]
                } else {
                    self.output.apply(row)
                }
            })
            .collect()
    }
}

fn rotate(vector: &mut [f64], ordinal: usize) {
    let width = vector.len() as f64;
    for (pair, xy) in vector.chunks_exact_mut(2).enumerate() {
        let (s, c) = (ordinal as f64 * ROPE.powf(-2.0 * pair as f64 / width)).sin_cos();
        let [a, b] = [xy[0], xy[1]];
        xy[0] = a * c - b * s;
        xy[1] = a * s + b * c;
    }
}

pub(crate) fn cra(
    cfg: Config,
    block: &str,
    factory: &mut Factory,
) -> Result<FixedLayer, cra_reference::Error> {
    let d = cfg.width;
    let k = cfg.width / cfg.heads;
    let h = cfg.slot_width;
    let a = cfg.relation;
    let mut heads = Vec::new();
    for index in 0..cfg.heads {
        let base = format!("{block}.attention.head.{index}");
        let mut matrix =
            |name: &str, rows, cols| factory.matrix(format!("{base}.{name}"), rows, cols);
        let query = matrix("query", k, d)?;
        let key = matrix("key", k, d)?;
        let value = matrix("value", k, d)?;
        let state_query = matrix("state_query", k, h)?;
        let init = matrix("slot_initial", h, d)?;
        let left = matrix("pair_left", a, k)?;
        let right = matrix("pair_right", a, k)?;
        let pair_query = matrix("pair_query", a, d + h)?;
        let pair_value = matrix("pair_value", k, 2 * k + a)?;
        let pair_gate = matrix("pair_gate", 1, d + h)?;
        let write_gate = matrix("write_gate", h, d + h + k)?;
        let delta = matrix("write_delta", h, k)?;
        let pool_input = matrix("pool_input", h, d)?;
        let pool_state = matrix("pool_state", h, h)?;
        heads.push(HeadWeights {
            query,
            key,
            value,
            state_query,
            init,
            slot_ids: (0..cfg.slots)
                .map(|slot| factory.vector(format!("{base}.slot.{slot}.embedding"), h, h))
                .collect(),
            pair: Some(PairWeights {
                left,
                right,
                query: pair_query,
                value: pair_value,
                gate: pair_gate,
                gate_bias: factory.vector(format!("{base}.pair_bias"), 1, d + h)[0],
                shortlist: cfg.shortlist,
                max_pairs: cfg.pair_cap,
            }),
            write: WriteWeights {
                gate: write_gate,
                delta,
                gate_bias: factory.vector(format!("{base}.write_bias"), h, d + h + k),
            },
            pool: PoolWeights {
                input: pool_input,
                state: pool_state,
            },
        });
    }
    FixedLayer::new(
        FixedConfig {
            rounds: cfg.rounds,
            rope_base: Some(ROPE),
        },
        heads,
        factory.matrix(format!("{block}.attention.output"), d, d)?,
    )
}
