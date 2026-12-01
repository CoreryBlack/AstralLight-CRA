use std::collections::BTreeMap;

use crate::math::{accumulate, dot, finite, rope, sigmoid, softmax};
use crate::proposal::{ProjectedToken, propose};
use crate::{Error, FixedConfig, Matrix, PairWeights, Token};

#[derive(Clone, Debug)]
pub struct WriteWeights {
    pub gate: Matrix,
    pub gate_bias: Vec<f64>,
    pub delta: Matrix,
}

#[derive(Clone, Debug)]
pub struct PoolWeights {
    pub input: Matrix,
    pub state: Matrix,
}

#[derive(Clone, Debug)]
pub struct HeadWeights {
    pub query: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub state_query: Matrix,
    pub init: Matrix,
    pub slot_ids: Vec<Vec<f64>>,
    pub pair: Option<PairWeights>,
    pub write: WriteWeights,
    pub pool: PoolWeights,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ReadTrace {
    /// Packed row indices, not indices into a proposal shortlist.
    pub positions: Vec<usize>,
    pub position_weights: Vec<f64>,
    pub pairs: Vec<(usize, usize)>,
    pub pair_weights: Vec<f64>,
    pub mix_gate: f64,
    pub mixed_read: Vec<f64>,
    pub state_after: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Slot {
    pub state: Vec<f64>,
    pub latest_read: Option<Vec<f64>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeadTrace {
    pub rounds: Vec<Vec<ReadTrace>>,
    pub slots: Vec<Slot>,
    pub pool_weights: Vec<f64>,
    pub pooled: Vec<f64>,
}

pub(crate) struct Position<'a> {
    pub activation: &'a [f64],
    pub prefix: &'a [ProjectedToken],
    pub base_query: Vec<f64>,
    pub rope_base: Option<f64>,
}

impl HeadWeights {
    pub(crate) fn validate(&self, width: usize, with_rope: bool) -> Result<(), Error> {
        let dk = self.query.rows();
        let dv = self.value.rows();
        let dh = self.init.rows();
        if self.slot_ids.is_empty() {
            return Err(Error::Config("at least one valid slot is required"));
        }
        if with_rope && dk % 2 != 0 {
            return Err(Error::Config("RoPE requires an even key dimension"));
        }
        self.query.validate(dk, width, "query")?;
        self.key.validate(dk, width, "key")?;
        self.value.validate(dv, width, "value")?;
        self.state_query.validate(dk, dh, "state query")?;
        self.init.validate(dh, width, "slot initialization")?;
        for id in &self.slot_ids {
            if id.len() != dh {
                return Err(Error::Shape("slot identity"));
            }
            finite(id, "slot identity")?;
        }
        let input_state = width
            .checked_add(dh)
            .ok_or(Error::Shape("input plus state"))?;
        let write_input = input_state
            .checked_add(dv)
            .ok_or(Error::Shape("write input"))?;
        self.write.gate.validate(dh, write_input, "write gate")?;
        self.write.delta.validate(dh, dv, "write delta")?;
        if self.write.gate_bias.len() != dh {
            return Err(Error::Shape("write gate bias"));
        }
        finite(&self.write.gate_bias, "write gate bias")?;
        let pool_width = self.pool.input.rows();
        self.pool.input.validate(pool_width, width, "pool input")?;
        self.pool.state.validate(pool_width, dh, "pool state")?;
        if let Some(pair) = &self.pair {
            if pair.shortlist == 0 || pair.max_pairs == 0 {
                return Err(Error::Config("pair shortlist and cap must be positive"));
            }
            let a = pair.left.rows();
            let relation_input = dv
                .checked_mul(2)
                .and_then(|n| n.checked_add(a))
                .ok_or(Error::Shape("pair value input"))?;
            pair.left.validate(a, dk, "left endpoint")?;
            pair.right.validate(a, dk, "right endpoint")?;
            pair.query.validate(a, input_state, "pair query")?;
            pair.value.validate(dv, relation_input, "pair value")?;
            pair.gate.validate(1, input_state, "pair gate")?;
            finite(&[pair.gate_bias], "pair gate bias")?;
        }
        Ok(())
    }

    pub(crate) fn forward_sample(
        &self,
        sample: &[Token],
        config: FixedConfig,
    ) -> Result<(Vec<Option<HeadTrace>>, usize), Error> {
        let mut projected = BTreeMap::<u32, Vec<ProjectedToken>>::new();
        let mut ordinals = Vec::with_capacity(sample.len());
        let mut projections = 0;
        for (index, token) in sample.iter().enumerate() {
            let Token::Valid {
                segment,
                activation,
            } = token
            else {
                ordinals.push(None);
                continue;
            };
            let rows = projected.entry(*segment).or_default();
            let ordinal = rows.len();
            rows.push(self.project(activation, index, ordinal, config.rope_base)?);
            projections += 1;
            ordinals.push(Some(ordinal));
        }

        let traces = sample
            .iter()
            .zip(ordinals)
            .map(|(token, ordinal)| match (token, ordinal) {
                (
                    Token::Valid {
                        segment,
                        activation,
                    },
                    Some(ordinal),
                ) => {
                    let prefix = &projected[segment][..=ordinal];
                    self.forward_position(activation, prefix, config).map(Some)
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((traces, projections))
    }

    pub(crate) fn project(
        &self,
        activation: &[f64],
        index: usize,
        ordinal: usize,
        rope_base: Option<f64>,
    ) -> Result<ProjectedToken, Error> {
        let mut key = self.key.apply(activation);
        rope(&mut key, ordinal, rope_base);
        let value = self.value.apply(activation);
        finite(&key, "shared key")?;
        finite(&value, "shared value")?;
        let (left, right) = self.pair.as_ref().map_or_else(
            || (Vec::new(), Vec::new()),
            |pair| (pair.left.apply(&key), pair.right.apply(&key)),
        );
        finite(&left, "left endpoint")?;
        finite(&right, "right endpoint")?;
        Ok(ProjectedToken {
            index,
            key,
            value,
            left,
            right,
        })
    }

    pub(crate) fn forward_position(
        &self,
        activation: &[f64],
        prefix: &[ProjectedToken],
        config: FixedConfig,
    ) -> Result<HeadTrace, Error> {
        let mut slots = self.initialize(activation)?;
        let position = Position {
            activation,
            prefix,
            base_query: self.query.apply(activation),
            rope_base: config.rope_base,
        };
        let mut rounds = Vec::with_capacity(config.rounds);
        for _ in 0..config.rounds {
            let reads = slots
                .iter_mut()
                .map(|slot| {
                    self.update(&position, slot, true, None)
                        .map(|read| read.expect("the fixed loop updates every valid slot"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            rounds.push(reads);
        }
        let (pool_weights, pooled) = self.pool(activation, &slots)?;
        Ok(HeadTrace {
            rounds,
            slots,
            pool_weights,
            pooled,
        })
    }

    pub(crate) fn initialize(&self, activation: &[f64]) -> Result<Vec<Slot>, Error> {
        let projected = self.init.apply(activation);
        self.slot_ids
            .iter()
            .map(|id| {
                let state = projected
                    .iter()
                    .zip(id)
                    .map(|(a, b)| a + b)
                    .collect::<Vec<_>>();
                finite(&state, "initial slot state")?;
                Ok(Slot {
                    state: state.into_iter().map(f64::tanh).collect(),
                    latest_read: None,
                })
            })
            .collect()
    }

    pub(crate) fn update(
        &self,
        position: &Position<'_>,
        slot: &mut Slot,
        active: bool,
        bias: Option<&[f64]>,
    ) -> Result<Option<ReadTrace>, Error> {
        if !active {
            return Ok(None);
        }
        let prefix = position.prefix;
        if bias.is_some_and(|b| b.len() != prefix.len()) {
            return Err(Error::Shape("fixture position bias"));
        }
        let mut query = self.state_query.apply(&slot.state);
        accumulate(&mut query, 1.0, &position.base_query);
        rope(&mut query, prefix.len() - 1, position.rope_base);
        let scale = (query.len() as f64).sqrt();
        let position_weights = softmax(
            prefix
                .iter()
                .enumerate()
                .map(|(i, token)| dot(&query, &token.key) / scale + bias.map_or(0.0, |b| b[i]))
                .collect(),
        )?;
        let mut mixed_read = vec![0.0; self.value.rows()];
        for (weight, token) in position_weights.iter().zip(prefix) {
            accumulate(&mut mixed_read, *weight, &token.value);
        }

        let mut input_state = [position.activation, &slot.state].concat();
        let mut pairs = Vec::new();
        let mut pair_weights = Vec::new();
        let mut mix_gate = 0.0;
        if let Some(pair) = &self.pair {
            let relation_query = pair.query.apply(&input_state);
            let proposals = propose(prefix, &relation_query, pair)?;
            if !proposals.is_empty() {
                let scale = (relation_query.len() as f64).sqrt();
                let features = proposals
                    .iter()
                    .map(|&(i, j)| {
                        prefix[i]
                            .left
                            .iter()
                            .zip(&prefix[j].right)
                            .map(|(a, b)| a * b)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                pair_weights = softmax(
                    features
                        .iter()
                        .map(|f| dot(&relation_query, f) / scale)
                        .collect(),
                )?;
                let gate_logit = pair.gate.apply(&input_state)[0] + pair.gate_bias;
                finite(&[gate_logit], "mixed read gate")?;
                mix_gate = sigmoid(gate_logit);
                for item in &mut mixed_read {
                    *item *= 1.0 - mix_gate;
                }
                for ((&(i, j), f), &weight) in proposals.iter().zip(&features).zip(&pair_weights) {
                    let relation_value = pair
                        .value
                        .apply(&[&prefix[i].value, &prefix[j].value, f.as_slice()].concat());
                    accumulate(&mut mixed_read, mix_gate * weight, &relation_value);
                    pairs.push((prefix[i].index, prefix[j].index));
                }
            }
        }
        finite(&mixed_read, "mixed read")?;

        input_state.extend_from_slice(&mixed_read);
        let delta = self.write.delta.apply(&mixed_read);
        let gate = self.write.gate.apply(&input_state);
        let state_after = slot
            .state
            .iter()
            .enumerate()
            .map(|(i, h)| h + sigmoid(gate[i] + self.write.gate_bias[i]) * delta[i])
            .collect::<Vec<_>>();
        finite(&state_after, "slot writeback")?;
        slot.state.clone_from(&state_after);
        slot.latest_read = Some(mixed_read.clone());
        Ok(Some(ReadTrace {
            positions: prefix.iter().map(|token| token.index).collect(),
            position_weights,
            pairs,
            pair_weights,
            mix_gate,
            mixed_read,
            state_after,
        }))
    }

    pub(crate) fn pool(
        &self,
        activation: &[f64],
        slots: &[Slot],
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let query = self.pool.input.apply(activation);
        let weights = softmax(
            slots
                .iter()
                .map(|slot| dot(&query, &self.pool.state.apply(&slot.state)))
                .collect(),
        )?;
        let mut pooled = vec![0.0; self.value.rows()];
        for (&weight, slot) in weights.iter().zip(slots) {
            let latest = slot
                .latest_read
                .as_ref()
                .ok_or(Error::Config("slot has no initial read"))?;
            accumulate(&mut pooled, weight, latest);
        }
        finite(&pooled, "head output")?;
        Ok((weights, pooled))
    }
}
