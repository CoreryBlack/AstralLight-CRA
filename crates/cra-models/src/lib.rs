#![forbid(unsafe_code)]

mod attention;
mod decode;
mod objective;
mod optimizer;
mod packing;
mod weights;

use cra_reference::{FixedLayer, Token};
use serde::Serialize;
use weights::{Factory, Linear, Norm};

pub use decode::DecoderStream;
pub use objective::{CausalLoss, CausalTargets};
pub use optimizer::{AdamW, AdamWConfig, AdamWError, OptimizerStep, Parameter};
pub use packing::{PackedStream, Packing, StreamCheckpoint};
pub use weights::TensorSpec;

#[cfg(test)]
type PairLedger = Vec<Vec<(usize, usize)>>;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum Arm {
    #[serde(rename = "T0")]
    Transformer,
    #[serde(rename = "L0")]
    Loop,
    #[serde(rename = "C0")]
    Cra,
}

impl Arm {
    pub const ALL: [Self; 3] = [Self::Transformer, Self::Loop, Self::Cra];
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Config {
    pub width: usize,
    pub heads: usize,
    pub ffn: usize,
    pub blocks: usize,
    pub vocab: usize,
    pub context: usize,
    pub selected: [usize; 3],
    pub relation: usize,
    pub slot_width: usize,
    pub slots: usize,
    pub shortlist: usize,
    pub pair_cap: usize,
    pub rounds: usize,
}

impl Config {
    pub const CANDIDATE_45M: Self = Self {
        width: 512,
        heads: 8,
        ffn: 1536,
        blocks: 12,
        vocab: 8192,
        context: 1024,
        selected: [4, 8, 12],
        relation: 32,
        slot_width: 64,
        slots: 3,
        shortlist: 8,
        pair_cap: 16,
        rounds: 2,
    };

    fn validate(self) -> Result<(), ModelError> {
        // The transparent CPU reference is intentionally bounded.
        if self.width == 0
            || self.width > 1024
            || self.heads == 0
            || self.width % self.heads != 0
            || (self.width / self.heads) % 2 != 0
            || !(1..=4096).contains(&self.ffn)
            || !(3..=24).contains(&self.blocks)
            || !(2..=32768).contains(&self.vocab)
            || !(1..=1024).contains(&self.context)
            || self.selected[0] == 0
            || self.selected[2] > self.blocks
            || !self.selected.windows(2).all(|pair| pair[0] < pair[1])
            || !(1..=128).contains(&self.relation)
            || !(1..=128).contains(&self.slot_width)
            || !(1..=16).contains(&self.slots)
            || !(1..=32).contains(&self.shortlist)
            || !(1..=128).contains(&self.pair_cap)
            || !(1..=8).contains(&self.rounds)
        {
            return Err(ModelError::Invalid("decoder configuration"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    Invalid(&'static str),
    Attention(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(what) => write!(f, "invalid {what}"),
            Self::Attention(error) => f.write_str(error),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<cra_reference::Error> for ModelError {
    fn from(error: cra_reference::Error) -> Self {
        Self::Attention(error.to_string())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(test, derive(Serialize))]
pub struct Input {
    pub token: usize,
    pub segment: u32,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Stage {
    pub block: usize,
    pub execution: usize,
    pub attention: &'static str,
    pub attention_rounds: usize,
    pub candidate_slots: usize,
}

enum Attention {
    Dense(attention::Dense),
    Cra(FixedLayer),
}

struct Block {
    norm_attention: Norm,
    attention: Attention,
    norm_ffn: Norm,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Block {
    fn apply_ffn(&self, state: &mut [f64]) {
        let ff = self.norm_ffn.apply(state);
        let hidden = self
            .gate
            .apply(&ff)
            .into_iter()
            .zip(self.up.apply(&ff))
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect::<Vec<_>>();
        let delta = self.down.apply(&hidden);
        state.iter_mut().zip(delta).for_each(|(x, y)| *x += y);
    }
}

pub struct Decoder {
    config: Config,
    embedding: Linear,
    blocks: Vec<Block>,
    norm: Norm,
    stages: Vec<Stage>,
    tensors: Vec<TensorSpec>,
}

impl Decoder {
    pub fn new(config: Config, arm: Arm, seed: u64) -> Result<Self, ModelError> {
        Self::build(config, arm, &mut Factory::new(seed))
    }

    fn build(config: Config, arm: Arm, factory: &mut Factory) -> Result<Self, ModelError> {
        config.validate()?;
        let d = config.width;
        let embedding = factory.linear("embedding.weight", config.vocab, d);
        let mut blocks = Vec::with_capacity(config.blocks);
        let mut stages = Vec::new();
        for block in 1..=config.blocks {
            let selected = config.selected.contains(&block);
            let cra = arm == Arm::Cra && selected;
            let executions = if arm == Arm::Loop && selected { 2 } else { 1 };
            let base = format!("block.{block}");
            // Common tensors use independent name-derived seeds, so extra CRA weights
            // cannot perturb the order or values of any shared initialization.
            let norm_attention = factory.norm(format!("{base}.attention_norm"), d);
            let attention = if cra {
                Attention::Cra(attention::cra(config, &base, factory)?)
            } else {
                Attention::Dense(attention::Dense::new(config, &base, factory))
            };
            blocks.push(Block {
                norm_attention,
                attention,
                norm_ffn: factory.norm(format!("{base}.ffn_norm"), d),
                gate: factory.linear(format!("{base}.ffn.gate"), config.ffn, d),
                up: factory.linear(format!("{base}.ffn.up"), config.ffn, d),
                down: factory.linear(format!("{base}.ffn.down"), d, config.ffn),
            });
            for execution in 1..=executions {
                stages.push(Stage {
                    block,
                    execution,
                    attention: if cra { "cra_fixed" } else { "causal_mha" },
                    attention_rounds: if cra { config.rounds } else { 1 },
                    candidate_slots: if cra { config.slots } else { 0 },
                });
            }
        }
        let norm = factory.norm("final_norm", d);
        Ok(Self {
            config,
            embedding,
            blocks,
            norm,
            stages,
            tensors: factory.finish(),
        })
    }

    pub fn tensor_inventory(&self) -> &[TensorSpec] {
        &self.tensors
    }

    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    pub fn parameter_count(&self) -> usize {
        self.tensors.iter().map(|t| t.elements).sum()
    }

    /// No retrieval/tool input; only token ID and sample-local packed segment.
    /// Padding emits zero logits. Consumers must exclude padding from the loss.
    pub fn forward(&self, batch: &[&[Option<Input>]]) -> Result<Vec<Vec<Vec<f64>>>, ModelError> {
        let result = batch
            .iter()
            .map(|tokens| {
                self.sample(
                    tokens,
                    #[cfg(test)]
                    None,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        if result.iter().flatten().flatten().any(|x| !x.is_finite()) {
            return Err(ModelError::Invalid("non-finite logits"));
        }
        Ok(result)
    }

    fn sample(
        &self,
        tokens: &[Option<Input>],
        #[cfg(test)] mut pair_ledger: Option<&mut PairLedger>,
    ) -> Result<Vec<Vec<f64>>, ModelError> {
        if tokens.len() > self.config.context
            || tokens
                .iter()
                .flatten()
                .any(|row| row.token >= self.config.vocab)
        {
            return Err(ModelError::Invalid("token index or context length"));
        }
        let d = self.config.width;
        let segments = tokens
            .iter()
            .map(|row| row.map(|row| row.segment))
            .collect::<Vec<_>>();
        let mut states = tokens
            .iter()
            .map(|input| {
                input.map_or_else(
                    || vec![0.0; d],
                    |row| self.embedding.row(row.token).to_vec(),
                )
            })
            .collect::<Vec<_>>();
        for stage in &self.stages {
            let block = &self.blocks[stage.block - 1];
            let normalized = states
                .iter()
                .map(|row| block.norm_attention.apply(row))
                .collect::<Vec<_>>();
            let attended = match &block.attention {
                Attention::Dense(mha) => mha.forward(&normalized, &segments),
                Attention::Cra(cra) => {
                    let rows = normalized
                        .into_iter()
                        .zip(&segments)
                        .map(|(activation, &segment)| {
                            segment.map_or(Token::Padding, |segment| Token::Valid {
                                segment,
                                activation,
                            })
                        })
                        .collect::<Vec<_>>();
                    #[cfg(test)]
                    if let Some(ledger) = pair_ledger.as_mut() {
                        let trace = cra.forward(&[&rows])?.pop().expect("one input sample");
                        ledger.extend(
                            trace
                                .tokens
                                .iter()
                                .flat_map(|token| &token.heads)
                                .flat_map(|head| &head.rounds)
                                .flatten()
                                .map(|read| read.pairs.clone()),
                        );
                        trace.tokens.into_iter().map(|row| row.increment).collect()
                    } else {
                        cra.forward_increments(&rows)?
                    }
                    #[cfg(not(test))]
                    cra.forward_increments(&rows)?
                }
            };
            for ((state, read), token) in states.iter_mut().zip(attended).zip(tokens) {
                if token.is_none() {
                    continue;
                }
                state.iter_mut().zip(read).for_each(|(x, y)| *x += y);
                block.apply_ffn(state);
            }
        }
        Ok(states
            .iter()
            .zip(tokens)
            .map(|(row, token)| {
                if token.is_none() {
                    vec![0.0; self.config.vocab]
                } else {
                    self.embedding.apply(&self.norm.apply(row))
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod tests;
