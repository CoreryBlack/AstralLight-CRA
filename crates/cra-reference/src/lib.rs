#![forbid(unsafe_code)]

mod cache;
mod head;
mod math;
mod proposal;
mod vjp;

pub use cache::FixedStream;

pub use head::{HeadTrace, HeadWeights, PoolWeights, ReadTrace, Slot, WriteWeights};
pub use math::Matrix;
pub use proposal::PairWeights;
pub use vjp::FixedVjp;

use std::error;
use std::fmt;

use math::finite;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape(&'static str),
    Config(&'static str),
    NonFinite(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(field) => write!(f, "unexpected shape for {field}"),
            Self::Config(reason) => write!(f, "invalid reference configuration: {reason}"),
            Self::NonFinite(field) => write!(f, "non-finite value in {field}"),
        }
    }
}

impl error::Error for Error {}

#[derive(Clone, Copy, Debug)]
pub struct FixedConfig {
    pub rounds: usize,
    /// Interleaved rotary pairs, indexed by the valid-token ordinal in a segment.
    pub rope_base: Option<f64>,
}

#[derive(Clone, Debug)]
pub enum Token {
    Padding,
    Valid {
        /// Segment IDs are local to the batch element. Equal IDs form one prefix.
        segment: u32,
        activation: Vec<f64>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenTrace {
    pub increment: Vec<f64>,
    pub heads: Vec<HeadTrace>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SampleTrace {
    pub tokens: Vec<TokenTrace>,
    /// Counts of actual K/V projection calls on valid rows, by head.
    pub shared_kv_projections: Vec<usize>,
}

/// One pre-normalized attention replacement, not a decoder or a vocabulary head.
/// B is structurally zero: no position takes another position's slot state.
#[derive(Clone, Debug)]
pub struct FixedLayer {
    config: FixedConfig,
    width: usize,
    heads: Vec<HeadWeights>,
    output: Matrix,
}

impl FixedLayer {
    pub fn new(
        config: FixedConfig,
        heads: Vec<HeadWeights>,
        output: Matrix,
    ) -> Result<Self, Error> {
        if config.rounds == 0 || heads.is_empty() {
            return Err(Error::Config(
                "at least one round and one head are required",
            ));
        }
        if config
            .rope_base
            .is_some_and(|base| !base.is_finite() || base <= 0.0)
        {
            return Err(Error::Config("RoPE base must be finite and positive"));
        }
        let width = output.rows();
        let mut head_width = 0usize;
        for head in &heads {
            head.validate(width, config.rope_base.is_some())?;
            head_width = head_width
                .checked_add(head.value.rows())
                .ok_or(Error::Shape("concatenated heads"))?;
        }
        output.validate(width, head_width, "output projection")?;
        Ok(Self {
            config,
            width,
            heads,
            output,
        })
    }

    pub fn forward(&self, batch: &[&[Token]]) -> Result<Vec<SampleTrace>, Error> {
        batch
            .iter()
            .map(|sample| self.forward_sample(sample))
            .collect()
    }

    /// Compute one sample without retaining per-position diagnostics.
    pub fn forward_increments(&self, sample: &[Token]) -> Result<Vec<Vec<f64>>, Error> {
        let mut stream = self.stream(sample.len().max(1))?;
        sample
            .iter()
            .map(|token| {
                let packed = match token {
                    Token::Valid {
                        segment,
                        activation,
                    } => Some((*segment, activation.as_slice())),
                    Token::Padding => None,
                };
                stream.push_increment(packed)
            })
            .collect()
    }

    fn forward_sample(&self, sample: &[Token]) -> Result<SampleTrace, Error> {
        let mut tokens = Vec::with_capacity(sample.len());
        for token in sample {
            if let Token::Valid { activation, .. } = token {
                if activation.len() != self.width {
                    return Err(Error::Shape("normalized activation"));
                }
                finite(activation, "normalized activation")?;
            }
            tokens.push(TokenTrace {
                increment: vec![0.0; self.width],
                heads: Vec::new(),
            });
        }

        let mut shared_kv_projections = Vec::with_capacity(self.heads.len());
        for head in &self.heads {
            let (traces, projections) = head.forward_sample(sample, self.config)?;
            shared_kv_projections.push(projections);
            for (token, trace) in tokens.iter_mut().zip(traces) {
                if let Some(trace) = trace {
                    token.heads.push(trace);
                }
            }
        }

        for token in &mut tokens {
            if !token.heads.is_empty() {
                let concat = token
                    .heads
                    .iter()
                    .flat_map(|head| head.pooled.iter().copied())
                    .collect::<Vec<_>>();
                token.increment = self.output.apply(&concat);
                finite(&token.increment, "attention increment")?;
            }
        }
        Ok(SampleTrace {
            tokens,
            shared_kv_projections,
        })
    }
}

#[cfg(test)]
mod tests;
