use cra_reference::FixedStream;

use crate::attention::{Dense, DenseCache};
use crate::{Attention, Block, Decoder, Input, ModelError};

/// Inference for one packed sample; borrow the immutable weight owner for the
/// cache's lifetime. Start a new stream for a different sample or checkpoint.
pub struct DecoderStream<'a> {
    model: &'a Decoder,
    stages: Vec<(&'a Block, Cache<'a>)>,
    rows: usize,
    failed: bool,
}

enum Cache<'a> {
    Dense(&'a Dense, DenseCache),
    Cra(FixedStream<'a>),
}

impl Decoder {
    pub fn stream(&self) -> Result<DecoderStream<'_>, ModelError> {
        let mut stages = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            // A repeated stage uses the same weights, but earlier tokens in
            // that execution arrived through a different computation depth.
            let block = &self.blocks[stage.block - 1];
            let cache = match &block.attention {
                Attention::Dense(dense) => Cache::Dense(dense, dense.cache()),
                Attention::Cra(cra) => Cache::Cra(cra.stream(self.config.context)?),
            };
            stages.push((block, cache));
        }
        Ok(DecoderStream {
            model: self,
            stages,
            rows: 0,
            failed: false,
        })
    }
}

impl DecoderStream<'_> {
    /// Number of cached projected positions for each execution and head.
    /// Padding and per-position candidate state are never stored as positions.
    pub fn cached_rows_per_stage(&self) -> Vec<Vec<usize>> {
        self.stages
            .iter()
            .map(|(_, stage)| match stage {
                Cache::Dense(_, cache) => cache.rows_per_head(),
                Cache::Cra(cache) => cache.cached_rows_per_head(),
            })
            .collect()
    }

    pub fn push(&mut self, token: Option<Input>) -> Result<Vec<f64>, ModelError> {
        if self.failed
            || self.rows == self.model.config.context
            || token.is_some_and(|row| row.token >= self.model.config.vocab)
        {
            return Err(ModelError::Invalid(
                "decoder stream token, position or state",
            ));
        }
        match self.append(token) {
            Ok(logits) => {
                self.rows += 1;
                Ok(logits)
            }
            Err(error) => {
                // A mid-token failure may have advanced only some stages.
                // Such a stream must be discarded, never re-used or rewound.
                self.failed = true;
                Err(error)
            }
        }
    }

    fn append(&mut self, token: Option<Input>) -> Result<Vec<f64>, ModelError> {
        let Some(Input { token, segment }) = token else {
            for (_, stage) in &mut self.stages {
                if let Cache::Cra(cache) = stage {
                    cache.push(None)?;
                }
            }
            return Ok(vec![0.0; self.model.config.vocab]);
        };
        let mut state = self.model.embedding.row(token).to_vec();
        for (block, cache) in &mut self.stages {
            let normalized = block.norm_attention.apply(&state);
            if normalized.iter().any(|value| !value.is_finite()) {
                return Err(ModelError::Invalid("non-finite stream activation"));
            }
            let read = match cache {
                Cache::Dense(dense, history) => dense.stream_step(history, segment, &normalized),
                Cache::Cra(history) => history.push(Some((segment, &normalized)))?.increment,
            };
            state.iter_mut().zip(read).for_each(|(x, y)| *x += y);
            block.apply_ffn(&mut state);
        }
        let logits = self.model.embedding.apply(&self.model.norm.apply(&state));
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::Invalid("non-finite stream logits"));
        }
        Ok(logits)
    }
}
