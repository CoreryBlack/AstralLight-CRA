use std::collections::BTreeMap;

use crate::{Input, ModelError};

type LogitBatch = Vec<Vec<Vec<f64>>>;

/// Next-token labels for a packed batch. A segment ID denotes one sequence
/// within its sample; padding and intervening segments do not enter that sequence.
pub struct CausalTargets {
    labels: Vec<Vec<Option<usize>>>,
    vocab: usize,
    tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CausalLoss {
    pub nll_sum: f64,
    pub supervised_tokens: usize,
}

impl CausalLoss {
    pub fn mean(self) -> f64 {
        self.nll_sum / self.supervised_tokens as f64
    }
}

impl CausalTargets {
    pub fn new(batch: &[&[Option<Input>]], vocab: usize) -> Result<Self, ModelError> {
        if vocab < 2 {
            return Err(ModelError::Invalid("vocabulary size"));
        }
        let mut tokens = 0;
        let mut labels = Vec::with_capacity(batch.len());
        for sample in batch {
            let mut next_by_segment = BTreeMap::new();
            let mut row_labels = vec![None; sample.len()];
            for (index, row) in sample.iter().enumerate().rev() {
                if let Some(row) = row {
                    if row.token >= vocab {
                        return Err(ModelError::Invalid("target batch token index"));
                    }
                    let label = next_by_segment.insert(row.segment, row.token);
                    tokens += usize::from(label.is_some());
                    row_labels[index] = label;
                }
            }
            labels.push(row_labels);
        }
        if tokens == 0 {
            return Err(ModelError::Invalid("batch without next-token targets"));
        }
        Ok(Self {
            labels,
            vocab,
            tokens,
        })
    }

    pub fn labels(&self) -> &[Vec<Option<usize>>] {
        &self.labels
    }

    pub fn loss(&self, logits: &[Vec<Vec<f64>>]) -> Result<CausalLoss, ModelError> {
        self.evaluate(logits, None)
    }

    /// Return summed NLL and the gradient of mean NLL over supervised tokens.
    /// Unsupervised positions have zero gradient, including padding.
    pub fn loss_and_gradient(
        &self,
        logits: &[Vec<Vec<f64>>],
    ) -> Result<(CausalLoss, LogitBatch), ModelError> {
        let mut gradient = Vec::new();
        let loss = self.evaluate(logits, Some(&mut gradient))?;
        Ok((loss, gradient))
    }

    fn evaluate(
        &self,
        logits: &[Vec<Vec<f64>>],
        mut gradient: Option<&mut Vec<Vec<Vec<f64>>>>,
    ) -> Result<CausalLoss, ModelError> {
        if logits.len() != self.labels.len() {
            return Err(ModelError::Invalid("logit batch shape"));
        }
        let scale = 1.0 / self.tokens as f64;
        let mut nll_sum = 0.0;
        for (sample, labels) in logits.iter().zip(&self.labels) {
            if sample.len() != labels.len() {
                return Err(ModelError::Invalid("logit sample shape"));
            }
            let mut gradients = gradient.as_ref().map(|_| Vec::with_capacity(sample.len()));
            for (row, &label) in sample.iter().zip(labels) {
                if row.len() != self.vocab {
                    return Err(ModelError::Invalid("logit vocabulary shape or value"));
                }
                let max = row
                    .iter()
                    .try_fold(f64::NEG_INFINITY, |max, &score| {
                        score.is_finite().then(|| max.max(score))
                    })
                    .ok_or(ModelError::Invalid("logit vocabulary shape or value"))?;
                match (&mut gradients, label) {
                    (Some(gradients), Some(label)) => {
                        let mut partition = 0.0;
                        let mut tail = 0.0;
                        let mut adjoint: Vec<_> = row
                            .iter()
                            .enumerate()
                            .map(|(index, score)| {
                                let weight = (score - max).exp();
                                partition += weight;
                                if index != label {
                                    tail += weight;
                                }
                                weight
                            })
                            .collect();
                        nll_sum += partition.ln() + (max - row[label]);
                        // Summing the off-target mass avoids cancellation when P(label) rounds to 1.
                        adjoint[label] = -tail;
                        for g in &mut adjoint {
                            *g = (*g / partition) * scale;
                        }
                        gradients.push(adjoint);
                    }
                    (None, Some(label)) => {
                        let partition = row.iter().map(|score| (score - max).exp()).sum::<f64>();
                        nll_sum += partition.ln() + (max - row[label]);
                    }
                    (Some(gradients), None) => gradients.push(vec![0.0; self.vocab]),
                    (None, None) => {}
                }
            }
            if let (Some(output), Some(gradients)) = (&mut gradient, gradients) {
                output.push(gradients);
            }
        }
        if !nll_sum.is_finite() {
            return Err(ModelError::Invalid("non-finite next-token loss"));
        }
        Ok(CausalLoss {
            nll_sum,
            supervised_tokens: self.tokens,
        })
    }
}
