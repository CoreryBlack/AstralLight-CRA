//! Minimal trainable causal Transformer baseline, implemented on the shared
//! CRA reverse-mode tape and AdamW optimizer.
//!
//! The pre-LayerNorm block uses learned absolute position embeddings, causal
//! multi-head self-attention, residual connections, and a GELU feed-forward
//! network. The token embedding and vocabulary projection are independent
//! parameters. It has no task-specific heads or memory mechanisms.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::optim::{AdamW, AdamWConfig, Parameter};
use crate::rng::{SplitMix64, fnv1a64};
use crate::tape::ops_elementwise;
use crate::tape::ops_index;
use crate::tape::ops_layernorm;
use crate::tape::ops_linear;
use crate::tape::ops_pair;
use crate::tape::{Check, NodeId, Tape};

const LAYER_NORM_EPSILON: f64 = 1e-5;

/// Shape of the minimal causal Transformer baseline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[derive(serde::Serialize,serde::Deserialize)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub width: usize,
    pub heads: usize,
    pub ffn_width: usize,
    /// Number of independent pre-LayerNorm blocks; supports one or two.
    pub layers: usize,
}

impl TransformerConfig {
    /// Validate dimensions and the supported one- or two-block configuration.
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size < 2 || self.vocab_size > u32::MAX as usize {
            return Err(Error::Config(
                "Transformer vocab_size must be in 2..=u32::MAX".into(),
            ));
        }
        if self.max_seq_len == 0 || self.max_seq_len > u32::MAX as usize {
            return Err(Error::Config(
                "Transformer max_seq_len must be in 1..=u32::MAX".into(),
            ));
        }
        if self.width == 0 || self.heads == 0 || self.width % self.heads != 0 {
            return Err(Error::Config(
                "Transformer width must be positive and divisible by heads".into(),
            ));
        }
        if self.ffn_width == 0 {
            return Err(Error::Config(
                "Transformer ffn_width must be positive".into(),
            ));
        }
        if !(1..=2).contains(&self.layers) {
            return Err(Error::Config(
                "minimal Transformer baseline supports one or two layers".into(),
            ));
        }
        Ok(())
    }
}

/// Full-vocabulary cross-entropy and the averaged raw batch gradient.
#[derive(Debug, Clone)]
pub struct TransformerBatchGradients {
    pub mean_cross_entropy: f64,
    pub predictions: Vec<usize>,
    pub parameter_gradients: BTreeMap<String, Vec<f64>>,
}

/// Summary returned after one successful AdamW update.
#[derive(Debug, Clone)]
pub struct TransformerTrainReport {
    pub mean_cross_entropy: f64,
    pub predictions: Vec<usize>,
    pub parameter_count: usize,
    pub step: u64,
    pub grad_norm: f64,
    pub clipping_scale: f64,
}

/// A one- or two-block CPU/f64 causal Transformer trained with full-vocabulary CE.
#[derive(Debug, Clone)]
#[derive(serde::Serialize,serde::Deserialize)]
pub struct TrainableTransformer {
    config: TransformerConfig,
    optimizer: AdamW,
}

impl TrainableTransformer {
    /// Construct deterministic parameters from a seed and a validated AdamW
    /// configuration.
    pub fn new(
        config: TransformerConfig,
        seed: u64,
        optimizer_config: AdamWConfig,
    ) -> Result<Self> {
        config.validate()?;
        let parameters = initialize_parameters(config, seed)?;
        Ok(Self {
            config,
            optimizer: AdamW::new(optimizer_config, parameters)?,
        })
    }

    pub fn config(&self) -> TransformerConfig {
        self.config
    }

    /// Number of trainable scalar parameters (the output projection is untied).
    pub fn parameter_count(&self) -> usize {
        self.optimizer.values().values().map(Vec::len).sum()
    }

    pub fn step_count(&self) -> u64 {
        self.optimizer.step_count()
    }

    /// Read-only named parameters, useful for reproducibility manifests.
    pub fn parameters(&self) -> &BTreeMap<String, Vec<f64>> {
        self.optimizer.values()
    }

    /// Return the full vocabulary logits at `position`.
    ///
    /// `position` indexes the input token whose hidden state is read. The
    /// returned distribution predicts the following token. Inputs may include
    /// that following token because attention is strictly causal.
    pub fn predict(&self, token_ids: &[usize], position: usize) -> Result<Vec<f64>> {
        validate_example(self.config, token_ids, position, 0)?;
        forward_logits(self.config, self.optimizer.values(), token_ids, position)
    }

    /// Compute mean full-vocabulary CE and raw averaged gradients without
    /// changing parameters or optimizer state.
    pub fn batch_gradients(
        &self,
        token_ids: &[Vec<usize>],
        target_positions: &[usize],
        targets: &[usize],
    ) -> Result<TransformerBatchGradients> {
        validate_batch(self.config, token_ids, target_positions, targets)?;
        let values = self.optimizer.values();
        let mut gradients: BTreeMap<String, Vec<f64>> = values
            .iter()
            .map(|(name, value)| (name.clone(), vec![0.0; value.len()]))
            .collect();
        let batch_size = token_ids.len();
        let mut total_loss = 0.0;
        let mut predictions = Vec::with_capacity(batch_size);

        for sample in 0..batch_size {
            let (tape, logits, parameter_nodes) = forward_tape(
                self.config,
                values,
                &token_ids[sample],
                target_positions[sample],
            )?;
            let logits_data = tape.value(logits).expect("logit node is on tape").data();
            let (loss, probabilities) = cross_entropy(logits_data, targets[sample])?;
            total_loss += loss;
            predictions.push(argmax(logits_data));

            let mut seed = probabilities;
            seed[targets[sample]] -= 1.0;
            let scale = 1.0 / batch_size as f64;
            for value in &mut seed {
                *value *= scale;
            }
            let node_gradients = tape.backward(&[(logits, seed)])?;
            for (name, node) in parameter_nodes {
                let target = gradients
                    .get_mut(&name)
                    .expect("gradient map has every model parameter");
                if let Some(source) = &node_gradients[node.index()] {
                    for (target, source) in target.iter_mut().zip(source) {
                        *target += source;
                    }
                }
            }
        }

        Ok(TransformerBatchGradients {
            mean_cross_entropy: total_loss / batch_size as f64,
            predictions,
            parameter_gradients: gradients,
        })
    }

    /// Run one optimizer update using the same full-vocabulary objective as
    /// [`Self::batch_gradients`].
    pub fn train_batch(
        &mut self,
        token_ids: &[Vec<usize>],
        target_positions: &[usize],
        targets: &[usize],
        learning_rate: f64,
    ) -> Result<TransformerTrainReport> {
        let batch = self.batch_gradients(token_ids, target_positions, targets)?;
        let stats = self
            .optimizer
            .step(learning_rate, &batch.parameter_gradients)?;
        Ok(TransformerTrainReport {
            mean_cross_entropy: batch.mean_cross_entropy,
            predictions: batch.predictions,
            parameter_count: self.parameter_count(),
            step: stats.step,
            grad_norm: stats.grad_norm,
            clipping_scale: stats.clipping_scale,
        })
    }

    /// Jacobian of one vocabulary logit with respect to all named parameters.
    pub fn logit_jacobian(
        &self,
        token_ids: &[usize],
        position: usize,
        token_id: usize,
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        self.output_jacobian(token_ids, position, &[(token_id, 1.0)])
    }

    /// Jacobian of `logit(id1) - logit(id0)` with respect to all parameters.
    pub fn margin_jacobian(
        &self,
        token_ids: &[usize],
        position: usize,
        id1: usize,
        id0: usize,
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        self.output_jacobian(token_ids, position, &[(id1, 1.0), (id0, -1.0)])
    }

    fn output_jacobian(
        &self,
        token_ids: &[usize],
        position: usize,
        terms: &[(usize, f64)],
    ) -> Result<BTreeMap<String, Vec<f64>>> {
        validate_example(self.config, token_ids, position, 0)?;
        for &(token, _) in terms {
            if token >= self.config.vocab_size {
                return Err(Error::Index(format!(
                    "logit token {token} is outside vocabulary size {}",
                    self.config.vocab_size
                )));
            }
        }
        let values = self.optimizer.values();
        let (tape, logits, parameter_nodes) =
            forward_tape(self.config, values, token_ids, position)?;
        let mut seed = vec![0.0; self.config.vocab_size];
        for &(token, coefficient) in terms {
            seed[token] += coefficient;
        }
        let node_gradients = tape.backward(&[(logits, seed)])?;
        let mut result = BTreeMap::new();
        for (name, node) in parameter_nodes {
            let len = values[&name].len();
            result.insert(
                name,
                node_gradients[node.index()]
                    .clone()
                    .unwrap_or_else(|| vec![0.0; len]),
            );
        }
        Ok(result)
    }
}

fn initialize_parameters(
    config: TransformerConfig,
    seed: u64,
) -> Result<BTreeMap<String, Parameter>> {
    let d = config.width;
    let f = config.ffn_width;
    let v = config.vocab_size;
    let p = config.max_seq_len;
    let mut specs = vec![
        (
            "token_embedding.weight".to_owned(),
            vec![v, d],
            true,
            None,
            Some(0.04),
        ),
        (
            "position_embedding.weight".to_owned(),
            vec![p, d],
            true,
            None,
            Some(0.04),
        ),
        ("lm_head.weight".to_owned(), vec![v, d], true, None, None),
        ("lm_head.bias".to_owned(), vec![v], false, Some(0.0), None),
    ];
    for layer in 0..config.layers {
        let prefix = format!("layers.{layer}");
        specs.extend([
            (
                format!("{prefix}.attn_norm.weight"),
                vec![d],
                false,
                Some(1.0),
                None,
            ),
            (
                format!("{prefix}.attn_norm.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.attn.q_proj.weight"),
                vec![d, d],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.attn.q_proj.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.attn.k_proj.weight"),
                vec![d, d],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.attn.k_proj.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.attn.v_proj.weight"),
                vec![d, d],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.attn.v_proj.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.attn.o_proj.weight"),
                vec![d, d],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.attn.o_proj.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.mlp_norm.weight"),
                vec![d],
                false,
                Some(1.0),
                None,
            ),
            (
                format!("{prefix}.mlp_norm.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.mlp.fc1.weight"),
                vec![f, d],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.mlp.fc1.bias"),
                vec![f],
                false,
                Some(0.0),
                None,
            ),
            (
                format!("{prefix}.mlp.fc2.weight"),
                vec![d, f],
                true,
                None,
                None,
            ),
            (
                format!("{prefix}.mlp.fc2.bias"),
                vec![d],
                false,
                Some(0.0),
                None,
            ),
        ]);
    }
    // Explicitly keep the schema deterministic while allowing callers to
    // inspect all parameter names through the sorted public map.
    specs.sort_by(|left, right| left.0.cmp(&right.0));
    let mut parameters = BTreeMap::new();
    for (name, shape, decay, fixed, custom_uniform_bound) in specs {
        let count: usize = shape.iter().product();
        let values = if let Some(value) = fixed {
            vec![value; count]
        } else {
            let (fan_in, fan_out) = if shape.len() == 2 {
                (shape[1], shape[0])
            } else {
                (shape[0].max(1), shape[0].max(1))
            };
            let bound =
                custom_uniform_bound.unwrap_or_else(|| (6.0 / (fan_in + fan_out) as f64).sqrt());
            let mut rng = SplitMix64::new(seed ^ fnv1a64(&name));
            (0..count).map(|_| rng.uniform(bound)).collect()
        };
        parameters.insert(name, Parameter::new(shape, values, decay)?);
    }
    Ok(parameters)
}

fn validate_example(
    config: TransformerConfig,
    token_ids: &[usize],
    position: usize,
    target: usize,
) -> Result<()> {
    if token_ids.is_empty() || token_ids.len() > config.max_seq_len {
        return Err(Error::Shape(format!(
            "Transformer sequence length must be in 1..={}, got {}",
            config.max_seq_len,
            token_ids.len()
        )));
    }
    if position >= token_ids.len() {
        return Err(Error::Index(format!(
            "Transformer prediction position {position} is outside sequence length {}",
            token_ids.len()
        )));
    }
    if token_ids.iter().any(|&token| token >= config.vocab_size) {
        return Err(Error::Index(format!(
            "Transformer input token is outside vocabulary size {}",
            config.vocab_size
        )));
    }
    if target >= config.vocab_size {
        return Err(Error::Index(format!(
            "Transformer target token {target} is outside vocabulary size {}",
            config.vocab_size
        )));
    }
    Ok(())
}

fn validate_batch(
    config: TransformerConfig,
    token_ids: &[Vec<usize>],
    positions: &[usize],
    targets: &[usize],
) -> Result<()> {
    config.validate()?;
    if token_ids.is_empty()
        || token_ids.len() != positions.len()
        || token_ids.len() != targets.len()
    {
        return Err(Error::Shape(
            "Transformer batch, target positions, and labels must have the same non-zero length"
                .into(),
        ));
    }
    for index in 0..token_ids.len() {
        validate_example(config, &token_ids[index], positions[index], targets[index])?;
    }
    Ok(())
}

fn forward_logits(
    config: TransformerConfig,
    values: &BTreeMap<String, Vec<f64>>,
    token_ids: &[usize],
    position: usize,
) -> Result<Vec<f64>> {
    let (tape, logits, _) = forward_tape(config, values, token_ids, position)?;
    Ok(tape
        .value(logits)
        .expect("logits node is on tape")
        .data()
        .to_vec())
}

fn forward_tape(
    config: TransformerConfig,
    values: &BTreeMap<String, Vec<f64>>,
    token_ids: &[usize],
    position: usize,
) -> Result<(Tape, NodeId, BTreeMap<String, NodeId>)> {
    let (t, l, p, _) = forward_inputs(config, values, token_ids, position, None)?;
    Ok((t, l, p))
}

fn forward_inputs(
    config: TransformerConfig,
    values: &BTreeMap<String, Vec<f64>>,
    token_ids: &[usize],
    position: usize,
    signals: Option<&[f64]>,
) -> Result<(Tape, NodeId, BTreeMap<String, NodeId>, NodeId)> {
    let mut tape = Tape::new();
    let mut parameter_nodes = BTreeMap::new();
    for (name, parameter) in values {
        let shape = parameter_shape(config, name)?;
        let node = tape.leaf(name, &Check::Full, shape, parameter.clone())?;
        parameter_nodes.insert(name.clone(), node);
    }

    let d = config.width;
    let h = config.heads;
    let dh = d / h;
    let t = token_ids.len();
    let token_indices: Vec<u32> = token_ids.iter().map(|&token| token as u32).collect();
    let positions: Vec<u32> = (0..t).map(|index| index as u32).collect();
    let embedding = parameter_nodes["token_embedding.weight"];
    let position_embedding = parameter_nodes["position_embedding.weight"];
    let token_vectors = ops_index::gather_rows(
        &mut tape,
        "token embeddings",
        &Check::Full,
        embedding,
        &token_indices,
    )?;
    let token_vectors = if let Some(x) = signals {
        let gain = tape.constant(vec![t, 1], x.to_vec())?;
        ops_elementwise::broadcast_mul(
            &mut tape,
            "continuous token amplitude",
            &Check::Full,
            token_vectors,
            gain,
        )?
    } else {
        token_vectors
    };
    let position_vectors = ops_index::gather_rows(
        &mut tape,
        "position embeddings",
        &Check::Full,
        position_embedding,
        &positions,
    )?;
    let x = ops_elementwise::add(
        &mut tape,
        "token plus position embeddings",
        &Check::Full,
        token_vectors,
        position_vectors,
    )?;
    let mut hidden_state = x;
    for layer in 0..config.layers {
        let prefix = format!("layers.{layer}");
        let attention_input = ops_layernorm::layer_norm(
            &mut tape,
            "attention pre-layernorm",
            &Check::Full,
            hidden_state,
            parameter_nodes[&format!("{prefix}.attn_norm.weight")],
            parameter_nodes[&format!("{prefix}.attn_norm.bias")],
            LAYER_NORM_EPSILON,
        )?;

        let projection = |tape: &mut Tape, suffix: &str, input: NodeId| -> Result<NodeId> {
            ops_linear::linear(
                tape,
                suffix,
                &Check::Full,
                input,
                parameter_nodes[&format!("{prefix}.attn.{suffix}.weight")],
                Some(parameter_nodes[&format!("{prefix}.attn.{suffix}.bias")]),
            )
        };
        let q = projection(&mut tape, "q_proj", attention_input)?;
        let k = projection(&mut tape, "k_proj", attention_input)?;
        let v = projection(&mut tape, "v_proj", attention_input)?;
        let q = ops_index::reshape(
            &mut tape,
            "query heads reshape",
            &Check::Full,
            q,
            vec![t, h, dh],
        )?;
        let k = ops_index::reshape(
            &mut tape,
            "key heads reshape",
            &Check::Full,
            k,
            vec![t, h, dh],
        )?;
        let v = ops_index::reshape(
            &mut tape,
            "value heads reshape",
            &Check::Full,
            v,
            vec![t, h, dh],
        )?;
        let q = ops_index::permute(&mut tape, "query heads", &Check::Full, q, vec![1, 0, 2])?;
        let k = ops_index::permute(&mut tape, "key heads", &Check::Full, k, vec![1, 0, 2])?;
        let v = ops_index::permute(&mut tape, "value heads", &Check::Full, v, vec![1, 0, 2])?;
        let kt = ops_index::permute(
            &mut tape,
            "transposed key heads",
            &Check::Full,
            k,
            vec![0, 2, 1],
        )?;
        let scores = ops_pair::matmul(&mut tape, "attention scores", &Check::Full, q, kt)?;
        let scores = ops_elementwise::scale(
            &mut tape,
            "scaled attention scores",
            &Check::Full,
            scores,
            1.0 / (dh as f64).sqrt(),
        )?;
        let mut causal_mask = Vec::with_capacity(h * t * t);
        for _head in 0..h {
            for query in 0..t {
                for key in 0..t {
                    causal_mask.push(key <= query);
                }
            }
        }
        let weights = ops_elementwise::masked_softmax(
            &mut tape,
            "causal attention weights",
            &Check::Full,
            scores,
            &causal_mask,
        )?;
        let attended = ops_pair::matmul(
            &mut tape,
            "attention weighted values",
            &Check::Full,
            weights,
            v,
        )?;
        let attended = ops_index::permute(
            &mut tape,
            "merge attention heads order",
            &Check::Full,
            attended,
            vec![1, 0, 2],
        )?;
        let attended = ops_index::reshape(
            &mut tape,
            "merge attention heads",
            &Check::Full,
            attended,
            vec![t, d],
        )?;
        let attention_output = ops_linear::linear(
            &mut tape,
            "attention output projection",
            &Check::Full,
            attended,
            parameter_nodes[&format!("{prefix}.attn.o_proj.weight")],
            Some(parameter_nodes[&format!("{prefix}.attn.o_proj.bias")]),
        )?;
        let residual = ops_elementwise::add(
            &mut tape,
            "attention residual",
            &Check::Full,
            hidden_state,
            attention_output,
        )?;
        let mlp_input = ops_layernorm::layer_norm(
            &mut tape,
            "MLP pre-layernorm",
            &Check::Full,
            residual,
            parameter_nodes[&format!("{prefix}.mlp_norm.weight")],
            parameter_nodes[&format!("{prefix}.mlp_norm.bias")],
            LAYER_NORM_EPSILON,
        )?;
        let hidden = ops_linear::linear(
            &mut tape,
            "feed-forward input projection",
            &Check::Full,
            mlp_input,
            parameter_nodes[&format!("{prefix}.mlp.fc1.weight")],
            Some(parameter_nodes[&format!("{prefix}.mlp.fc1.bias")]),
        )?;
        let hidden = ops_elementwise::gelu(&mut tape, "feed-forward GELU", &Check::Full, hidden)?;
        let feed_forward = ops_linear::linear(
            &mut tape,
            "feed-forward output projection",
            &Check::Full,
            hidden,
            parameter_nodes[&format!("{prefix}.mlp.fc2.weight")],
            Some(parameter_nodes[&format!("{prefix}.mlp.fc2.bias")]),
        )?;
        hidden_state = ops_elementwise::add(
            &mut tape,
            "feed-forward residual",
            &Check::Full,
            residual,
            feed_forward,
        )?;
    }
    let selected = ops_index::gather_rows(
        &mut tape,
        "prediction hidden state",
        &Check::Full,
        hidden_state,
        &[position as u32],
    )?;
    let logits = ops_linear::linear(
        &mut tape,
        "independent vocabulary projection",
        &Check::Full,
        selected,
        parameter_nodes["lm_head.weight"],
        Some(parameter_nodes["lm_head.bias"]),
    )?;
    Ok((tape, logits, parameter_nodes, selected))
}

fn parameter_shape(config: TransformerConfig, name: &str) -> Result<Vec<usize>> {
    let d = config.width;
    let f = config.ffn_width;
    let v = config.vocab_size;
    match name {
        "token_embedding.weight" => return Ok(vec![v, d]),
        "position_embedding.weight" => return Ok(vec![config.max_seq_len, d]),
        "lm_head.weight" => return Ok(vec![v, d]),
        "lm_head.bias" => return Ok(vec![v]),
        _ => {}
    }
    for layer in 0..config.layers {
        let prefix = format!("layers.{layer}.");
        let Some(local_name) = name.strip_prefix(&prefix) else {
            continue;
        };
        let shape = match local_name {
            "attn.q_proj.weight" | "attn.k_proj.weight" | "attn.v_proj.weight"
            | "attn.o_proj.weight" => vec![d, d],
            "attn.q_proj.bias" | "attn.k_proj.bias" | "attn.v_proj.bias" | "attn.o_proj.bias"
            | "attn_norm.weight" | "attn_norm.bias" | "mlp_norm.weight" | "mlp_norm.bias" => {
                vec![d]
            }
            "mlp.fc1.weight" => vec![f, d],
            "mlp.fc1.bias" => vec![f],
            "mlp.fc2.weight" => vec![d, f],
            "mlp.fc2.bias" => vec![d],
            _ => continue,
        };
        return Ok(shape);
    }
    Err(Error::Value(format!(
        "unknown Transformer parameter {name}"
    )))
}

fn cross_entropy(logits: &[f64], target: usize) -> Result<(f64, Vec<f64>)> {
    if target >= logits.len() || logits.is_empty() {
        return Err(Error::Index(
            "cross-entropy target is outside logits".into(),
        ));
    }
    let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities: Vec<f64> = logits
        .iter()
        .map(|value| (value - max_logit).exp())
        .collect();
    let normalizer: f64 = probabilities.iter().sum();
    if !normalizer.is_finite() || normalizer <= 0.0 {
        return Err(Error::NonFinite("Transformer softmax normalizer".into()));
    }
    for probability in &mut probabilities {
        *probability /= normalizer;
    }
    let loss = max_logit + normalizer.ln() - logits[target];
    if !loss.is_finite() {
        return Err(Error::NonFinite("Transformer cross entropy".into()));
    }
    Ok((loss, probabilities))
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::{TrainableTransformer, TransformerConfig, cross_entropy, forward_logits};
    use crate::optim::AdamWConfig;

    fn tiny_config() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 10,
            max_seq_len: 12,
            width: 4,
            heads: 2,
            ffn_width: 8,
            layers: 1,
        }
    }

    fn two_layer_config() -> TransformerConfig {
        TransformerConfig {
            layers: 2,
            ..tiny_config()
        }
    }

    fn optimizer_config() -> AdamWConfig {
        AdamWConfig::new(0.9, 0.999, 1e-8, 0.0, 100.0).unwrap()
    }

    #[test]
    fn one_layer_schema_and_initialization_remain_compatible() {
        let one = TrainableTransformer::new(tiny_config(), 52, optimizer_config()).unwrap();
        let two = TrainableTransformer::new(two_layer_config(), 52, optimizer_config()).unwrap();
        assert_eq!(one.parameter_count(), 310);
        assert_eq!(two.parameter_count(), 482);
        assert!(
            one.parameters()
                .keys()
                .all(|name| !name.starts_with("layers.1."))
        );
        assert!(
            two.parameters()
                .keys()
                .any(|name| name.starts_with("layers.1."))
        );
        for (name, one_layer_value) in one.parameters() {
            assert_eq!(
                one_layer_value,
                &two.parameters()[name],
                "layer-0/common initialization changed for {name}"
            );
        }
    }

    #[test]
    fn token_and_position_embedding_rows_are_random_and_distinct() {
        let model = TrainableTransformer::new(tiny_config(), 123, optimizer_config()).unwrap();
        let width = tiny_config().width;
        for name in ["token_embedding.weight", "position_embedding.weight"] {
            let rows: Vec<&[f64]> = model.parameters()[name].chunks_exact(width).collect();
            assert!(
                rows.windows(2).any(|pair| pair[0] != pair[1]),
                "{name} rows collapsed"
            );
            assert!(
                model.parameters()[name]
                    .iter()
                    .all(|value| (-0.04..0.04).contains(value)),
                "{name} values are outside U(-0.04, 0.04)"
            );
        }
        assert_ne!(
            model.parameters()["token_embedding.weight"],
            model.parameters()["position_embedding.weight"]
        );
        for name in ["layers.0.attn_norm.weight", "layers.0.mlp_norm.weight"] {
            assert!(model.parameters()[name].iter().all(|&value| value == 1.0));
        }
        for name in ["layers.0.attn_norm.bias", "layers.0.mlp_norm.bias"] {
            assert!(model.parameters()[name].iter().all(|&value| value == 0.0));
        }
    }

    #[test]
    fn future_token_does_not_change_earlier_logits() {
        let first = vec![0, 2, 6, 3, 7];
        let mut changed_future = first.clone();
        changed_future[3] = 9;
        for config in [tiny_config(), two_layer_config()] {
            let model = TrainableTransformer::new(config, 42, optimizer_config()).unwrap();
            let logits_a = model.predict(&first, 2).unwrap();
            let logits_b = model.predict(&changed_future, 2).unwrap();
            assert_eq!(
                logits_a, logits_b,
                "causal leak with {} layers",
                config.layers
            );
        }
    }

    #[test]
    fn full_vocabulary_gradient_matches_finite_difference() {
        let model = TrainableTransformer::new(tiny_config(), 91, optimizer_config()).unwrap();
        let sequence = vec![0, 2, 6, 3, 7];
        let position = 2;
        let target = 9;
        let batch = model
            .batch_gradients(&[sequence.clone()], &[position], &[target])
            .unwrap();
        let epsilon = 1e-6;
        let loss = |values: &std::collections::BTreeMap<String, Vec<f64>>| {
            let logits = forward_logits(tiny_config(), values, &sequence, position).unwrap();
            cross_entropy(&logits, target).unwrap().0
        };
        let mut checked_parameters = vec![
            ("lm_head.weight", 5),
            ("layers.0.attn_norm.weight", 1),
            ("layers.0.mlp_norm.bias", 2),
        ];
        for name in [
            "layers.0.attn.q_proj.weight",
            "layers.0.attn.k_proj.weight",
            "layers.0.attn.v_proj.weight",
            "token_embedding.weight",
            "position_embedding.weight",
        ] {
            let (index, gradient) = batch.parameter_gradients[name]
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
                .expect("each parameter has at least one gradient element");
            assert!(
                gradient.abs() > 1e-12,
                "{name} has no measurable gradient signal"
            );
            checked_parameters.push((name, index));
        }
        for (name, index) in checked_parameters {
            let analytic = batch.parameter_gradients[name][index];
            let mut plus = model.parameters().clone();
            let mut minus = model.parameters().clone();
            plus.get_mut(name).unwrap()[index] += epsilon;
            minus.get_mut(name).unwrap()[index] -= epsilon;
            let numerical = (loss(&plus) - loss(&minus)) / (2.0 * epsilon);
            assert!(
                (analytic - numerical).abs() < 2e-6,
                "{name}[{index}]: analytic={analytic}, numeric={numerical}"
            );
        }
    }

    #[test]
    fn two_layer_qkv_and_norm_gradients_match_finite_differences() {
        let config = two_layer_config();
        let model = TrainableTransformer::new(config, 191, optimizer_config()).unwrap();
        let sequence = vec![0, 2, 6, 3, 7];
        let position = 2;
        let target = 9;
        let batch = model
            .batch_gradients(&[sequence.clone()], &[position], &[target])
            .unwrap();
        let epsilon = 1e-6;
        let loss = |values: &std::collections::BTreeMap<String, Vec<f64>>| {
            let logits = forward_logits(config, values, &sequence, position).unwrap();
            cross_entropy(&logits, target).unwrap().0
        };

        let mut checked_parameters = Vec::new();
        for layer in 0..2 {
            for projection in ["q_proj", "k_proj", "v_proj"] {
                checked_parameters.push(format!("layers.{layer}.attn.{projection}.weight"));
            }
            for norm_parameter in [
                "attn_norm.weight",
                "attn_norm.bias",
                "mlp_norm.weight",
                "mlp_norm.bias",
            ] {
                checked_parameters.push(format!("layers.{layer}.{norm_parameter}"));
            }
        }

        for name in checked_parameters {
            let (index, gradient) = batch.parameter_gradients[&name]
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.abs().total_cmp(&right.abs()))
                .expect("each parameter has at least one gradient element");
            assert!(
                gradient.abs() > 1e-12,
                "{name} has no measurable two-layer gradient signal"
            );
            let analytic = *gradient;
            let mut plus = model.parameters().clone();
            let mut minus = model.parameters().clone();
            plus.get_mut(&name).unwrap()[index] += epsilon;
            minus.get_mut(&name).unwrap()[index] -= epsilon;
            let numerical = (loss(&plus) - loss(&minus)) / (2.0 * epsilon);
            assert!(
                (analytic - numerical).abs() < 3e-6,
                "{name}[{index}]: analytic={analytic}, numeric={numerical}"
            );
        }
    }

    #[test]
    fn train_batch_updates_parameters_and_reports_full_vocab_step() {
        let mut model = TrainableTransformer::new(tiny_config(), 14, optimizer_config()).unwrap();
        let before = model.parameters()["lm_head.weight"].clone();
        let report = model
            .train_batch(&[vec![0, 2, 6, 3]], &[2], &[9], 0.01)
            .unwrap();
        assert_eq!(report.step, 1);
        assert_eq!(model.step_count(), 1);
        assert!(report.mean_cross_entropy.is_finite());
        assert_eq!(report.parameter_count, model.parameter_count());
        assert_ne!(before, model.parameters()["lm_head.weight"]);
    }
}

/// Continuous-input control with the same linear delta update as CRA.
#[derive(Clone)]
pub struct ContinuousTransformer {
    qk_only: bool,
    config: TransformerConfig,
    values: BTreeMap<String, Vec<f64>>,
}
impl ContinuousTransformer {
    pub fn new(config: TransformerConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let values = initialize_parameters(config, seed)?
            .into_iter()
            .map(|(k, p)| (k, p.values))
            .collect();
        Ok(Self {
            config,
            values,
            qk_only: false,
        })
    }
    /// Architecture control, not a full Transformer. Expose only the
    /// two initial projection matrices with the CRA interaction prior.
    pub fn into_pair_control(mut self) -> Self {
        self.qk_only = true;
        self
    }
    pub fn count(&self) -> usize {
        self.values.values().map(Vec::len).sum()
    }
    fn response(&self, c: usize, x: &[f64]) -> Result<(Vec<f64>, f64)> {
        if x.is_empty()
            || x.len() >= self.config.max_seq_len
            || x.len() >= self.config.vocab_size
            || c >= self.config.vocab_size
            || x.iter().any(|a| !a.is_finite())
        {
            return Err(Error::Value("bad observation".into()));
        }
        let w = self.config.width;
        let h = if self.qk_only {
            if x.len() >= w {
                return Err(Error::Value("observation too wide".into()));
            }
            let project = |r: &[f64]| r.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() + r[x.len()];
            self.values["layers.0.attn.q_proj.weight"]
                .chunks_exact(w)
                .zip(self.values["layers.0.attn.k_proj.weight"].chunks_exact(w))
                .map(|(a, b)| project(a) * project(b))
                .collect::<Vec<_>>()
        } else {
            let ids: Vec<_> = (0..=x.len()).collect();
            let mut gains = x.to_vec();
            gains.push(1.);
            let (t, _, _, h) =
                forward_inputs(self.config, &self.values, &ids, x.len(), Some(&gains))?;
            t.node_value(h).data().to_vec()
        };
        let pred = self.values["lm_head.weight"][c * w..(c + 1) * w]
            .iter()
            .zip(&h)
            .map(|(a, b)| a * b)
            .sum::<f64>()
            * w as f64;
        Ok((h, pred))
    }
    pub fn predict(&self, c: usize, x: &[f64]) -> Result<f64> {
        Ok(self.response(c, x)?.1)
    }
    pub fn observe(
        &mut self,
        tr: &mut crate::lm::relation::DeltaTrace,
        x: &[f64],
        y: f64,
    ) -> Result<f64> {
        let c = tr.channel();
        let (h, p) = self.response(c, x)?;
        let w = self.config.width;
        let rows = &self.values["lm_head.weight"];
        let history = rows.chunks_exact(w).take(tr.history()).collect::<Vec<_>>();
        let step = tr.learn(&h, &history, &rows[c * w..(c + 1) * w], (y - p) / w as f64)?;
        let row = &mut self.values.get_mut("lm_head.weight").unwrap()[c * w..(c + 1) * w];
        for (a, b) in row.iter_mut().zip(step) {
            *a += b;
        }
        Ok(p)
    }
}

impl TrainableTransformer {
    /// Update the full continuous Transformer from a single terminal signal.
    pub fn continuous_step(
        &mut self,
        c: usize,
        x: &[f64],
        feedback: Option<(f64, f64)>,
    ) -> Result<f64> {
        let config = self.config;
        if x.is_empty()
            || x.len() >= config.max_seq_len
            || x.len() >= config.vocab_size
            || c >= config.vocab_size
            || x.iter().any(|z| !z.is_finite())
        {
            return Err(Error::Value("bad continuous input".into()));
        }
        let ids: Vec<_> = (0..=x.len()).collect();
        let mut gains = x.to_vec();
        gains.push(1.);
        let (t, out, nodes, _) =
            forward_inputs(config, self.optimizer.values(), &ids, x.len(), Some(&gains))?;
        let scale = config.width as f64;
        let y = t.node_value(out).data()[c] * scale;
        if let Some((target, lr)) = feedback {
            let mut seed = vec![0.; config.vocab_size];
            seed[c] = (y - target) / scale;
            let mut grad = t.backward(&[(out, seed)])?;
            let mut updates = BTreeMap::new();
            for (name, id) in nodes {
                updates.insert(
                    name,
                    grad[id.index()]
                        .take()
                        .ok_or_else(|| Error::Value("missing gradient".into()))?,
                );
            }
            self.optimizer.step(lr, &updates)?;
        }
        Ok(y)
    }
}

mod ports;
