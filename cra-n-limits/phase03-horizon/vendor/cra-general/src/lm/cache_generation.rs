//! Optional CPU FP64 autoregressive generation with a causal source cache.
//!
//! Dynamic models and models with active experience always use the full
//! causal prefix. The fixed source cache cannot represent recurrent carries.
//!
//! For a cold fixed layout, the prompt is evaluated through the ordinary low-memory
//! full-prefix path, preserving its validation and finite-check order. An
//! explicit streaming-prefill API instead evaluates prompt positions one at a
//! time with `core::incremental`; it uses less working memory, but can report a
//! numerical error from an earlier target before one from a later prompt
//! position. Subsequent generation steps use the same incremental core in
//! either mode. CUDA generation continues to use the existing implementation
//! because one-row FP32 GEMMs may change top-k ties and greedy argmax decisions.

use super::generation::{GenerationSampling, Sampler};
use super::{GeneralCraLm, TokenBatch};
use crate::core::incremental::{
    CoreParameterCache, LastTarget, SourceRow, forward_last_target_cached, project_head,
    reference_last_selection_layer, rows_from_forward, validate_core_parameters_with_layers,
};
use crate::error::{Error, Result};
use crate::select::Selection;

/// One inference step, recorded before choosing the next token.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StepTrace {
    /// Prefix whose final target produced these logits.
    pub(crate) prefix: Vec<i64>,
    /// FP64 logits for the final valid token.
    pub(crate) logits: Vec<f64>,
    /// Exact discrete selection for that target.
    pub(crate) selection: Selection,
}

/// Complete result used by parity tests and optional diagnostics.
#[cfg(test)]
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GenerationTrace {
    pub(crate) tokens: Vec<i64>,
    pub(crate) steps: Vec<StepTrace>,
}

/// Greedy generation through the CPU FP64 source-cache path.
///
/// Its semantic reference is [`super::generation::greedy_generate_low_memory`]:
/// both use the Rust FP64 model and the low-memory stable pair selector. No
/// parameters, training state, or checkpoint fields are added.
pub fn greedy_generate_cached(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<Vec<i64>> {
    generate_cached_with_sampling(
        model,
        prompt,
        max_new_tokens,
        eos,
        GenerationSampling::Greedy,
    )
}

/// Generate with the CPU causal source cache and the selected token sampler.
pub fn generate_cached_with_sampling(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    options: GenerationSampling,
) -> Result<Vec<i64>> {
    // The static source cache does not contain the extra population rows.
    // Recompute the active prefix instead of silently discarding experience.
    if model.config().is_dynamic() || model.evolution().active() {
        return super::generation::generate_with_sampling(
            model,
            prompt,
            max_new_tokens,
            eos,
            true,
            options,
        );
    }
    let mut sampler = Sampler::new(options)?;
    Ok(greedy_generate_cached_impl(
        model,
        prompt,
        max_new_tokens,
        eos,
        false,
        CachedPrefill::Full,
        &mut sampler,
    )?
    .0)
}

/// Generate with the CPU causal source cache and streaming prompt prefill.
///
/// This opt-in mode processes prompt tokens from left to right through the
/// incremental CRA core and retains only the source cache. It avoids keeping a
/// full prompt-sized forward tape alive. When both paths complete successfully,
/// it uses the same FP64 operations and stable pair selector as the default
/// cached API, and its logits, discrete selections, and generated tokens are
/// bitwise identical.
///
/// Error priority differs from full prefill when multiple prompt targets have
/// simultaneous numerical failures: the earliest target evaluated by the
/// incremental path wins, whereas full prefill validates every prompt
/// embedding, then runs the complete core builder, then validates each valid
/// row's LM-head logits. Streaming validates embeddings, core results, and
/// head logits target by target. Core parameters are still validated up front
/// in the original stable order; embedding and head parameters are validated
/// when their selected rows are used, matching the model's existing scope.
/// Use [`generate_cached_with_sampling`] when matching full-prefill error
/// priority is required.
pub fn generate_cached_streaming_prefill_with_sampling(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    options: GenerationSampling,
) -> Result<Vec<i64>> {
    // The static source cache does not contain the extra population rows.
    // Recompute the active prefix instead of silently discarding experience.
    if model.config().is_dynamic() || model.evolution().active() {
        return super::generation::generate_with_sampling(
            model,
            prompt,
            max_new_tokens,
            eos,
            true,
            options,
        );
    }
    let mut sampler = Sampler::new(options)?;
    Ok(greedy_generate_cached_impl(
        model,
        prompt,
        max_new_tokens,
        eos,
        false,
        CachedPrefill::Streaming,
        &mut sampler,
    )?
    .0)
}

#[cfg(test)]
pub(crate) fn greedy_generate_cached_trace(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<GenerationTrace> {
    let mut sampler = Sampler::new(GenerationSampling::Greedy)?;
    let (tokens, steps) = greedy_generate_cached_impl(
        model,
        prompt,
        max_new_tokens,
        eos,
        true,
        CachedPrefill::Full,
        &mut sampler,
    )?;
    Ok(GenerationTrace { tokens, steps })
}

#[cfg(test)]
pub(crate) fn greedy_generate_cached_streaming_prefill_trace(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<GenerationTrace> {
    let mut sampler = Sampler::new(GenerationSampling::Greedy)?;
    let (tokens, steps) = greedy_generate_cached_impl(
        model,
        prompt,
        max_new_tokens,
        eos,
        true,
        CachedPrefill::Streaming,
        &mut sampler,
    )?;
    Ok(GenerationTrace { tokens, steps })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CachedPrefill {
    Full,
    Streaming,
}

fn greedy_generate_cached_impl(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
    capture_trace: bool,
    prefill_mode: CachedPrefill,
    sampler: &mut Sampler,
) -> Result<(Vec<i64>, Vec<StepTrace>)> {
    validate_generation_request(model, prompt, max_new_tokens, eos)?;
    if model.round_count() > 1 {
        return Err(Error::Value(
            "cached generation does not yet support shared recurrent rounds".into(),
        ));
    }
    let mut tokens = prompt.to_vec();
    if max_new_tokens == 0 {
        return Ok((tokens, Vec::new()));
    }
    let config = model.config();
    let layer_count = model.layer_count();
    let (mut next_logits, mut next_selection, mut rows, parameter_cache) = match prefill_mode {
        CachedPrefill::Full => {
            let batch = TokenBatch::from_i64(vec![1, prompt.len()], prompt.to_vec(), None)?;
            // Full prefill is intentional by default: it runs every
            // historical target through the production builder before any
            // cache is trusted and supplies exact source projections for
            // all but the final token.
            let prefill = model.training_forward(&batch, true)?;
            let next_logits = prefill.last_valid_logits()?;
            let next_selection = if capture_trace {
                Some(reference_last_selection_layer(
                    config,
                    &prefill,
                    prompt.len() - 1,
                    layer_count,
                    layer_count - 1,
                )?)
            } else {
                None
            };
            let rows = source_rows_from_prefill(&prefill, prompt.len(), config.width, layer_count)?;
            drop(prefill);
            // The ordinary full-prefix pass checked all core parameters.
            // The model is immutably borrowed for this whole call, so the
            // shared handles remain valid for every later one-token tape.
            let parameter_cache = layer_parameter_caches(model, layer_count);
            (next_logits, next_selection, rows, parameter_cache)
        }
        CachedPrefill::Streaming => {
            // Validate all core parameters before the first target, then
            // retain Arc-backed handles for each short-lived tape.
            validate_core_parameters_with_layers(model.weights(), layer_count)?;
            let parameter_cache = layer_parameter_caches(model, layer_count);
            let (logits, selection, rows) =
                streaming_prefill(model, prompt, capture_trace, &parameter_cache)?;
            (logits, selection, rows, parameter_cache)
        }
    };
    let mut steps = if capture_trace {
        Vec::with_capacity(max_new_tokens)
    } else {
        Vec::new()
    };

    for step in 0..max_new_tokens {
        if capture_trace {
            steps.push(StepTrace {
                prefix: tokens.clone(),
                logits: next_logits.clone(),
                selection: next_selection
                    .as_ref()
                    .expect("trace selection is captured for every step")
                    .clone(),
            });
        }
        let token = sampler.select(&next_logits)?;
        tokens.push(token);
        if Some(token) == eos {
            break;
        }
        if step + 1 == max_new_tokens {
            break;
        }

        let target = tokens.len() - 1;
        if rows.len() != layer_count {
            return Err(Error::Shape(format!(
                "generation cache has {} layer sources, expected {layer_count}",
                rows.len()
            )));
        }

        let mut layer_input = embedding_sum(model, token as usize, target)?;
        let mut final_selection = None;
        for layer in 0..layer_count {
            if rows[layer].len() != target {
                return Err(Error::Shape(format!(
                    "generation cache for layer {layer} has {} source rows for target {target}",
                    rows[layer].len()
                )));
            }
            let LastTarget { output, selection } = forward_last_target_cached(
                config,
                &parameter_cache[layer],
                &layer_input,
                &mut rows[layer],
            )?;
            // Store this layer's input, since that is what a later target reads
            // as a source at the same layer. Its output feeds the next layer.
            rows[layer].push(SourceRow::new(layer_input));
            layer_input = output;
            final_selection = Some(selection);
        }
        next_logits = project_head(model.weights(), &layer_input)?;
        next_selection =
            capture_trace.then(|| final_selection.expect("a validated LM has at least one layer"));
    }

    Ok((tokens, steps))
}

fn validate_generation_request(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_new_tokens: usize,
    eos: Option<i64>,
) -> Result<()> {
    let config = model.config();
    if prompt.is_empty() || prompt.len() > config.max_tokens {
        return Err(Error::Value(
            "prompt must be nonempty and within max_tokens".into(),
        ));
    }
    if prompt
        .iter()
        .any(|&id| id < 0 || id as u64 >= config.vocab_size as u64)
        || eos.is_some_and(|id| id < 0 || id as u64 >= config.vocab_size as u64)
    {
        return Err(Error::Value(
            "token IDs must be within the vocabulary".into(),
        ));
    }
    let limit = prompt
        .len()
        .checked_add(max_new_tokens)
        .ok_or_else(|| Error::Overflow("generation length overflows usize".into()))?;
    if limit > config.max_tokens {
        return Err(Error::Value("generation length exceeds max_tokens".into()));
    }
    Ok(())
}

fn source_rows_from_prefill(
    forward: &super::LmForward,
    tokens: usize,
    width: usize,
    layer_count: usize,
) -> Result<Vec<Vec<SourceRow>>> {
    let mut layer_rows = Vec::with_capacity(layer_count);
    for layer in 0..layer_count {
        let prefix = if layer_count == 1 {
            "core.".to_owned()
        } else {
            format!("core.layers.{layer}.")
        };
        let input_name = if layer == 0 {
            "clean_inputs".to_owned()
        } else {
            format!("core.layers.{}.output", layer - 1)
        };
        let inputs = rows_from_forward(forward, &input_name, tokens, width)?;
        let addresses = rows_from_forward(forward, &format!("{prefix}address"), tokens, width)?;
        let contents = rows_from_forward(forward, &format!("{prefix}content"), tokens, width)?;
        let left_addresses =
            rows_from_forward(forward, &format!("{prefix}left_address"), tokens, width)?;
        let right_addresses =
            rows_from_forward(forward, &format!("{prefix}right_address"), tokens, width)?;
        let mut rows: Vec<SourceRow> = inputs.into_iter().map(SourceRow::new).collect();

        // Full causal prefill evaluates source projections for every valid
        // position except the final token. Role addresses are only read when
        // some target already has at least two legal sources (prompt >= 3).
        for index in 0..tokens.saturating_sub(1) {
            rows[index].address = Some(addresses[index].clone());
            rows[index].content = Some(contents[index].clone());
            if tokens >= 3 {
                rows[index].left_address = Some(left_addresses[index].clone());
                rows[index].right_address = Some(right_addresses[index].clone());
            }
        }
        layer_rows.push(rows);
    }
    Ok(layer_rows)
}

fn layer_parameter_caches(model: &GeneralCraLm, layer_count: usize) -> Vec<CoreParameterCache> {
    (0..layer_count)
        .map(|layer| CoreParameterCache::from_validated_layer(model.weights(), layer_count, layer))
        .collect()
}

/// Evaluate the prompt one target at a time while retaining only source rows.
/// Every target's head logits are checked for finiteness, but only the final
/// target's logits are captured; each earlier logits vector and tape is
/// dropped immediately after validation.
fn streaming_prefill(
    model: &GeneralCraLm,
    prompt: &[i64],
    capture_trace: bool,
    parameter_caches: &[CoreParameterCache],
) -> Result<(Vec<f64>, Option<Selection>, Vec<Vec<SourceRow>>)> {
    let config = model.config();
    let layer_count = model.layer_count();
    if parameter_caches.len() != layer_count {
        return Err(Error::Shape(
            "generation layer parameter cache mismatch".into(),
        ));
    }
    let mut rows: Vec<Vec<SourceRow>> = (0..layer_count)
        .map(|_| Vec::with_capacity(prompt.len()))
        .collect();
    let mut logits = None;
    let mut final_selection = None;

    for (position, &token) in prompt.iter().enumerate() {
        let mut layer_input = embedding_sum(model, token as usize, position)?;
        let mut token_selection = None;
        for layer in 0..layer_count {
            let LastTarget { output, selection } = forward_last_target_cached(
                config,
                &parameter_caches[layer],
                &layer_input,
                &mut rows[layer],
            )?;
            rows[layer].push(SourceRow::new(layer_input));
            layer_input = output;
            token_selection = Some(selection);
        }
        let target_logits = project_head(model.weights(), &layer_input)?;
        if position + 1 == prompt.len() {
            logits = Some(target_logits);
            if capture_trace {
                final_selection = token_selection;
            }
        }
        // Source projections remain lazy: the next target will compute them
        // just before source reads, matching the full builder.
    }

    Ok((
        logits.expect("validated prompt is nonempty"),
        final_selection,
        rows,
    ))
}

fn embedding_sum(model: &GeneralCraLm, token: usize, position: usize) -> Result<Vec<f64>> {
    let config = model.config();
    let width = config.width;
    let token_embedding = model
        .weights()
        .tensor("token_embedding.weight")
        .ok_or_else(|| Error::Shape("missing parameter token_embedding.weight".into()))?;
    let position_embedding = model
        .weights()
        .tensor("position_embedding.weight")
        .ok_or_else(|| Error::Shape("missing parameter position_embedding.weight".into()))?;
    let token_start = token
        .checked_mul(width)
        .ok_or_else(|| Error::Overflow("token embedding offset overflows usize".into()))?;
    let position_start = position
        .checked_mul(width)
        .ok_or_else(|| Error::Overflow("position embedding offset overflows usize".into()))?;
    let token_row = token_embedding
        .data()
        .get(token_start..token_start + width)
        .ok_or_else(|| {
            Error::Index(format!("token embedding row {token} is outside vocabulary"))
        })?;
    let position_row = position_embedding
        .data()
        .get(position_start..position_start + width)
        .ok_or_else(|| {
            Error::Index(format!(
                "position embedding row {position} is outside max_tokens"
            ))
        })?;
    let result: Vec<f64> = token_row
        .iter()
        .zip(position_row)
        // The full LM scatters each embedding sum into a +0 initialized row.
        // Keep that addition so a -0 sum is normalized the same way.
        .map(|(token_value, position_value)| 0.0 + (token_value + position_value))
        .collect();
    if !result.iter().all(|value| value.is_finite()) {
        return Err(Error::Value(
            "valid tokens must contain only finite values".to_owned(),
        ));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::{
        GeneralCraLm, generate_cached_streaming_prefill_with_sampling,
        generate_cached_with_sampling, greedy_generate_cached,
        greedy_generate_cached_streaming_prefill_trace, greedy_generate_cached_trace,
        validate_generation_request,
    };
    use crate::config::LmConfig;
    use crate::core::incremental::{
        forward_last_target, reference_last_selection, reference_last_selection_layer,
        rows_from_forward,
    };
    use crate::error::Error;
    use crate::lm::TokenBatch;
    use crate::lm::generation::{GenerationSampling, greedy_generate_low_memory};
    use crate::weights::{init_lm, init_lm_with_layers};

    fn model(
        vocab: usize,
        width: usize,
        slots: usize,
        pair_cap: usize,
        max_tokens: usize,
    ) -> GeneralCraLm {
        model_with_seed(vocab, width, slots, pair_cap, max_tokens, 17)
    }

    fn model_with_seed(
        vocab: usize,
        width: usize,
        slots: usize,
        pair_cap: usize,
        max_tokens: usize,
        seed: u64,
    ) -> GeneralCraLm {
        let config = LmConfig::new(vocab, width, slots, pair_cap, max_tokens).unwrap();
        let weights = init_lm(&config, seed);
        GeneralCraLm::new(config, weights).unwrap()
    }

    fn multilayer_model(
        layers: usize,
        seed: u64,
        width: usize,
        slots: usize,
        pair_cap: usize,
        max_tokens: usize,
    ) -> GeneralCraLm {
        let config = LmConfig::new(11, width, slots, pair_cap, max_tokens).unwrap();
        let weights = init_lm_with_layers(&config, layers, seed).unwrap();
        GeneralCraLm::new_with_layers(config, weights, layers).unwrap()
    }

    #[test]
    fn cached_generation_rejects_shared_recurrent_rounds() {
        let config = LmConfig::new(11, 4, 2, 2, 6).unwrap();
        let weights = init_lm(&config, 113);
        let model = GeneralCraLm::new_with_rounds(config, weights, 2).unwrap();
        let error = greedy_generate_cached(&model, &[0, 1], 1, None).unwrap_err();
        assert!(matches!(
            error,
            Error::Value(message)
                if message == "cached generation does not yet support shared recurrent rounds"
        ));
        let error = generate_cached_streaming_prefill_with_sampling(
            &model,
            &[0, 1],
            1,
            None,
            GenerationSampling::Greedy,
        )
        .unwrap_err();
        assert!(matches!(
            error,
            Error::Value(message)
                if message == "cached generation does not yet support shared recurrent rounds"
        ));
    }

    fn assert_same_bits(left: &[f64], right: &[f64], label: &str) {
        assert_eq!(left.len(), right.len(), "{label} length");
        for (index, (a, b)) in left.iter().zip(right).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{label}[{index}]: {a} vs {b}");
        }
    }

    fn assert_same_selection_bits(
        actual: &crate::select::Selection,
        expected: &crate::select::Selection,
        label: &str,
    ) {
        assert_eq!(actual.k, expected.k, "{label} k");
        assert_eq!(actual.n, expected.n, "{label} n");
        assert_eq!(actual.indices, expected.indices, "{label} indices");
        assert_eq!(actual.valid, expected.valid, "{label} valid");
        assert_same_bits(&actual.scores, &expected.scores, &format!("{label} scores"));
        assert_same_bits(
            &actual.weights,
            &expected.weights,
            &format!("{label} weights"),
        );
    }

    #[test]
    fn cached_each_step_matches_full_prefix_logits_and_selection() {
        for (seed, width, slots, pair_cap, max_tokens, prompt, new_tokens) in [
            (17, 3, 2, 3, 8, vec![0], 5),
            (29, 4, 1, 5, 9, vec![1, 2], 5),
            (31, 2, 3, 64, 8, vec![3, 1, 0], 5),
            (43, 5, 2, 7, 10, vec![4, 2, 1, 3], 5),
        ] {
            let model = model_with_seed(7, width, slots, pair_cap, max_tokens, seed);
            let actual = greedy_generate_cached_trace(&model, &prompt, new_tokens, None).unwrap();
            let expected_tokens =
                greedy_generate_low_memory(&model, &prompt, new_tokens, None).unwrap();
            assert_eq!(actual.tokens, expected_tokens);

            for step in &actual.steps {
                let batch =
                    TokenBatch::from_i64(vec![1, step.prefix.len()], step.prefix.clone(), None)
                        .unwrap();
                let forward = model.training_forward(&batch, true).unwrap();
                let logits = forward.last_valid_logits().unwrap();
                assert_same_bits(&step.logits, &logits, "step logits");
                let selection =
                    reference_last_selection(model.config(), &forward, step.prefix.len() - 1)
                        .unwrap();
                assert_same_selection_bits(&step.selection, &selection, "step selection");
                let selected_scores = forward.value("core.selected_scores").unwrap();
                let selected_weights = forward.value("core.selected_weights").unwrap();
                let selected_values = step.selection.k * model.config().slots;
                let selection_start = (step.prefix.len() - 1) * selected_values;
                assert_same_bits(
                    &step.selection.scores,
                    &selected_scores.data()[selection_start..selection_start + selected_values],
                    "builder selected scores",
                );
                assert_same_bits(
                    &step.selection.weights,
                    &selected_weights.data()[selection_start..selection_start + selected_values],
                    "builder selected weights",
                );
            }
        }
    }

    #[test]
    fn multilayer_cached_each_step_matches_full_prefix_logits_and_selection() {
        for (layers, seed, width, slots, pair_cap, max_tokens, prompt) in [
            (2, 17, 3, 2, 3, 9, vec![0]),
            (2, 29, 4, 1, 5, 10, vec![1, 2]),
            (3, 31, 2, 3, 64, 9, vec![3, 1, 0]),
            (3, 43, 5, 2, 7, 10, vec![4, 2, 1, 3]),
        ] {
            let model = multilayer_model(layers, seed, width, slots, pair_cap, max_tokens);
            let new_tokens = max_tokens - prompt.len();
            let expected_tokens =
                greedy_generate_low_memory(&model, &prompt, new_tokens, None).unwrap();
            for actual in [
                greedy_generate_cached_trace(&model, &prompt, new_tokens, None).unwrap(),
                greedy_generate_cached_streaming_prefill_trace(&model, &prompt, new_tokens, None)
                    .unwrap(),
            ] {
                assert_eq!(actual.tokens, expected_tokens);
                for step in &actual.steps {
                    let batch =
                        TokenBatch::from_i64(vec![1, step.prefix.len()], step.prefix.clone(), None)
                            .unwrap();
                    let forward = model.training_forward(&batch, true).unwrap();
                    assert_same_bits(
                        &step.logits,
                        &forward.last_valid_logits().unwrap(),
                        "multilayer step logits",
                    );
                    let selection = reference_last_selection_layer(
                        model.config(),
                        &forward,
                        step.prefix.len() - 1,
                        layers,
                        layers - 1,
                    )
                    .unwrap();
                    assert_same_selection_bits(
                        &step.selection,
                        &selection,
                        "multilayer step selection",
                    );
                    let prefix = format!("core.layers.{}.", layers - 1);
                    let selected_scores =
                        forward.value(&format!("{prefix}selected_scores")).unwrap();
                    let selected_weights =
                        forward.value(&format!("{prefix}selected_weights")).unwrap();
                    let selected_values = step.selection.k * model.config().slots;
                    let selection_start = (step.prefix.len() - 1) * selected_values;
                    assert_same_bits(
                        &step.selection.scores,
                        &selected_scores.data()[selection_start..selection_start + selected_values],
                        "multilayer builder selected scores",
                    );
                    assert_same_bits(
                        &step.selection.weights,
                        &selected_weights.data()
                            [selection_start..selection_start + selected_values],
                        "multilayer builder selected weights",
                    );
                }
            }
        }
    }

    #[test]
    fn streaming_prefill_matches_full_prefill_bits_and_selections() {
        for (seed, width, slots, pair_cap, max_tokens, prompt, new_tokens) in [
            (17, 3, 2, 3, 8, vec![0], 5),
            (29, 4, 1, 5, 9, vec![1, 2], 5),
            (31, 2, 3, 64, 8, vec![3, 1, 0], 5),
            (43, 5, 2, 7, 10, vec![4, 2, 1, 3], 5),
        ] {
            let model = model_with_seed(7, width, slots, pair_cap, max_tokens, seed);
            let full = greedy_generate_cached_trace(&model, &prompt, new_tokens, None).unwrap();
            let streaming =
                greedy_generate_cached_streaming_prefill_trace(&model, &prompt, new_tokens, None)
                    .unwrap();
            assert_eq!(streaming.tokens, full.tokens, "seed {seed}");
            assert_eq!(streaming.steps.len(), full.steps.len(), "seed {seed}");
            for (index, (actual, expected)) in streaming.steps.iter().zip(&full.steps).enumerate() {
                assert_eq!(actual.prefix, expected.prefix, "seed {seed}, step {index}");
                assert_same_bits(
                    &actual.logits,
                    &expected.logits,
                    &format!("streamed logits seed {seed}, step {index}"),
                );
                assert_same_selection_bits(
                    &actual.selection,
                    &expected.selection,
                    &format!("streamed selection seed {seed}, step {index}"),
                );
            }
        }
    }

    #[test]
    fn streaming_prefill_sampling_matches_full_prefill() {
        let model = model_with_seed(9, 4, 2, 5, 12, 71);
        for options in [
            GenerationSampling::Sample {
                temperature: 0.7,
                top_k: Some(4),
                seed: 1234,
            },
            GenerationSampling::Sample {
                temperature: 1.4,
                top_k: None,
                seed: u64::MAX,
            },
        ] {
            let full = generate_cached_with_sampling(&model, &[0, 2, 5], 7, None, options).unwrap();
            let streaming = generate_cached_streaming_prefill_with_sampling(
                &model,
                &[0, 2, 5],
                7,
                None,
                options,
            )
            .unwrap();
            assert_eq!(streaming, full);
        }
    }

    #[test]
    fn multilayer_cached_and_streaming_sampling_match_full_prefix() {
        for (layers, seed, prompt) in [(2, 101, vec![0, 1]), (3, 107, vec![2, 3, 4])] {
            let model = multilayer_model(layers, seed, 4, 2, 5, 10);
            let sampling = GenerationSampling::Sample {
                temperature: 0.85,
                top_k: Some(5),
                seed: 31337,
            };
            let expected = super::super::generation::generate_with_sampling(
                &model,
                &prompt,
                10 - prompt.len(),
                None,
                true,
                sampling,
            )
            .unwrap();
            let full_cached =
                generate_cached_with_sampling(&model, &prompt, 10 - prompt.len(), None, sampling)
                    .unwrap();
            let streaming = generate_cached_streaming_prefill_with_sampling(
                &model,
                &prompt,
                10 - prompt.len(),
                None,
                sampling,
            )
            .unwrap();
            assert_eq!(full_cached, expected);
            assert_eq!(streaming, expected);
        }
    }

    #[test]
    fn multilayer_streaming_validates_every_core_layer_before_embeddings() {
        let mut model = multilayer_model(2, 181, 3, 2, 4, 6);
        *model
            .weights_mut()
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()
            .first_mut()
            .unwrap() = f64::NAN;
        *model
            .weights_mut()
            .tensor_mut("core.layers.1.output.weight")
            .unwrap()
            .data_mut()
            .first_mut()
            .unwrap() = f64::NAN;

        let error = generate_cached_streaming_prefill_with_sampling(
            &model,
            &[0, 1],
            1,
            None,
            GenerationSampling::Greedy,
        )
        .unwrap_err();
        assert_eq!(
            error,
            Error::NonFiniteParam("layers.1.output.weight".into())
        );
    }

    #[test]
    fn cache_preserves_first_token_and_two_source_threshold() {
        let model = model(5, 2, 2, 4, 8);
        let trace = greedy_generate_cached_trace(&model, &[0], 4, None).unwrap();
        assert_eq!(trace.steps.len(), 4);
        assert!(trace.steps[0].selection.valid.iter().all(|valid| !valid));
        assert!(trace.steps[1].selection.valid.iter().all(|valid| !valid));
        assert!(trace.steps[2].selection.valid.iter().any(|valid| *valid));
        assert!(trace.steps[3].selection.valid.iter().any(|valid| *valid));
    }

    #[test]
    fn max_new_tokens_zero_does_not_run_model_validation() {
        let mut model = model(5, 2, 1, 2, 4);
        model
            .weights_mut()
            .tensor_mut("core.address.weight")
            .unwrap()
            .data_mut()[0] = f64::NAN;
        assert_eq!(
            greedy_generate_cached(&model, &[1], 0, None).unwrap(),
            vec![1]
        );
        assert_eq!(
            greedy_generate_low_memory(&model, &[1], 0, None).unwrap(),
            vec![1]
        );
        assert_eq!(
            super::generate_cached_streaming_prefill_with_sampling(
                &model,
                &[1],
                0,
                None,
                GenerationSampling::Greedy,
            )
            .unwrap(),
            vec![1]
        );
    }

    #[test]
    fn generation_validation_order_matches_existing_api() {
        let model = model(5, 2, 1, 1, 4);
        assert_eq!(
            validate_generation_request(&model, &[], 1, Some(-1)).unwrap_err(),
            Error::Value("prompt must be nonempty and within max_tokens".into())
        );
        assert_eq!(
            validate_generation_request(&model, &[5], 1, Some(-1)).unwrap_err(),
            Error::Value("token IDs must be within the vocabulary".into())
        );
        assert_eq!(
            validate_generation_request(&model, &[1, 2], usize::MAX, None).unwrap_err(),
            Error::Overflow("generation length overflows usize".into())
        );
        assert_eq!(
            validate_generation_request(&model, &[0, 1, 2, 3], 1, None).unwrap_err(),
            Error::Value("generation length exceeds max_tokens".into())
        );
        assert_eq!(
            validate_generation_request(&model, &[0], 1, Some(5)).unwrap_err(),
            Error::Value("token IDs must be within the vocabulary".into())
        );
    }

    #[test]
    fn cached_embedding_preserves_scattered_signed_zero() {
        let mut model = model(4, 1, 1, 1, 4);
        model
            .weights_mut()
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()[1] = -0.0;
        model
            .weights_mut()
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()[0] = -0.0;

        let cached = super::embedding_sum(&model, 1, 0).unwrap();
        let batch = TokenBatch::from_i64(vec![1, 1], vec![1], None).unwrap();
        let reference = model.training_forward(&batch, true).unwrap();
        let clean = reference.value("clean_inputs").unwrap().data();
        assert_eq!(cached[0].to_bits(), clean[0].to_bits());
        assert_eq!(cached[0].to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn eos_is_included_and_stops_without_projecting_its_embedding() {
        let mut model = model(4, 2, 1, 1, 6);
        model
            .weights_mut()
            .tensor_mut("lm_head.weight")
            .unwrap()
            .data_mut()
            .fill(0.0);
        model
            .weights_mut()
            .tensor_mut("lm_head.bias")
            .unwrap()
            .data_mut()
            .copy_from_slice(&[0.0, 0.0, 9.0, 0.0]);
        // If an EOS token were embedded after selection, this legal non-finite
        // row would trigger a valid-token error. Greedy decoding stops first.
        model
            .weights_mut()
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()[2 * 2] = f64::NAN;
        // Token 2 is EOS; the generated EOS itself is returned, then decoding
        // stops before a follow-up forward/embedding gather.
        let trace = greedy_generate_cached_trace(&model, &[1], 4, Some(2)).unwrap();
        assert_eq!(trace.tokens, vec![1, 2]);
        assert_eq!(trace.steps.len(), 1);
    }

    #[test]
    fn cached_prefill_uses_the_full_history_and_exposes_source_rows() {
        let model = model(6, 3, 2, 2, 6);
        let batch = TokenBatch::from_i64(vec![1, 4], vec![0, 1, 2, 3], None).unwrap();
        let forward = model.training_forward(&batch, true).unwrap();
        let inputs = rows_from_forward(&forward, "clean_inputs", 4, 3).unwrap();
        assert_eq!(inputs.len(), 4);
        let trace = greedy_generate_cached_trace(&model, &[0, 1, 2, 3], 1, None).unwrap();
        assert_eq!(trace.steps[0].prefix, vec![0, 1, 2, 3]);
    }

    #[test]
    fn all_prefill_modes_validate_earlier_prompt_embedding_rows() {
        let mut model = model(6, 3, 2, 2, 6);
        model
            .weights_mut()
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()[0] = f64::NAN;
        let cached = greedy_generate_cached(&model, &[0, 1, 2], 1, None).unwrap_err();
        let recomputed = greedy_generate_low_memory(&model, &[0, 1, 2], 1, None).unwrap_err();
        let streaming = super::generate_cached_streaming_prefill_with_sampling(
            &model,
            &[0, 1, 2],
            1,
            None,
            GenerationSampling::Greedy,
        )
        .unwrap_err();
        assert_eq!(
            cached,
            Error::Value("valid tokens must contain only finite values".into())
        );
        assert_eq!(cached, recomputed);
        assert_eq!(cached, streaming);
    }

    #[test]
    fn streaming_prefill_has_explicit_per_target_numerical_error_priority() {
        let mut model = model(4, 1, 1, 1, 4);
        let weights = model.weights_mut();
        weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()
            .fill(0.0);
        weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()[0] = 2.0;
        weights
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()
            .fill(0.0);
        weights
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()[2] = f64::NAN;
        weights
            .tensor_mut("core.address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;

        // Full prefill validates every embedding before building the core, so
        // the later bad embedding wins. Streaming reaches target 1 first and
        // overflows its earlier source projection.
        assert_eq!(
            greedy_generate_cached(&model, &[0, 1, 2], 1, None).unwrap_err(),
            Error::Value("valid tokens must contain only finite values".into())
        );
        assert_eq!(
            generate_cached_streaming_prefill_with_sampling(
                &model,
                &[0, 1, 2],
                1,
                None,
                GenerationSampling::Greedy,
            )
            .unwrap_err(),
            Error::NonFinite("address projection".into())
        );
    }

    #[test]
    fn streaming_prefill_checks_early_head_overflow_when_final_logits_are_finite() {
        let mut model = model(2, 1, 1, 1, 3);
        let weights = model.weights_mut();
        weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()
            .copy_from_slice(&[f64::MAX, 0.0]);
        weights
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()
            .fill(0.0);
        weights.tensor_mut("core.output.weight").unwrap().data_mut()[0] = 0.0;
        weights
            .tensor_mut("lm_head.weight")
            .unwrap()
            .data_mut()
            .copy_from_slice(&[f64::MAX, 0.0]);
        weights
            .tensor_mut("lm_head.bias")
            .unwrap()
            .data_mut()
            .fill(0.0);

        let batch = TokenBatch::from_i64(vec![1, 2], vec![0, 1], None).unwrap();
        let forward = model.training_forward(&batch, true).unwrap();
        let hidden = forward.value("core.output").unwrap().data();
        let final_logits = super::project_head(model.weights(), &hidden[1..2]).unwrap();
        assert!(final_logits.iter().all(|value| value.is_finite()));
        let expected = Error::NonFinite("non-finite valid language-model logits".into());
        assert_eq!(forward.last_valid_logits().unwrap_err(), expected);

        // Position 0's f64::MAX hidden state overflows the first head row;
        // position 1 is finite. Streaming must still check the discarded
        // position-0 logits before proceeding to the final prompt row.
        assert_eq!(
            super::generate_cached_streaming_prefill_with_sampling(
                &model,
                &[0, 1],
                1,
                None,
                GenerationSampling::Greedy,
            )
            .unwrap_err(),
            expected
        );
    }

    #[test]
    fn final_generated_token_source_projection_is_deferred() {
        let mut model = model(4, 1, 1, 2, 4);
        let weights = model.weights_mut();
        weights
            .tensor_mut("lm_head.weight")
            .unwrap()
            .data_mut()
            .fill(0.0);
        weights
            .tensor_mut("lm_head.bias")
            .unwrap()
            .data_mut()
            .copy_from_slice(&[9.0, 0.0, 0.0, 0.0]);
        weights
            .tensor_mut("token_embedding.weight")
            .unwrap()
            .data_mut()[0] = 2.0;
        weights
            .tensor_mut("position_embedding.weight")
            .unwrap()
            .data_mut()[1] = 0.0;
        weights
            .tensor_mut("core.address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;

        // Token 0 would overflow the source address projection if the cache
        // eagerly projected a final output token that never becomes a source.
        assert_eq!(
            greedy_generate_cached(&model, &[1], 1, None).unwrap(),
            vec![1, 0]
        );
    }

    #[test]
    fn all_zero_endpoint_scores_keep_stable_flat_index_ties() {
        let mut model = model(5, 2, 2, 100, 6);
        for name in [
            "core.pair_left_address.weight",
            "core.pair_right_address.weight",
        ] {
            model
                .weights_mut()
                .tensor_mut(name)
                .unwrap()
                .data_mut()
                .fill(0.0);
        }
        let trace = greedy_generate_cached_trace(&model, &[1, 2, 3], 1, None).unwrap();
        let selection = &trace.steps[0].selection;
        // side=3, so cap is clamped to 9. For target index 2, only source pair
        // (0,1)/(1,0) is valid; every zero-score tie follows flat-index order.
        assert_eq!(selection.k, 9);
        assert_eq!(selection.indices[..9], [1, 3, 0, 2, 4, 5, 6, 7, 8]);
        assert_eq!(
            &selection.valid[..9],
            &[true, true, false, false, false, false, false, false, false]
        );
    }

    #[test]
    fn pair_query_error_precedes_left_role_projection_error() {
        let mut model = model(4, 1, 1, 1, 4);
        let weights = model.weights_mut();
        weights
            .tensor_mut("core.address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;
        weights
            .tensor_mut("core.pair_left_address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;
        weights
            .tensor_mut("core.pair_query_x.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;
        let mut sources = vec![
            crate::core::incremental::SourceRow::new(vec![0.25]),
            crate::core::incremental::SourceRow::new(vec![0.5]),
        ];
        let error =
            forward_last_target(model.config(), model.weights(), &[2.0], &mut sources).unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("pair query input projection".into())
        );
    }

    #[test]
    fn left_role_error_precedes_right_role_error() {
        let mut model = model(4, 1, 1, 1, 4);
        let weights = model.weights_mut();
        weights
            .tensor_mut("core.address.weight")
            .unwrap()
            .data_mut()[0] = 2.0;
        weights
            .tensor_mut("core.pair_left_address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;
        weights
            .tensor_mut("core.pair_right_address.weight")
            .unwrap()
            .data_mut()[0] = f64::MAX;
        let mut sources = vec![
            crate::core::incremental::SourceRow::new(vec![1.0]),
            crate::core::incremental::SourceRow::new(vec![1.0]),
        ];
        let error =
            forward_last_target(model.config(), model.weights(), &[0.1], &mut sources).unwrap_err();
        assert_eq!(
            error,
            Error::NonFinite("left-role address projection".into())
        );
    }
}
