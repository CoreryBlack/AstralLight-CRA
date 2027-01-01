//! Small, fully Rust experiment driver for compositional cognitive actions.
//!
//! The model consumes a compact semantic-token transcript, then autoregressively
//! generates one typed action. Teacher trajectories may be used to construct
//! training documents only; the evaluation loop below never reads a teacher
//! action or a hidden scenario parameter.
//!
//! This is deliberately a CPU-sized synthetic probe. The vocabulary is kept at
//! 128 semantic tokens and the context is bounded. It is not a pretrained LM
//! benchmark or evidence of general language reasoning.

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use cra_general::cognitive_probe::{
    Action, ActionEvent, Candidate, CandidatePolicy, OperationId, ProbeBudget, Split, make_episode,
};
use cra_general::config::LmConfig;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::rng::fnv1a64;
use cra_general::train::{TrainConfig, Trainer};
use cra_general::weights::init_lm;

#[path = "cognitive_probe/codec.rs"]
mod codec;

const MODEL_WIDTH: usize = 8;
const MODEL_SLOTS: usize = 1;
const PAIR_CAP: usize = 1;
const DEFAULT_CONTEXT: usize = 384;
const DEFAULT_ACTION_TOKENS: usize = 16;
const MAX_ACTIONS: u32 = 15;
const MAX_PROBES: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum DecodeMode {
    Grammar,
    Unconstrained,
}

#[derive(Debug)]
struct GeneratedAction {
    token_ids: Vec<i64>,
    allowed_token_ids_per_step: Option<Vec<Vec<i64>>>,
    forced_token_steps: usize,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
struct RunConfig {
    seed: u64,
    train_episodes: usize,
    dev_episodes: usize,
    heldout_episodes: usize,
    epochs: usize,
    context: usize,
    width: usize,
    slots: usize,
    pairs: usize,
    learning_rate: f64,
    max_action_tokens: usize,
    decode: DecodeMode,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            train_episodes: 8,
            dev_episodes: 2,
            heldout_episodes: 3,
            epochs: 2,
            context: DEFAULT_CONTEXT,
            width: MODEL_WIDTH,
            slots: MODEL_SLOTS,
            pairs: PAIR_CAP,
            learning_rate: 0.01,
            max_action_tokens: DEFAULT_ACTION_TOKENS,
            decode: DecodeMode::Grammar,
        }
    }
}

impl RunConfig {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>, String> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                return Ok(None);
            }
            let value = || format!("{flag} requires a value");
            let raw = args.next().ok_or_else(value)?;
            match flag.as_str() {
                "--seed" => config.seed = raw.parse().map_err(|_| "invalid --seed")?,
                "--train-episodes" => {
                    config.train_episodes = raw.parse().map_err(|_| "invalid --train-episodes")?
                }
                "--dev-episodes" => {
                    config.dev_episodes = raw.parse().map_err(|_| "invalid --dev-episodes")?
                }
                "--heldout-episodes" => {
                    config.heldout_episodes =
                        raw.parse().map_err(|_| "invalid --heldout-episodes")?
                }
                "--epochs" => config.epochs = raw.parse().map_err(|_| "invalid --epochs")?,
                "--context" => config.context = raw.parse().map_err(|_| "invalid --context")?,
                "--width" => config.width = raw.parse().map_err(|_| "invalid --width")?,
                "--slots" => config.slots = raw.parse().map_err(|_| "invalid --slots")?,
                "--pairs" => config.pairs = raw.parse().map_err(|_| "invalid --pairs")?,
                "--lr" => config.learning_rate = raw.parse().map_err(|_| "invalid --lr")?,
                "--max-action-tokens" => {
                    config.max_action_tokens =
                        raw.parse().map_err(|_| "invalid --max-action-tokens")?
                }
                "--decode" => {
                    config.decode = match raw.as_str() {
                        "grammar" => DecodeMode::Grammar,
                        "unconstrained" => DecodeMode::Unconstrained,
                        _ => return Err("--decode must be grammar or unconstrained".into()),
                    }
                }
                _ => return Err(format!("unknown argument {flag}\n{}", usage())),
            }
        }
        if config.train_episodes == 0
            || config.train_episodes > 64
            || config.dev_episodes > 32
            || config.heldout_episodes > 32
            || config.epochs == 0
            || config.epochs > 8
            || config.context < 16
            || config.context > 512
            || config.width == 0
            || config.width > 32
            || config.slots == 0
            || config.slots > 8
            || config.pairs == 0
            || config.pairs > 8
            || !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.max_action_tokens == 0
            || config.max_action_tokens > 16
            || config.train_episodes.saturating_mul(config.epochs) > 256
        {
            return Err("invalid run bounds; use --help for the bounded CPU settings".into());
        }
        Ok(Some(config))
    }
}

fn usage() -> &'static str {
    "usage: cognitive-probe [--seed N] [--train-episodes N] [--dev-episodes N] [--heldout-episodes N] [--epochs N] [--context N] [--width N] [--slots N] [--pairs N] [--lr RATE] [--max-action-tokens N] [--decode grammar|unconstrained]\nRuns a bounded CPU synthetic experiment (<=256 updates, <=512 context, <=8 slots/pairs). The Rust CRA LM trains only on Train transcripts; Dev/HeldOut actions are autoregressively decoded and checked by the independent simulator. Grammar mode masks syntax only; unconstrained mode preserves raw greedy decoding."
}

fn initialize_model(
    seed: u64,
    width: usize,
    slots: usize,
    pairs: usize,
    context: usize,
) -> Result<GeneralCraLm, String> {
    let config = LmConfig::new(codec::VOCAB_SIZE, width, slots, pairs, context)
        .map_err(|error| error.to_string())?;
    let weights = init_lm(&config, seed);
    GeneralCraLm::new(config, weights).map_err(|error| error.to_string())
}

fn train_on_documents(
    mut trainer: Trainer,
    documents: &[Vec<i64>],
    epochs: usize,
    learning_rate: f64,
    max_context: usize,
) -> Result<(Trainer, Vec<f64>), String> {
    let mut losses = Vec::with_capacity(documents.len().saturating_mul(epochs));
    for _ in 0..epochs {
        for document in documents {
            let batch = token_batch(document, max_context)?;
            let report = trainer
                .train_step_low_memory(&batch, learning_rate)
                .map_err(|error| error.to_string())?;
            losses.push(report.loss);
        }
    }
    Ok((trainer, losses))
}

fn token_batch(ids: &[i64], max_context: usize) -> Result<TokenBatch, String> {
    if ids.len() < 2 || ids.len() > max_context {
        return Err(format!(
            "training document length {} must be in 2..={max_context}",
            ids.len()
        ));
    }
    if ids
        .iter()
        .any(|&id| id < 0 || id as usize >= codec::VOCAB_SIZE as usize)
    {
        return Err("semantic token ID is outside the model vocabulary".into());
    }
    TokenBatch::from_i64(vec![1, ids.len()], ids.to_vec(), None).map_err(|error| error.to_string())
}

fn generate_action_tokens(
    model: &GeneralCraLm,
    prompt: &[i64],
    max_action_tokens: usize,
    mode: DecodeMode,
) -> Result<GeneratedAction, String> {
    if prompt.is_empty() {
        return Err("the public observation prompt cannot be empty".into());
    }
    if prompt.len().saturating_add(max_action_tokens) > model.config().max_tokens {
        return Err(format!(
            "prompt plus action cap exceeds model context: {} + {} > {}",
            prompt.len(),
            max_action_tokens,
            model.config().max_tokens
        ));
    }
    match mode {
        DecodeMode::Unconstrained => {
            let generated = cra_general::lm::generation::greedy_generate_low_memory(
                model,
                prompt,
                max_action_tokens,
                Some(codec::ACTION_END),
            )
            .map_err(|error| error.to_string())?;
            let token_ids = generated[prompt.len()..].to_vec();
            let all_ids = (0..codec::VOCAB_SIZE as i64).collect::<Vec<_>>();
            Ok(GeneratedAction {
                allowed_token_ids_per_step: Some(vec![all_ids; token_ids.len()]),
                token_ids,
                forced_token_steps: 0,
            })
        }
        DecodeMode::Grammar => {
            let mut generated = Vec::new();
            let mut allowed_history = Vec::new();
            let mut forced_token_steps = 0usize;
            for _ in 0..max_action_tokens {
                let allowed = codec::allowed_next_tokens(&generated)?;
                if allowed.is_empty() {
                    return Err("action grammar ended before ACTION_END".into());
                }
                if allowed.len() == 1 {
                    forced_token_steps += 1;
                }
                let mut model_prefix = prompt.to_vec();
                model_prefix.extend(generated.iter().copied());
                let batch = token_batch(&model_prefix, model.config().max_tokens)?;
                let forward = model
                    .forward_low_memory(&batch)
                    .map_err(|error| error.to_string())?;
                let logits = forward.logits();
                if logits.shape() != [1, model_prefix.len(), codec::VOCAB_SIZE] {
                    return Err(format!("unexpected logits shape: {:?}", logits.shape()));
                }
                let row_start = logits
                    .data()
                    .len()
                    .checked_sub(codec::VOCAB_SIZE)
                    .ok_or("model returned an empty logits row")?;
                let row = &logits.data()[row_start..];
                let selected = allowed
                    .iter()
                    .copied()
                    .filter_map(|token| {
                        row.get(token as usize)
                            .copied()
                            .filter(|score| score.is_finite())
                            .map(|score| (token, score))
                    })
                    .max_by(|left, right| {
                        left.1
                            .total_cmp(&right.1)
                            .then_with(|| right.0.cmp(&left.0))
                    })
                    .map(|(token, _)| token)
                    .ok_or("all grammar-allowed model logits were non-finite")?;
                allowed_history.push(allowed);
                generated.push(selected);
                if selected == codec::ACTION_END {
                    return Ok(GeneratedAction {
                        token_ids: generated,
                        allowed_token_ids_per_step: Some(allowed_history),
                        forced_token_steps,
                    });
                }
            }
            Ok(GeneratedAction {
                token_ids: generated,
                allowed_token_ids_per_step: Some(allowed_history),
                forced_token_steps,
            })
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("cognitive-probe: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let Some(config) = RunConfig::parse(env::args().skip(1))? else {
        println!("{}", usage());
        return Ok(());
    };

    let started = Instant::now();
    let training_started = Instant::now();
    let budget = ProbeBudget {
        max_actions: MAX_ACTIONS,
        max_probes: MAX_PROBES,
        action_cost: 0.01,
        probe_cost: 0.1,
    };
    let mut train_documents = Vec::with_capacity(config.train_episodes);
    let train_seed = config.seed ^ 0x5452_4149_4e00_0000;
    for index in 0..config.train_episodes {
        let document = build_teacher_document(train_seed, index, budget)?;
        if document.len() > config.context {
            return Err(format!(
                "training transcript {index} has {} tokens, exceeding context {}; refusing to truncate",
                document.len(),
                config.context
            ));
        }
        train_documents.push(document);
    }
    let data_fingerprint = fingerprint_documents(&train_documents);
    let model_seed = config.seed ^ 0x4d4f_4445_4c00_0000;
    let model = initialize_model(
        model_seed,
        config.width,
        config.slots,
        config.pairs,
        config.context,
    )?;
    let trainer = Trainer::new(
        model,
        TrainConfig {
            lr: config.learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )
    .map_err(|error| error.to_string())?;
    let (trainer, train_losses) = train_on_documents(
        trainer,
        &train_documents,
        config.epochs,
        config.learning_rate,
        config.context,
    )?;
    let model_fingerprint = fingerprint_model(trainer.model());
    let config_fingerprint = fingerprint_config(&config, budget);
    let training_pipeline_seconds = training_started.elapsed().as_secs_f64();

    let evaluation_started = Instant::now();
    let mut dev = Vec::with_capacity(config.dev_episodes);
    let dev_seed = config.seed ^ 0x4445_5600_0000_0000;
    for index in 0..config.dev_episodes {
        dev.push(run_model_episode(
            trainer.model(),
            Split::Dev,
            dev_seed,
            index,
            budget,
            config.max_action_tokens,
            config.decode,
        )?);
    }
    let mut heldout = Vec::with_capacity(config.heldout_episodes);
    let heldout_seed = config.seed ^ 0x4845_4c44_4f55_5400;
    for index in 0..config.heldout_episodes {
        heldout.push(run_model_episode(
            trainer.model(),
            Split::HeldOut,
            heldout_seed,
            index,
            budget,
            config.max_action_tokens,
            config.decode,
        )?);
    }
    let evaluation_pipeline_seconds = evaluation_started.elapsed().as_secs_f64();

    let report = serde_json::json!({
        "schema": "cra-general-cognitive-probe-v1",
        "claim_scope": "bounded synthetic strategy-composition policy learning; not evidence of human-like or general language reasoning",
        "action_source": "trained GeneralCraLm autoregressive token generation; evaluation has no teacher or oracle candidate injection",
        "training": {
            "split": "train_only",
            "teacher_scope": "deterministic fixed-DSL action labels for training CE only; selection uses only public probe receipts in the transcript",
            "teacher_uses_final_evaluator": false,
            "teacher_recipe": {
                "proposal_count": 7,
                "candidate_templates": [
                    {"id":"c0", "policy":"single(a)"},
                    {"id":"c1", "policy":"single(b)"},
                    {"id":"c2", "policy":"single(c); left unprobed and reused as a parent"},
                    {"id":"c3", "policy":"by_scale(midpoint, a, b)", "parents":["c0","c1"]},
                    {"id":"c4", "policy":"sequence(a -> b)", "parents":["c0","c1"]},
                    {"id":"c5", "policy":"sequence(b -> a)", "parents":["c1","c0"]},
                    {"id":"c6", "policy":"by_scale_sequence(midpoint, single=c, sequence=a -> b, sequence_below=true)", "parents":["c2","c0","c1"]}
                ],
                "fixed_probe_layout": "c3/c4/c5/c6 are probed at the public scale-domain minimum; c6 is then probed again at the midpoint",
                "selection_rule": "rank c3/c4/c5/c6 receipts at the common minimum by the exact same 32-bin metric token shown to the model; ties use lexicographic candidate ID; reject the highest-ranked-cost item and accept the lowest; no hidden final score or raw unobserved precision is used",
                "limitation": "this fixed recipe tests imitation of a small DSL trajectory and a staged component; it does not test novel candidate discovery or efficient autonomous exploration"
            },
            "episodes": config.train_episodes,
            "epochs": config.epochs,
            "optimizer_updates": train_losses.len(),
            "first_update_batch_loss": train_losses.first().copied(),
            "last_update_batch_loss": train_losses.last().copied(),
            "loss_note": "these values are the first and last update minibatch losses, not before/after evaluation of one fixed batch and not evidence of generalization",
            "data_fingerprint_fnv1a64": data_fingerprint,
            "max_transcript_tokens": train_documents.iter().map(Vec::len).max().unwrap_or(0),
        },
        "model": {
            "implementation": "Rust cra-general GeneralCraLm",
            "weights_origin": "deterministic random initialization; trained in-memory with Rust Trainer/AdamW",
            "checkpoint_identity": "not_saved; see initialization seed and post-training weights fingerprint",
            "initialization_seed": model_seed,
            "post_training_weights_fingerprint_fnv1a64": model_fingerprint,
            "vocabulary_size": codec::VOCAB_SIZE,
            "token_codec": "cognitive-probe semantic token schema v1 (128 tokens; exact u8 scales via two nibbles; measurements log-quantized to 32 bins)",
            "measurement_quantization": {
                "scheme": "32 log-spaced buckets; small objective gaps can map to the same observation token and become indistinguishable to the model",
                "known_collision_example": {"costs":[1.0,1.1],"same_token":true},
                "known_separated_example": {"costs":[1.0,4.0],"same_token":false},
                "small_gap_collision_tested": true,
                "larger_gap_separation_tested": true,
            },
            "width": config.width,
            "slots": config.slots,
            "pair_cap": config.pairs,
            "context": config.context,
            "max_generated_action_tokens": config.max_action_tokens,
            "decode_mode": config.decode,
            "grammar_mask_scope": "syntax only; allowed token IDs depend only on emitted action prefix and fixed codec schema, never environment state",
            "device": "cpu",
        },
        "budget": budget,
        "run_config": config,
        "config_fingerprint_fnv1a64": config_fingerprint,
        "evaluation": {
            "dev_action_source": "model_greedy_autoregressive",
            "heldout_action_source": "model_greedy_autoregressive",
            "teacher_targets_loaded": false,
            "full_evaluator_feedback_in_prompt": false,
            "dev": dev,
            "heldout": heldout,
            "dev_aggregate": aggregate_episodes(&dev),
            "heldout_aggregate": aggregate_episodes(&heldout),
        },
        "evaluation_limits": {
            "smoke_seed_count": 1,
            "multiple_seed_robustness_tested": false,
            "independent_scale_holdout_tested": false,
            "failure_accounting_scope": "ordinary model parse-invalid actions, simulator-invalid actions, action/probe budget failures, Stop, and context exhaustion receive finite per-episode penalties and remain in all-assigned means; model forward errors, trainer errors, and internal runner errors abort the CLI before a report and are not included in episode denominators",
        },
        "cost_scope": "Environment end_to_end_objective includes simulator policy cost plus action/probe interaction cost; it excludes LM inference FLOPs, generated-token latency, memory traffic, device energy, and training cost.",
        "runtime": {
            "training_pipeline_seconds": training_pipeline_seconds,
            "evaluation_pipeline_seconds": evaluation_pipeline_seconds,
            "whole_process_seconds": started.elapsed().as_secs_f64(),
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?
    );
    Ok(())
}

fn build_teacher_document(
    seed: u64,
    index: usize,
    budget: ProbeBudget,
) -> Result<Vec<i64>, String> {
    let mut episode =
        make_episode(Split::Train, seed, index, budget).map_err(|error| error.to_string())?;
    let initial_observation = episode.observe().clone();
    let domain = initial_observation.legal_operations.scale_domain;
    let middle = domain.min + (domain.max - domain.min) / 2;
    let threshold = middle.clamp(domain.min, domain.max - 1);

    let mut transcript = vec![codec::BOS];
    transcript.extend(codec::encode_observation(&initial_observation)?);
    transcript.push(codec::ACTION_PROMPT);
    let mut feedback_count = 0usize;
    let actions = vec![
        Action::Propose {
            candidate: Candidate {
                id: "c0".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::A,
                },
                parents: vec![],
            },
        },
        Action::Propose {
            candidate: Candidate {
                id: "c1".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::B,
                },
                parents: vec![],
            },
        },
        Action::Propose {
            candidate: Candidate {
                id: "c2".into(),
                policy: CandidatePolicy::Single {
                    operation: OperationId::C,
                },
                parents: vec![],
            },
        },
        Action::Propose {
            candidate: Candidate {
                id: "c3".into(),
                policy: CandidatePolicy::ByScale {
                    threshold,
                    below: OperationId::A,
                    at_or_above: OperationId::B,
                },
                parents: vec!["c0".into(), "c1".into()],
            },
        },
        Action::Probe {
            candidate_id: "c3".into(),
            scale: domain.min,
        },
        Action::Propose {
            candidate: Candidate {
                id: "c4".into(),
                policy: CandidatePolicy::Sequence {
                    first: OperationId::A,
                    second: OperationId::B,
                },
                parents: vec!["c0".into(), "c1".into()],
            },
        },
        Action::Probe {
            candidate_id: "c4".into(),
            scale: domain.min,
        },
        Action::Propose {
            candidate: Candidate {
                id: "c5".into(),
                policy: CandidatePolicy::Sequence {
                    first: OperationId::B,
                    second: OperationId::A,
                },
                parents: vec!["c1".into(), "c0".into()],
            },
        },
        Action::Probe {
            candidate_id: "c5".into(),
            scale: domain.min,
        },
        Action::Propose {
            candidate: Candidate {
                id: "c6".into(),
                policy: CandidatePolicy::ByScaleSequence {
                    threshold,
                    single: OperationId::C,
                    first: OperationId::A,
                    second: OperationId::B,
                    sequence_below: true,
                },
                parents: vec!["c2".into(), "c0".into(), "c1".into()],
            },
        },
        Action::Probe {
            candidate_id: "c6".into(),
            scale: domain.min,
        },
        Action::Probe {
            candidate_id: "c6".into(),
            scale: middle,
        },
    ];

    for action in actions {
        append_teacher_action(&mut episode, &mut transcript, &mut feedback_count, action)?;
        if !episode.is_terminal() {
            transcript.push(codec::ACTION_PROMPT);
        }
    }

    // The training-only selector chooses among candidates using only the
    // simulator receipts already visible to the model in this transcript.
    // It never calls `evaluate_final` and does not require each fragment to
    // have a positive score before composing or retaining it.
    let feedback = &episode.observe().probe_feedback;
    let mut ranked = ["c3", "c4", "c5", "c6"]
        .into_iter()
        .filter_map(|id| {
            feedback
                .iter()
                .find(|receipt| receipt.candidate_id == id && receipt.scale == domain.min)
                .map(|receipt| (id, codec::metric_token(receipt.objective_cost)))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(right.0)));
    if ranked.len() != 4 {
        return Err("training teacher produced incomplete common-scale probe receipts".into());
    }
    let best = ranked[0].0;
    let worst = ranked[ranked.len() - 1].0;
    if worst != best {
        append_teacher_action(
            &mut episode,
            &mut transcript,
            &mut feedback_count,
            Action::Reject {
                candidate_id: worst.into(),
            },
        )?;
        transcript.push(codec::ACTION_PROMPT);
    }
    append_teacher_action(
        &mut episode,
        &mut transcript,
        &mut feedback_count,
        Action::Accept {
            candidate_id: best.into(),
        },
    )?;
    transcript.push(codec::ACTION_PROMPT);
    append_teacher_action(
        &mut episode,
        &mut transcript,
        &mut feedback_count,
        Action::Finalize {
            candidate_id: best.into(),
        },
    )?;
    if !episode.is_terminal() {
        return Err("training teacher failed to terminate its episode".into());
    }
    Ok(transcript)
}

fn append_teacher_action(
    episode: &mut cra_general::cognitive_probe::Episode,
    transcript: &mut Vec<i64>,
    feedback_count: &mut usize,
    action: Action,
) -> Result<(), String> {
    transcript.extend(codec::encode_action(&action)?);
    let outcome = episode.step(action);
    if matches!(
        outcome.event,
        ActionEvent::Invalid { .. } | ActionEvent::Duplicate { .. }
    ) {
        return Err(format!(
            "training-only teacher emitted an invalid action: {:?}",
            outcome.event
        ));
    }
    transcript.extend(
        codec::encode_step_outcome(&outcome, *feedback_count).map_err(|error| error.to_string())?,
    );
    *feedback_count = outcome.observation.probe_feedback.len();
    Ok(())
}

fn run_model_episode(
    model: &GeneralCraLm,
    split: Split,
    seed: u64,
    index: usize,
    budget: ProbeBudget,
    max_action_tokens: usize,
    decode_mode: DecodeMode,
) -> Result<serde_json::Value, String> {
    let episode_started = Instant::now();
    let mut episode =
        make_episode(split, seed, index, budget).map_err(|error| error.to_string())?;
    let public_start = episode.observe().clone();
    let mut transcript = vec![codec::BOS];
    transcript.extend(codec::encode_observation(episode.observe())?);
    transcript.push(codec::ACTION_PROMPT);
    let mut feedback_count = 0usize;
    let mut raw_trace = Vec::new();
    let mut context_exhausted = false;
    let mut finalized = false;
    let mut lm_generation_seconds = 0.0f64;
    let mut generated_token_count = 0usize;
    let mut forced_token_steps_total = 0usize;

    for _ in 0..budget.max_actions {
        if episode.is_terminal() {
            break;
        }
        if transcript.len().saturating_add(max_action_tokens) > model.config().max_tokens {
            context_exhausted = true;
            break;
        }
        let public_observation_before_action = episode.observe().clone();
        let input_context_token_count = transcript.len();
        let input_context_token_hash_fnv1a64 = fingerprint_token_ids(&transcript);
        let generation_started = Instant::now();
        let generated = generate_action_tokens(model, &transcript, max_action_tokens, decode_mode)?;
        let generation_seconds = generation_started.elapsed().as_secs_f64();
        lm_generation_seconds += generation_seconds;
        let raw_ids = generated.token_ids;
        generated_token_count += raw_ids.len();
        forced_token_steps_total += generated.forced_token_steps;
        let parsed = codec::decode_action(&raw_ids);
        let (action_json, outcome) = match parsed {
            Ok(action) => {
                let action_json =
                    serde_json::to_value(&action).map_err(|error| error.to_string())?;
                let outcome = episode.step(action);
                (Some(action_json), outcome)
            }
            Err(_) => {
                let raw = format!("token_ids={raw_ids:?}");
                (None, episode.step_invalid(&raw))
            }
        };
        // Store exactly the IDs emitted by the model. We do not repair,
        // normalize, fill defaults, or replace an invalid output with a teacher
        // action. The environment acknowledgement and returned probe receipt
        // become the next causal context.
        transcript.extend(raw_ids.iter().copied());
        transcript.extend(
            codec::encode_step_outcome(&outcome, feedback_count)
                .map_err(|error| error.to_string())?,
        );
        feedback_count = outcome.observation.probe_feedback.len();
        let raw_token_names = codec::debug_action_tokens(&raw_ids);
        let event = outcome.event.clone();
        raw_trace.push(serde_json::json!({
            "raw_token_ids": raw_ids,
            "raw_token_names": raw_token_names,
            "decode_mode": decode_mode,
            "public_observation_before_action": public_observation_before_action,
            "input_context_token_count": input_context_token_count,
            "input_context_token_hash_fnv1a64": input_context_token_hash_fnv1a64,
            "allowed_token_ids_per_step": generated.allowed_token_ids_per_step,
            "forced_token_steps": generated.forced_token_steps,
            "generation_seconds": generation_seconds,
            "parsed_action": action_json,
            "event": event,
            "terminal": outcome.terminal,
            "public_budget_after_action": outcome.observation.budget,
        }));
        if matches!(event, ActionEvent::Finalized { .. }) {
            finalized = true;
        }
        if !episode.is_terminal() {
            transcript.push(codec::ACTION_PROMPT);
        }
    }

    if context_exhausted && !episode.is_terminal() {
        episode.abort();
    }
    if !episode.is_terminal() {
        episode.abort();
    }
    let evaluation = serde_json::to_value(
        episode
            .evaluate_final()
            .map_err(|error| format!("terminal episode lacks failure evaluation: {error}"))?,
    )
    .map_err(|error| error.to_string())?;
    let final_budget = episode.observe().budget;
    Ok(serde_json::json!({
        "split": split,
        "index": index,
        "seed": seed,
        "initial_public_observation": public_start,
        "trace": raw_trace,
        "context_tokens": transcript.len(),
        "context_exhausted_without_truncation": context_exhausted,
        "finalized_by_model": finalized,
        "final_public_budget": final_budget,
        "action_decisions": raw_trace.len(),
        "autoregressive_forward_calls": generated_token_count,
        "generated_token_count": generated_token_count,
        "forced_token_steps_total": forced_token_steps_total,
        "lm_generation_seconds": lm_generation_seconds,
        "runtime_seconds": episode_started.elapsed().as_secs_f64(),
        "evaluation": evaluation,
    }))
}

fn fingerprint_documents(documents: &[Vec<i64>]) -> String {
    let canonical = documents
        .iter()
        .map(|document| {
            document
                .iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<Vec<_>>()
        .join(";");
    format!("{:016x}", fnv1a64(&canonical))
}

fn fingerprint_token_ids(tokens: &[i64]) -> String {
    let canonical = tokens
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("{:016x}", fnv1a64(&canonical))
}

fn aggregate_episodes(episodes: &[serde_json::Value]) -> serde_json::Value {
    let mut completed = 0usize;
    let mut invalid_actions = 0u64;
    let mut duplicate_actions = 0u64;
    let mut actions_used = 0u64;
    let mut probes_used = 0u64;
    let mut successful_probes = 0u64;
    let mut context_exhausted = 0usize;
    let mut finalized = 0usize;
    let mut failure_counts = std::collections::BTreeMap::<String, usize>::new();
    let mut successful_regret_sum = 0.0f64;
    let mut successful_cost_sum = 0.0f64;
    let mut all_regret_sum = 0.0f64;
    let mut all_end_to_end_sum = 0.0f64;
    let mut action_decisions = 0u64;
    let mut autoregressive_forward_calls = 0u64;
    let mut generated_tokens = 0u64;
    let mut forced_tokens = 0u64;
    let mut lm_generation_seconds = 0.0f64;
    let mut runtime_seconds = 0.0f64;

    for episode in episodes {
        finalized += usize::from(
            episode
                .get("finalized_by_model")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        );
        context_exhausted += usize::from(
            episode
                .get("context_exhausted_without_truncation")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        );
        action_decisions += episode
            .get("action_decisions")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        autoregressive_forward_calls += episode
            .get("autoregressive_forward_calls")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        generated_tokens += episode
            .get("generated_token_count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        forced_tokens += episode
            .get("forced_token_steps_total")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        lm_generation_seconds += episode
            .get("lm_generation_seconds")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        runtime_seconds += episode
            .get("runtime_seconds")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let evaluation = episode.get("evaluation").expect(
            "every assigned episode must have an evaluation or explicit harness failure evaluation",
        );
        let failure = evaluation
            .get("failure")
            .unwrap_or(&serde_json::Value::Null);
        if failure.is_null() {
            completed += 1;
            successful_regret_sum += evaluation
                .get("oracle_regret")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            successful_cost_sum += evaluation
                .get("end_to_end_objective")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
        } else {
            let label = failure.as_str().unwrap_or("unknown").to_owned();
            *failure_counts.entry(label).or_default() += 1;
        }
        all_regret_sum += evaluation
            .get("oracle_regret")
            .and_then(serde_json::Value::as_f64)
            .expect("failure and completion evaluations both carry finite oracle regret");
        all_end_to_end_sum += evaluation
            .get("end_to_end_objective")
            .and_then(serde_json::Value::as_f64)
            .expect("failure and completion evaluations both carry finite objective");
        for (field, total) in [
            ("invalid_actions", &mut invalid_actions),
            ("duplicate_actions", &mut duplicate_actions),
            ("actions_used", &mut actions_used),
            ("probes_used", &mut probes_used),
            ("successful_probes", &mut successful_probes),
        ] {
            *total += evaluation
                .get(field)
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
        }
    }
    serde_json::json!({
        "assigned_episodes": episodes.len(),
        "completed_episodes": completed,
        "failed_episodes": episodes.len().saturating_sub(completed),
        "failure_counts": failure_counts,
        "finalized_by_model": finalized,
        "context_exhausted": context_exhausted,
        "actions_used_total": actions_used,
        "probes_used_total": probes_used,
        "successful_probes_total": successful_probes,
        "invalid_actions_total": invalid_actions,
        "duplicate_actions_total": duplicate_actions,
        "action_decisions_total": action_decisions,
        "autoregressive_forward_calls_total": autoregressive_forward_calls,
        "generated_tokens_total": generated_tokens,
        "forced_token_steps_total": forced_tokens,
        "lm_generation_seconds_total": lm_generation_seconds,
        "episode_runtime_seconds_total": runtime_seconds,
        "mean_oracle_regret_all_assigned_including_failure_penalties": if episodes.is_empty() { None } else { Some(all_regret_sum / episodes.len() as f64) },
        "mean_end_to_end_objective_all_assigned_including_failure_penalties": if episodes.is_empty() { None } else { Some(all_end_to_end_sum / episodes.len() as f64) },
        "all_assigned_mean_denominator": episodes.len(),
        "mean_oracle_regret_completed_only": if completed > 0 { Some(successful_regret_sum / completed as f64) } else { None },
        "mean_end_to_end_objective_completed_only": if completed > 0 { Some(successful_cost_sum / completed as f64) } else { None },
    })
}

fn fingerprint_model(model: &GeneralCraLm) -> String {
    let mut canonical = String::new();
    for (name, tensor) in model.weights().iter() {
        canonical.push_str(name);
        canonical.push(':');
        for value in tensor.data() {
            canonical.push_str(&format!("{:016x}", value.to_bits()));
        }
        canonical.push(';');
    }
    format!("{:016x}", fnv1a64(&canonical))
}

fn fingerprint_config(config: &RunConfig, budget: ProbeBudget) -> String {
    let canonical = serde_json::json!({ "config": config, "budget": budget }).to_string();
    format!("{:016x}", fnv1a64(&canonical))
}

#[cfg(test)]
mod tests {
    use super::codec::ACTION_END;
    use super::{DEFAULT_CONTEXT, RunConfig, initialize_model, token_batch};
    use cra_general::train::{TrainConfig, Trainer};

    #[test]
    fn run_config_rejects_unbounded_or_zero_work() {
        assert_eq!(RunConfig::default().heldout_episodes, 3);
        assert!(RunConfig::parse(["--epochs".into(), "0".into()]).is_err());
        assert!(RunConfig::parse(["--context".into(), "513".into()]).is_err());
        assert!(RunConfig::parse(["--unknown".into(), "1".into()]).is_err());
        assert!(RunConfig::parse(["--help".into()]).unwrap().is_none());
        assert!(
            RunConfig::parse(["--decode".into(), "grammar".into()])
                .unwrap()
                .is_some()
        );
        assert!(RunConfig::parse(["--decode".into(), "bad".into()]).is_err());
        assert!(RunConfig::parse(["--slots".into(), "0".into()]).is_err());
        assert!(RunConfig::parse(["--slots".into(), "9".into()]).is_err());
        assert!(RunConfig::parse(["--pairs".into(), "0".into()]).is_err());
        assert!(RunConfig::parse(["--pairs".into(), "9".into()]).is_err());
        let multi = RunConfig::parse(["--slots".into(), "3".into(), "--pairs".into(), "2".into()])
            .unwrap()
            .unwrap();
        assert_eq!((multi.slots, multi.pairs), (3, 2));
    }

    #[test]
    fn semantic_token_batches_are_bounded_and_in_vocabulary() {
        assert_eq!(
            token_batch(&[1, ACTION_END], DEFAULT_CONTEXT)
                .unwrap()
                .shape(),
            [1, 2]
        );
        assert!(token_batch(&[1], DEFAULT_CONTEXT).is_err());
        assert!(token_batch(&[1, 128], DEFAULT_CONTEXT).is_err());
    }

    #[test]
    fn current_rust_lm_can_take_one_small_cpu_training_step() {
        let model = initialize_model(7, 4, 1, 1, 32).unwrap();
        let trainer = Trainer::new(
            model,
            TrainConfig {
                lr: 0.01,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let (trainer, losses) =
            super::train_on_documents(trainer, &[vec![1, 2, 3, 4, ACTION_END]], 1, 0.01, 32)
                .unwrap();
        assert_eq!(losses.len(), 1);
        let multi_model = initialize_model(7, 4, 3, 2, 32).unwrap();
        assert_eq!(multi_model.config().slots, 3);
        assert_eq!(multi_model.config().pair_cap, 2);
        let output =
            super::generate_action_tokens(trainer.model(), &[1, 2], 16, super::DecodeMode::Grammar)
                .unwrap();
        assert!(!output.token_ids.is_empty());
        assert!(output.token_ids.iter().all(|&id| (0..128).contains(&id)));
        assert!(super::codec::decode_action(&output.token_ids).is_ok());
        let allowed = output.allowed_token_ids_per_step.unwrap();
        assert_eq!(allowed.len(), output.token_ids.len());
        for (token, choices) in output.token_ids.iter().zip(allowed) {
            assert!(choices.contains(token));
        }
    }

    #[test]
    fn training_teacher_trace_fits_default_context_and_stays_within_budgets() {
        let document = super::build_teacher_document(
            11,
            0,
            cra_general::cognitive_probe::ProbeBudget {
                max_actions: super::MAX_ACTIONS,
                max_probes: super::MAX_PROBES,
                action_cost: 0.01,
                probe_cost: 0.1,
            },
        )
        .unwrap();
        assert!(
            document.len() <= super::DEFAULT_CONTEXT,
            "{} tokens",
            document.len()
        );
        assert!(
            super::MAX_ACTIONS <= 15,
            "count token is unique only through 15"
        );
    }

    #[test]
    fn count_codec_covers_configured_action_budget_without_saturation() {
        let encoded = (0..=super::MAX_ACTIONS)
            .map(super::codec::count_token)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(encoded.len(), super::MAX_ACTIONS as usize + 1);
        assert!(super::MAX_ACTIONS <= 15);
    }

    #[test]
    fn aggregate_keeps_failed_episodes_in_means_and_denominator() {
        let episodes = vec![
            serde_json::json!({
                "finalized_by_model": true,
                "context_exhausted_without_truncation": false,
                "action_decisions": 2,
                "autoregressive_forward_calls": 4,
                "generated_token_count": 4,
                "forced_token_steps_total": 1,
                "lm_generation_seconds": 0.2,
                "runtime_seconds": 0.3,
                "evaluation": {
                    "failure": null,
                    "oracle_regret": 2.0,
                    "end_to_end_objective": 5.0,
                    "invalid_actions": 0,
                    "duplicate_actions": 0,
                    "actions_used": 3,
                    "probes_used": 1,
                    "successful_probes": 1
                }
            }),
            serde_json::json!({
                "finalized_by_model": false,
                "context_exhausted_without_truncation": true,
                "action_decisions": 1,
                "autoregressive_forward_calls": 16,
                "generated_token_count": 16,
                "forced_token_steps_total": 0,
                "lm_generation_seconds": 0.4,
                "runtime_seconds": 0.5,
                "evaluation": {
                    "failure": "context_exhausted",
                    "oracle_regret": 1_000_000.0,
                    "end_to_end_objective": 1_000_000.0,
                    "invalid_actions": 1,
                    "duplicate_actions": 0,
                    "actions_used": 1,
                    "probes_used": 0,
                    "successful_probes": 0
                }
            }),
        ];
        let summary = super::aggregate_episodes(&episodes);
        assert_eq!(summary["all_assigned_mean_denominator"], 2);
        assert_eq!(summary["completed_episodes"], 1);
        assert_eq!(
            summary["mean_oracle_regret_all_assigned_including_failure_penalties"],
            500_001.0
        );
        assert_eq!(
            summary["mean_end_to_end_objective_all_assigned_including_failure_penalties"],
            500_002.5
        );
        assert_eq!(summary["action_decisions_total"], 3);
        assert_eq!(summary["autoregressive_forward_calls_total"], 20);
        assert_eq!(summary["generated_tokens_total"], 20);
    }
}
