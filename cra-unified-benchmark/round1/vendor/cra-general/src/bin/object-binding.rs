//! Pre-registered three-arm object/attribute sequence-binding experiment.
#[path = "object_binding/cra_arm.rs"]
mod cra_arm;
#[path = "object_binding/data.rs"]
mod data;
#[path = "object_binding/metrics.rs"]
mod metrics;

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use cra_general::optim::AdamWConfig;
use cra_general::train::Trainer;
use cra_general::transformer::{TrainableTransformer, TransformerConfig};
use data::{Dataset, Example, LOGITS_POSITION, SharedSchedule, Split, TARGET_POSITION, VOCAB_SIZE};
use serde_json::{Value, json};

const UPDATES: usize = 256;
const BATCH: usize = 8;
const LR: f64 = 0.001;

enum Model {
    Transformer(TrainableTransformer),
    Cra { trainer: Trainer, memory: bool },
}

impl Model {
    fn new(arm: &str, seed: u64) -> Result<Self, String> {
        match arm {
            "transformer" | "transformer2" => {
                let config = TransformerConfig {
                    vocab_size: VOCAB_SIZE,
                    max_seq_len: 12,
                    width: 16,
                    heads: 2,
                    ffn_width: 32,
                    layers: if arm == "transformer2" { 2 } else { 1 },
                };
                let adam =
                    AdamWConfig::new(0.9, 0.95, 1e-8, 0.0, 1.0).map_err(|e| e.to_string())?;
                Ok(Self::Transformer(
                    TrainableTransformer::new(config, seed, adam).map_err(|e| e.to_string())?,
                ))
            }
            "cra" | "cra-slots" => {
                let memory = arm == "cra-slots";
                Ok(Self::Cra {
                    trainer: cra_arm::build_trainer(seed, memory)?,
                    memory,
                })
            }
            _ => Err("arm must be transformer, transformer2, cra, or cra-slots".into()),
        }
    }
    fn count(&self) -> usize {
        match self {
            Self::Transformer(model) => model.parameter_count(),
            Self::Cra { trainer, .. } => cra_arm::parameter_count(trainer),
        }
    }
    fn save(&self, output: &std::path::Path) -> Result<Value, String> {
        match self {
            Self::Transformer(model) => {
                let path = output.join("transformer-parameters.json");
                save(
                    &path,
                    &json!({"schema":"object-binding-transformer-parameters-v1","step":model.step_count(),"parameters":model.parameters(),"optimizer_state_saved":false}),
                )?;
                Ok(
                    json!({"path":path,"contains_optimizer_state":false,"purpose":"parameter evidence; rerun from seed to reproduce optimizer trajectory"}),
                )
            }
            Self::Cra { trainer, .. } => {
                let path = output.join("cra-checkpoint.cra");
                trainer.save_checkpoint(&path).map_err(|e| e.to_string())?;
                Ok(
                    json!({"path":path,"contains_optimizer_state":true,"optimizer_step":trainer.step_count()}),
                )
            }
        }
    }
    fn train(&mut self, batch: &[Example]) -> Result<Value, String> {
        match self {
            Self::Transformer(model) => {
                let tokens: Vec<Vec<usize>> = batch
                    .iter()
                    .map(|e| e.tokens.iter().map(|v| *v as usize).collect())
                    .collect();
                let positions = vec![LOGITS_POSITION; batch.len()];
                let targets: Vec<usize> = batch
                    .iter()
                    .map(|e| e.tokens[TARGET_POSITION] as usize)
                    .collect();
                let report = model
                    .train_batch(&tokens, &positions, &targets, LR)
                    .map_err(|e| e.to_string())?;
                Ok(
                    json!({"step":report.step,"gradient_norm":report.grad_norm,"clipping_scale":report.clipping_scale,"batch_ce":report.mean_cross_entropy}),
                )
            }
            Self::Cra { trainer, memory } => {
                let episodes = cra_arm::training_batches(batch, *memory)?;
                let report = trainer
                    .train_masked_supervised_batch(&episodes, LR)
                    .map_err(|e| e.to_string())?;
                Ok(
                    json!({"step":report.step,"gradient_norm":report.grad_norm,"clipping_scale":report.clipping_scale}),
                )
            }
        }
    }
    fn predict(&self, ex: &Example) -> Result<Vec<f64>, String> {
        match self {
            Self::Transformer(model) => model
                .predict(
                    &ex.tokens[..TARGET_POSITION]
                        .iter()
                        .map(|v| *v as usize)
                        .collect::<Vec<_>>(),
                    LOGITS_POSITION,
                )
                .map_err(|e| e.to_string()),
            Self::Cra { trainer, memory } => cra_arm::predict(trainer, ex, *memory),
        }
    }
    fn jacobian(
        &self,
        ex: &Example,
        a: usize,
        b: usize,
    ) -> Result<BTreeMap<String, Vec<f64>>, String> {
        match self {
            Self::Transformer(model) => model
                .margin_jacobian(
                    &ex.tokens[..TARGET_POSITION]
                        .iter()
                        .map(|v| *v as usize)
                        .collect::<Vec<_>>(),
                    LOGITS_POSITION,
                    a,
                    b,
                )
                .map_err(|e| e.to_string()),
            Self::Cra { trainer, memory } => cra_arm::margin_jacobian(trainer, ex, *memory, a, b),
        }
    }
}

fn parse() -> Result<(String, u64, PathBuf, String), String> {
    let mut arm = None;
    let mut seed = None;
    let mut output = None;
    let mut task = "binding".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--arm" => arm = Some(value),
            "--seed" => seed = Some(value.parse::<u64>().map_err(|e| e.to_string())?),
            "--output" => output = Some(PathBuf::from(value)),
            "--task" if value == "binding" || value == "copy" => task = value,
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    let seed = seed.ok_or("missing --seed")?;
    if ![11, 23, 42].contains(&seed) {
        return Err("seed must match pre-registered 11, 23 or 42".into());
    }
    Ok((
        arm.ok_or("missing --arm")?,
        seed,
        output.ok_or("missing --output")?,
        task,
    ))
}

fn task_example(example: &Example, task: &str) -> Example {
    let mut result = example.clone();
    if task == "copy" {
        result.tokens[TARGET_POSITION] = result.tokens[2];
    }
    result
}

fn save(path: &std::path::Path, value: &Value) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.write_all(&serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let all_started = Instant::now();
    let (arm, seed, output, task) = parse()?;
    if output.exists() {
        return Err(format!("refusing to overwrite {}", output.display()));
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let dataset = Dataset::new();
    dataset.validate()?;
    let schedule = SharedSchedule::default();
    if schedule.batch_size != BATCH {
        return Err("pre-registered batch size mismatch".into());
    }
    let train_examples: Vec<Example> = dataset
        .examples(Split::Train)
        .iter()
        .map(|e| task_example(e, &task))
        .collect();
    let heldout_examples: Vec<Example> = dataset
        .examples(Split::Holdout)
        .iter()
        .map(|e| task_example(e, &task))
        .collect();
    let (first, second) = metrics::swapped_worlds(&train_examples, &heldout_examples)?;
    let first_target = first.tokens[TARGET_POSITION] as usize;
    let second_target = second.tokens[TARGET_POSITION] as usize;
    let mut model = Model::new(&arm, seed)?;
    let parameter_count = model.count();
    let jacobian_start = Instant::now();
    let initial_jac = metrics::jacobian_pair(
        &model.jacobian(first, first_target, second_target)?,
        &model.jacobian(second, first_target, second_target)?,
    )?;
    let initial_jacobian_seconds = jacobian_start.elapsed().as_secs_f64();
    let training_start = Instant::now();
    let mut curve = Vec::new();
    let mut schedule_fingerprint = 0xcbf29ce484222325u64;
    for step in 0..UPDATES {
        let batch: Vec<Example> = dataset
            .batch_for_update(step, schedule)
            .iter()
            .map(|e| task_example(e, &task))
            .collect();
        for example in &batch {
            for token in example.tokens {
                for byte in token.to_le_bytes() {
                    schedule_fingerprint =
                        (schedule_fingerprint ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
        }
        let outcome = model.train(&batch)?;
        if (step + 1) % 32 == 0 {
            eprintln!("arm={arm} seed={seed} update={}/{}", step + 1, UPDATES);
            curve.push(outcome);
        }
    }
    let training_seconds = training_start.elapsed().as_secs_f64();
    let eval_start = Instant::now();
    let train = metrics::evaluate(&train_examples, |e| model.predict(e))?;
    let holdout = metrics::evaluate(&heldout_examples, |e| model.predict(e))?;
    let seen_mapping_unseen_orders: Vec<Example> = dataset
        .order_generalization_examples()
        .iter()
        .filter(|example| example.split == Split::Train)
        .map(|e| task_example(e, &task))
        .collect();
    let seen_mapping_unseen_order =
        metrics::evaluate(&seen_mapping_unseen_orders, |e| model.predict(e))?;
    let unseen_orders: Vec<Example> = dataset
        .order_generalization_examples()
        .iter()
        .filter(|example| example.split == Split::Holdout)
        .map(|e| task_example(e, &task))
        .collect();
    let heldout_unseen_order = metrics::evaluate(&unseen_orders, |e| model.predict(e))?;
    let eval_seconds = eval_start.elapsed().as_secs_f64();
    let jacobian_start = Instant::now();
    let final_jac = metrics::jacobian_pair(
        &model.jacobian(first, first_target, second_target)?,
        &model.jacobian(second, first_target, second_target)?,
    )?;
    let final_jacobian_seconds = jacobian_start.elapsed().as_secs_f64();
    let saved_parameters = model.save(&output)?;
    let train_acc = train["full_vocabulary_top1"]
        .as_f64()
        .ok_or("missing train accuracy")?;
    let holdout_acc = holdout["full_vocabulary_top1"]
        .as_f64()
        .ok_or("missing heldout accuracy")?;
    let report = json!({
        "schema":"cra-object-attribute-binding-comparison-v1","status":"completed","arm":arm,"initialization_seed":seed,"task":task,
        "model_config":{"vocab":VOCAB_SIZE,"width":16,"context":12,"transformer_layers":if arm=="transformer" {Some(1)} else if arm=="transformer2" {Some(2)} else {None},"transformer_heads":if arm.starts_with("transformer") {Some(2)} else {None},"transformer_ffn":if arm.starts_with("transformer") {Some(32)} else {None},"transformer_block":if arm.starts_with("transformer") {Some("pre-LayerNorm causal self-attention, GELU FFN, untied token head")} else {None},"cra_slots":if !arm.starts_with("transformer") {Some(2)} else {None},"cra_pair_cap":if !arm.starts_with("transformer") {Some(2)} else {None},"cra_rounds":if !arm.starts_with("transformer") {Some(2)} else {None},"trainable_parameters":parameter_count},
        "training":{"updates":UPDATES,"batch_size":BATCH,"supervised_tokens":UPDATES*BATCH,"lr":LR,"beta1":0.9,"beta2":0.95,"epsilon":1e-8,"weight_decay":0.0,"clip":1.0,"schedule_seed":schedule.seed,"schedule_token_fnv64":format!("{schedule_fingerprint:016x}"),"single_target_full_vocabulary_ce":true,"curve":curve,"seconds":training_seconds},
        "dataset":{"train_mapping_parity":"odd","heldout_mapping_parity":"even","train_examples":dataset.examples(Split::Train).len(),"heldout_examples":dataset.examples(Split::Holdout).len(),"target_position":TARGET_POSITION,"logits_position":LOGITS_POSITION,"slot_arm_has_external_object_event_sidecar":arm=="cra-slots","memory_sidecar_prior":if arm=="cra-slots" {Some(cra_arm::MEMORY_SIDE_CAR_PRIOR)} else {None},"gold_token_is_in_training_tensor_but_masked_by_causality":true,"mapping_and_order_metadata_not_inputs":true},
        "evaluation":{"train":train,"heldout":holdout,"seen_mapping_unseen_order":seen_mapping_unseen_order,"heldout_unseen_order":heldout_unseen_order,"seconds":eval_seconds,"train_threshold":0.90,"heldout_threshold":0.80,"seed_passed":train_acc>=0.90&&holdout_acc>=0.80},
        "paired_jacobian":{"first_prefix":first.tokens[..TARGET_POSITION],"second_prefix":second.tokens[..TARGET_POSITION],"first_gold":first_target,"second_gold":second_target,"initial":initial_jac,"final":final_jac,"initial_seconds":initial_jacobian_seconds,"final_seconds":final_jacobian_seconds,"scope":"one swapped-value input pair; local parameterization-dependent diagnostic"},
        "saved_parameters":saved_parameters,
        "timing":{"process_internal_total_seconds":all_started.elapsed().as_secs_f64()},
        "limitations":["one small synthetic binding task", "equal updates and supervised tokens do not match parameter count, FLOPs or wall time", "slot sidecar provides externally parsed owner and event boundaries", "test mapping split is held out; same object/value vocabulary"]
    });
    save(&output.join("result.json"), &report)?;
    println!("{}", output.join("result.json").display());
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("object-binding: {error}");
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_control_changes_only_the_supervised_target_and_is_balanced() {
        let dataset = Dataset::new();
        for split in [Split::Train, Split::Holdout] {
            let mut counts = [0usize; 4];
            for original in dataset.examples(split) {
                let copy = task_example(original, "copy");
                assert_eq!(
                    &copy.tokens[..TARGET_POSITION],
                    &original.tokens[..TARGET_POSITION]
                );
                assert_eq!(copy.tokens[TARGET_POSITION], original.tokens[2]);
                counts[(copy.tokens[TARGET_POSITION] - data::VALUE_BASE) as usize] += 1;
            }
            assert_eq!(counts, [48; 4]);
        }
        let train: Vec<_> = dataset
            .examples(Split::Train)
            .iter()
            .map(|e| task_example(e, "copy"))
            .collect();
        let heldout: Vec<_> = dataset
            .examples(Split::Holdout)
            .iter()
            .map(|e| task_example(e, "copy"))
            .collect();
        assert!(metrics::swapped_worlds(&train, &heldout).is_ok());
    }

    #[test]
    fn all_three_arms_accept_the_identical_public_batch_and_update_once() {
        let dataset = Dataset::new();
        dataset.validate().unwrap();
        let batch = dataset.batch_for_update(0, SharedSchedule::default());
        assert_eq!(batch.len(), BATCH);
        for arm in ["transformer", "cra", "cra-slots"] {
            let mut model = Model::new(arm, 11).unwrap();
            let before = model.predict(&batch[0]).unwrap();
            let report = model.train(&batch).unwrap();
            let after = model.predict(&batch[0]).unwrap();
            assert_eq!(report["step"], 1, "{arm}");
            assert_eq!(before.len(), VOCAB_SIZE);
            assert!(after.iter().all(|value| value.is_finite()), "{arm}");
            assert_ne!(before, after, "{arm} did not change predictions");
        }
    }
}
