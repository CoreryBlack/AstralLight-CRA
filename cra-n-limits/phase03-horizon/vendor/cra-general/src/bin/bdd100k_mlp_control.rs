//! Small from-scratch Rust MLP control for the generic CRA BDD100K diagnosis.
//!
//! The loader and pixel preprocessing are deliberately reused from the CRA
//! runner so the MLP sees the exact same selected examples and continuous
//! features. The MLP is a diagnostic comparator, not a CRA variant.

#[path = "bdd100k_weather.rs"]
#[allow(dead_code)]
mod bdd_shared;

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::optim::{AdamW, AdamWConfig, Parameter};
use cra_general::rng::SplitMix64;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const INPUTS: usize = 16 * 48;
const HIDDEN: usize = 10;
const CLASSES: usize = 6;
const LABELS: [&str; CLASSES] = [
    "rainy",
    "snowy",
    "foggy",
    "clear",
    "overcast",
    "partly_cloudy",
];
const LEARNING_RATE: f64 = 0.001;
const BATCH_SIZE: usize = 8;
const EPOCHS: usize = 200;
const EVAL_EVERY: usize = 20;
const TRAIN_LIMIT: usize = 96;
const DEV_LIMIT: usize = 120;
const PREPROCESSING: &str = "flatten the 16 CRA continuous patch rows, taking feature columns 1..49; exact CRA 16x16 area-resized RGB values scaled by 1/sqrt(48); BOS, query, and target fields excluded";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sampling {
    Balanced,
    Natural,
}

impl Sampling {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value {
            "balanced" => Ok(Self::Balanced),
            "natural" => Ok(Self::Natural),
            _ => Err(invalid("sampling must be balanced or natural")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced_controlled",
            Self::Natural => "natural_manifest_distribution",
        }
    }
}

#[derive(Debug)]
struct Args {
    train_manifest: PathBuf,
    dev_manifest: PathBuf,
    image_root: PathBuf,
    seed: u64,
    sampling: Sampling,
    train_limit: usize,
    dev_limit: usize,
    epochs: usize,
    eval_every: usize,
    checkpoint_in: Option<PathBuf>,
    checkpoint_out: Option<PathBuf>,
    report_out: Option<PathBuf>,
    export_features: Option<PathBuf>,
    export_only: bool,
    evaluate_only: bool,
}

#[derive(Debug, Clone)]
struct Example {
    sample_id: String,
    label: usize,
    features: Vec<f64>,
}

#[derive(Debug)]
struct Mlp {
    optimizer: AdamW,
}

#[derive(Debug, Clone)]
struct ForwardCache {
    hidden_pre: Vec<f64>,
    hidden: Vec<f64>,
    logits: Vec<f64>,
}

#[derive(Debug, Clone, Serialize)]
struct ClassMetrics {
    label: &'static str,
    precision: f64,
    recall: f64,
    f1: f64,
    support: usize,
    predicted: usize,
}

#[derive(Debug, Clone, Serialize)]
struct Metrics {
    examples: usize,
    cross_entropy: f64,
    accuracy: f64,
    macro_f1_all_six: f64,
    confusion_matrix_labels: [&'static str; CLASSES],
    confusion_matrix: [[usize; CLASSES]; CLASSES],
    class_metrics: Vec<ClassMetrics>,
}

#[derive(Debug, Clone, Serialize)]
struct EpochReport {
    epoch: usize,
    optimizer_updates: u64,
    train_seconds: f64,
    evaluation_seconds: f64,
    train: Metrics,
    dev: Metrics,
}

#[derive(Debug, Serialize)]
struct Checkpoint {
    schema: &'static str,
    architecture: &'static str,
    label_order: [&'static str; CLASSES],
    input_features: usize,
    hidden_width: usize,
    seed: u64,
    preprocessing: &'static str,
    parameter_count: usize,
    parameter_fingerprint: String,
    parameters: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct LoadedCheckpoint {
    schema: String,
    architecture: String,
    label_order: Vec<String>,
    input_features: usize,
    hidden_width: usize,
    seed: u64,
    preprocessing: String,
    parameter_count: usize,
    parameter_fingerprint: String,
    parameters: BTreeMap<String, Vec<f64>>,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn parse_args() -> Result<Option<Args>, Box<dyn Error>> {
    let mut values = BTreeMap::<String, String>::new();
    let mut export_only = false;
    let mut evaluate_only = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            print_help();
            return Ok(None);
        }
        if flag == "--export-only" {
            if export_only {
                return Err(invalid("duplicate argument --export-only").into());
            }
            export_only = true;
            continue;
        }
        if flag == "--evaluate-only" {
            if evaluate_only {
                return Err(invalid("duplicate argument --evaluate-only").into());
            }
            evaluate_only = true;
            continue;
        }
        if !matches!(
            flag.as_str(),
            "--train-manifest"
                | "--dev-manifest"
                | "--image-root"
                | "--seed"
                | "--sampling"
                | "--train-limit"
                | "--dev-limit"
                | "--epochs"
                | "--eval-every"
                | "--checkpoint-in"
                | "--checkpoint-out"
                | "--report-out"
                | "--export-features"
        ) {
            return Err(invalid(format!("unknown argument {flag}")).into());
        }
        let value = args
            .next()
            .ok_or_else(|| invalid(format!("missing value for {flag}")))?;
        if values.insert(flag.clone(), value).is_some() {
            return Err(invalid(format!("duplicate argument {flag}")).into());
        }
    }
    let required_path = |name: &str| -> Result<PathBuf, io::Error> {
        values
            .get(name)
            .map(PathBuf::from)
            .ok_or_else(|| invalid(format!("required argument {name} is missing")))
    };
    let number = |name: &str, default: usize| -> Result<usize, io::Error> {
        values.get(name).map_or(Ok(default), |value| {
            value
                .parse()
                .map_err(|error| invalid(format!("invalid {name}: {error}")))
        })
    };
    let seed = values.get("--seed").map_or(Ok(42u64), |value| {
        value
            .parse()
            .map_err(|error| invalid(format!("invalid --seed: {error}")))
    })?;
    let sampling = Sampling::parse(
        values
            .get("--sampling")
            .map(String::as_str)
            .unwrap_or("balanced"),
    )?;
    let result = Args {
        train_manifest: required_path("--train-manifest")?,
        dev_manifest: required_path("--dev-manifest")?,
        image_root: required_path("--image-root")?,
        seed,
        sampling,
        train_limit: number("--train-limit", TRAIN_LIMIT)?,
        dev_limit: number("--dev-limit", DEV_LIMIT)?,
        epochs: number("--epochs", EPOCHS)?,
        eval_every: number("--eval-every", EVAL_EVERY)?,
        checkpoint_in: values.get("--checkpoint-in").map(PathBuf::from),
        checkpoint_out: values.get("--checkpoint-out").map(PathBuf::from),
        report_out: values.get("--report-out").map(PathBuf::from),
        export_features: values.get("--export-features").map(PathBuf::from),
        export_only,
        evaluate_only,
    };
    if result.train_limit == 0 || result.dev_limit == 0 {
        return Err(invalid("train and dev limits must be positive").into());
    }
    if result.epochs == 0 || result.eval_every == 0 {
        return Err(invalid("epochs and eval interval must be positive").into());
    }
    if result
        .checkpoint_out
        .as_ref()
        .zip(result.report_out.as_ref())
        .is_some_and(|(checkpoint, report)| checkpoint == report)
    {
        return Err(invalid("checkpoint and report paths must differ").into());
    }
    if result.export_only && result.export_features.is_none() {
        return Err(invalid("--export-only requires --export-features PATH").into());
    }
    if result.evaluate_only {
        if result.checkpoint_in.is_none() {
            return Err(invalid("--evaluate-only requires --checkpoint-in PATH").into());
        }
        if result.checkpoint_out.is_some() || result.export_features.is_some() || result.export_only
        {
            return Err(invalid(
                "--evaluate-only cannot be combined with checkpoint output or feature export",
            )
            .into());
        }
        for training_only in [
            "--seed",
            "--sampling",
            "--train-limit",
            "--dev-limit",
            "--epochs",
            "--eval-every",
        ] {
            if values.contains_key(training_only) {
                return Err(
                    invalid(format!("{training_only} is not used with --evaluate-only")).into(),
                );
            }
        }
    } else if result.checkpoint_in.is_some() {
        return Err(invalid("--checkpoint-in requires --evaluate-only").into());
    }
    let output_paths: Vec<&PathBuf> = [
        result.checkpoint_out.as_ref(),
        result.report_out.as_ref(),
        result.export_features.as_ref(),
    ]
    .into_iter()
    .flatten()
    .collect();
    for (index, path) in output_paths.iter().enumerate() {
        if output_paths[index + 1..].iter().any(|other| path == other) {
            return Err(invalid("checkpoint, report, and feature-export paths must differ").into());
        }
    }
    Ok(Some(result))
}

fn print_help() {
    println!(
        "bdd100k_mlp_control --train-manifest PATH --dev-manifest PATH --image-root PATH [--sampling balanced|natural, default balanced] [training options] [--checkpoint-out NEW_PATH] [--report-out NEW_PATH] [--export-features NEW_PATH [--export-only]]\n\
         Read-only natural full-Dev evaluation: --evaluate-only --checkpoint-in PATH [--report-out NEW_PATH]\n\
         Scratch 768-10-6 Rust MLP on exact CRA continuous RGB patch features. Sampling defaults to balanced; natural samples the selected manifest rows with their natural class frequencies. Training uses batch 8, AdamW lr 0.001, beta1 0.9, beta2 0.95, eps 1e-8, weight decay 0, global grad norm 1.0. Does not access sealed evaluation."
    );
}

fn as_examples(items: Vec<bdd_shared::DiagnosticExample>) -> Vec<Example> {
    items
        .into_iter()
        .map(|item| Example {
            sample_id: item.sample_id,
            label: item.label,
            features: item.features,
        })
        .collect()
}

impl Mlp {
    fn new(seed: u64) -> Result<Self, Box<dyn Error>> {
        let mut rng = SplitMix64::new(seed);
        let hidden_bound = (6.0 / (INPUTS + HIDDEN) as f64).sqrt();
        let output_bound = (6.0 / (HIDDEN + CLASSES) as f64).sqrt();
        let hidden_weight = (0..HIDDEN * INPUTS)
            .map(|_| rng.uniform(hidden_bound))
            .collect();
        let output_weight = (0..CLASSES * HIDDEN)
            .map(|_| rng.uniform(output_bound))
            .collect();
        let parameters = BTreeMap::from([
            (
                "hidden.weight".to_owned(),
                Parameter::new(vec![HIDDEN, INPUTS], hidden_weight, true)?,
            ),
            (
                "hidden.bias".to_owned(),
                Parameter::new(vec![HIDDEN], vec![0.0; HIDDEN], false)?,
            ),
            (
                "output.weight".to_owned(),
                Parameter::new(vec![CLASSES, HIDDEN], output_weight, true)?,
            ),
            (
                "output.bias".to_owned(),
                Parameter::new(vec![CLASSES], vec![0.0; CLASSES], false)?,
            ),
        ]);
        let optimizer = AdamW::new(AdamWConfig::new(0.9, 0.95, 1e-8, 0.0, 1.0)?, parameters)?;
        Ok(Self { optimizer })
    }

    fn from_values(values: &BTreeMap<String, Vec<f64>>) -> Result<Self, Box<dyn Error>> {
        let expected = [
            ("hidden.weight", vec![HIDDEN, INPUTS], true),
            ("hidden.bias", vec![HIDDEN], false),
            ("output.weight", vec![CLASSES, HIDDEN], true),
            ("output.bias", vec![CLASSES], false),
        ];
        if values.len() != expected.len() {
            return Err(invalid(format!(
                "MLP checkpoint has {} parameter tensors; expected {}",
                values.len(),
                expected.len()
            ))
            .into());
        }
        let mut parameters = BTreeMap::new();
        for (name, shape, decay) in expected {
            let parameter_values = values
                .get(name)
                .cloned()
                .ok_or_else(|| invalid(format!("MLP checkpoint is missing {name}")))?;
            parameters.insert(
                name.to_owned(),
                Parameter::new(shape, parameter_values, decay)?,
            );
        }
        let optimizer = AdamW::new(AdamWConfig::new(0.9, 0.95, 1e-8, 0.0, 1.0)?, parameters)?;
        Ok(Self { optimizer })
    }

    fn parameter_count(&self) -> usize {
        self.optimizer.values().values().map(Vec::len).sum()
    }

    fn forward(&self, input: &[f64]) -> Result<ForwardCache, Box<dyn Error>> {
        validate_input(input)?;
        let values = self.optimizer.values();
        let hidden_weight = &values["hidden.weight"];
        let hidden_bias = &values["hidden.bias"];
        let output_weight = &values["output.weight"];
        let output_bias = &values["output.bias"];
        let mut hidden_pre = vec![0.0; HIDDEN];
        let mut hidden = vec![0.0; HIDDEN];
        for unit in 0..HIDDEN {
            let row = &hidden_weight[unit * INPUTS..(unit + 1) * INPUTS];
            let mut value = hidden_bias[unit];
            for (weight, feature) in row.iter().zip(input) {
                value += weight * feature;
            }
            hidden_pre[unit] = value;
            hidden[unit] = value.max(0.0);
        }
        let mut logits = vec![0.0; CLASSES];
        for class in 0..CLASSES {
            let row = &output_weight[class * HIDDEN..(class + 1) * HIDDEN];
            let mut value = output_bias[class];
            for (weight, activation) in row.iter().zip(&hidden) {
                value += weight * activation;
            }
            logits[class] = value;
        }
        Ok(ForwardCache {
            hidden_pre,
            hidden,
            logits,
        })
    }

    fn batch_loss_and_gradients(
        &self,
        batch: &[Example],
    ) -> Result<(f64, BTreeMap<String, Vec<f64>>), Box<dyn Error>> {
        if batch.is_empty() {
            return Err(invalid("cannot train on an empty batch").into());
        }
        let mut gradients = BTreeMap::new();
        let mut hidden_weight_gradient = vec![0.0; HIDDEN * INPUTS];
        let mut hidden_bias_gradient = vec![0.0; HIDDEN];
        let mut output_weight_gradient = vec![0.0; CLASSES * HIDDEN];
        let mut output_bias_gradient = vec![0.0; CLASSES];
        let values = self.optimizer.values();
        let output_weight = &values["output.weight"];
        let mut loss = 0.0;
        for example in batch {
            validate_example(example)?;
            let cache = self.forward(&example.features)?;
            let log_partition = log_sum_exp(&cache.logits);
            loss += log_partition - cache.logits[example.label];
            let mut logit_gradients = softmax(&cache.logits)?;
            logit_gradients[example.label] -= 1.0;
            let inverse_batch = 1.0 / batch.len() as f64;
            for gradient in &mut logit_gradients {
                *gradient *= inverse_batch;
            }

            let mut hidden_gradient = vec![0.0; HIDDEN];
            for class in 0..CLASSES {
                let dy = logit_gradients[class];
                output_bias_gradient[class] += dy;
                let start = class * HIDDEN;
                for unit in 0..HIDDEN {
                    output_weight_gradient[start + unit] += dy * cache.hidden[unit];
                    hidden_gradient[unit] += dy * output_weight[start + unit];
                }
            }
            for unit in 0..HIDDEN {
                if cache.hidden_pre[unit] <= 0.0 {
                    continue;
                }
                let da = hidden_gradient[unit];
                hidden_bias_gradient[unit] += da;
                let row = &mut hidden_weight_gradient[unit * INPUTS..(unit + 1) * INPUTS];
                for (gradient, feature) in row.iter_mut().zip(&example.features) {
                    *gradient += da * feature;
                }
            }
        }
        gradients.insert("hidden.weight".to_owned(), hidden_weight_gradient);
        gradients.insert("hidden.bias".to_owned(), hidden_bias_gradient);
        gradients.insert("output.weight".to_owned(), output_weight_gradient);
        gradients.insert("output.bias".to_owned(), output_bias_gradient);
        Ok((loss / batch.len() as f64, gradients))
    }

    fn train_batch(&mut self, batch: &[Example]) -> Result<f64, Box<dyn Error>> {
        let (loss, gradients) = self.batch_loss_and_gradients(batch)?;
        self.optimizer.step(LEARNING_RATE, &gradients)?;
        Ok(loss)
    }
}

fn validate_input(input: &[f64]) -> Result<(), Box<dyn Error>> {
    if input.len() != INPUTS {
        return Err(invalid(format!(
            "MLP expects {INPUTS} features, received {}",
            input.len()
        ))
        .into());
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(invalid("MLP input contains a non-finite value").into());
    }
    Ok(())
}

fn validate_example(example: &Example) -> Result<(), Box<dyn Error>> {
    if example.label >= CLASSES {
        return Err(invalid(format!("invalid label index {}", example.label)).into());
    }
    validate_input(&example.features)
}

fn softmax(logits: &[f64]) -> Result<Vec<f64>, Box<dyn Error>> {
    if logits.len() != CLASSES || logits.iter().any(|value| !value.is_finite()) {
        return Err(invalid("invalid MLP logits").into());
    }
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probabilities: Vec<f64> = logits.iter().map(|value| (value - maximum).exp()).collect();
    let total: f64 = probabilities.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid("MLP softmax normalization is not finite and positive").into());
    }
    for probability in &mut probabilities {
        *probability /= total;
    }
    Ok(probabilities)
}

fn log_sum_exp(logits: &[f64]) -> f64 {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    maximum
        + logits
            .iter()
            .map(|value| (value - maximum).exp())
            .sum::<f64>()
            .ln()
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

fn evaluate(model: &Mlp, examples: &[Example]) -> Result<Metrics, Box<dyn Error>> {
    if examples.is_empty() {
        return Err(invalid("cannot evaluate an empty sample set").into());
    }
    let mut confusion = [[0usize; CLASSES]; CLASSES];
    let mut cross_entropy = 0.0;
    let mut correct = 0usize;
    for example in examples {
        validate_example(example)?;
        let cache = model.forward(&example.features)?;
        let log_partition = log_sum_exp(&cache.logits);
        cross_entropy += log_partition - cache.logits[example.label];
        let predicted = argmax(&cache.logits);
        confusion[example.label][predicted] += 1;
        correct += usize::from(predicted == example.label);
    }
    let mut classes = Vec::with_capacity(CLASSES);
    let mut f1_sum = 0.0;
    for class in 0..CLASSES {
        let true_positive = confusion[class][class];
        let support: usize = confusion[class].iter().sum();
        let predicted: usize = (0..CLASSES).map(|row| confusion[row][class]).sum();
        let precision = if predicted == 0 {
            0.0
        } else {
            true_positive as f64 / predicted as f64
        };
        let recall = if support == 0 {
            0.0
        } else {
            true_positive as f64 / support as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        f1_sum += f1;
        classes.push(ClassMetrics {
            label: LABELS[class],
            precision,
            recall,
            f1,
            support,
            predicted,
        });
    }
    Ok(Metrics {
        examples: examples.len(),
        cross_entropy: cross_entropy / examples.len() as f64,
        accuracy: correct as f64 / examples.len() as f64,
        macro_f1_all_six: f1_sum / CLASSES as f64,
        confusion_matrix_labels: LABELS,
        confusion_matrix: confusion,
        class_metrics: classes,
    })
}

fn stable_fingerprint(parameters: &BTreeMap<String, Vec<f64>>) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for (name, values) in parameters {
        for byte in name.bytes().chain(
            values
                .iter()
                .flat_map(|value| value.to_bits().to_le_bytes()),
        ) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("fnv1a64:{hash:016x}")
}

fn load_checkpoint(path: &Path) -> Result<LoadedCheckpoint, Box<dyn Error>> {
    let checkpoint: LoadedCheckpoint = serde_json::from_reader(fs::File::open(path)?)?;
    if checkpoint.schema != "bdd100k-mlp-control-checkpoint-v1" {
        return Err(invalid(format!(
            "unsupported MLP checkpoint schema {}",
            checkpoint.schema
        ))
        .into());
    }
    if checkpoint.architecture != "768-10-ReLU-6" {
        return Err(invalid(format!(
            "MLP checkpoint architecture {} does not match 768-10-ReLU-6",
            checkpoint.architecture
        ))
        .into());
    }
    if checkpoint.input_features != INPUTS || checkpoint.hidden_width != HIDDEN {
        return Err(invalid(format!(
            "MLP checkpoint dimensions are {} input × {} hidden; expected {} × {}",
            checkpoint.input_features, checkpoint.hidden_width, INPUTS, HIDDEN
        ))
        .into());
    }
    let expected_labels: Vec<String> = LABELS.iter().map(|label| (*label).to_owned()).collect();
    if checkpoint.label_order != expected_labels {
        return Err(invalid(format!(
            "MLP checkpoint label order {:?} does not match {:?}",
            checkpoint.label_order, LABELS
        ))
        .into());
    }
    if checkpoint.preprocessing != PREPROCESSING {
        return Err(invalid(
            "MLP checkpoint preprocessing does not match the CRA continuous RGB patch input",
        )
        .into());
    }
    let computed_count: usize = checkpoint.parameters.values().map(Vec::len).sum();
    if checkpoint.parameter_count != computed_count {
        return Err(invalid(format!(
            "MLP checkpoint declares {} parameters but stores {computed_count}",
            checkpoint.parameter_count
        ))
        .into());
    }
    // Build a temporary optimizer to validate names, shapes, and finite values
    // before trusting the checkpoint's stored fingerprint or evaluating it.
    let validated_model = Mlp::from_values(&checkpoint.parameters)?;
    if validated_model.parameter_count() != checkpoint.parameter_count {
        return Err(invalid("MLP checkpoint parameter count does not match model shape").into());
    }
    let computed_fingerprint = stable_fingerprint(validated_model.optimizer.values());
    if checkpoint.parameter_fingerprint != computed_fingerprint {
        return Err(invalid(format!(
            "MLP checkpoint fingerprint mismatch: declared {}, computed {computed_fingerprint}",
            checkpoint.parameter_fingerprint
        ))
        .into());
    }
    Ok(checkpoint)
}

fn parameter_delta(
    before: &BTreeMap<String, Vec<f64>>,
    after: &BTreeMap<String, Vec<f64>>,
) -> Result<(f64, usize), Box<dyn Error>> {
    let mut squared = 0.0;
    let mut changed = 0usize;
    for (name, initial) in before {
        let final_values = after
            .get(name)
            .ok_or_else(|| invalid(format!("missing updated parameter {name}")))?;
        if initial.len() != final_values.len() {
            return Err(invalid(format!("updated parameter {name} changed shape")).into());
        }
        for (left, right) in initial.iter().zip(final_values) {
            let delta = right - left;
            squared += delta * delta;
            changed += usize::from(delta != 0.0);
        }
    }
    Ok((squared.sqrt(), changed))
}

fn publish_json(path: &PathBuf, value: &Value) -> Result<(), Box<dyn Error>> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    if let Err(error) = serde_json::to_writer_pretty(&mut file, value) {
        let _ = fs::remove_file(path);
        return Err(error.into());
    }
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

/// Fail before dataset loading or model work if an output already exists or
/// its parent directory is unavailable. `publish_json` still uses
/// `create_new(true)` so a race after this preflight cannot overwrite a file.
fn validate_new_output_paths(args: &Args) -> Result<(), Box<dyn Error>> {
    let outputs = [
        ("checkpoint", args.checkpoint_out.as_deref()),
        ("report", args.report_out.as_deref()),
        ("feature export", args.export_features.as_deref()),
    ];
    let mut normalized_targets = BTreeMap::<PathBuf, &str>::new();
    for (kind, maybe_path) in outputs {
        let Some(path) = maybe_path else {
            continue;
        };
        match fs::symlink_metadata(path) {
            Ok(_) => {
                return Err(
                    invalid(format!("{kind} output already exists: {}", path.display())).into(),
                );
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }

        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = path.file_name().ok_or_else(|| {
            invalid(format!(
                "{kind} output path has no filename: {}",
                path.display()
            ))
        })?;
        let canonical_parent = fs::canonicalize(parent)?;
        if !canonical_parent.is_dir() {
            return Err(invalid(format!(
                "{kind} output parent is not a directory: {}",
                parent.display()
            ))
            .into());
        }
        let target = canonical_parent.join(file_name);
        if let Some(other_kind) = normalized_targets.insert(target, kind) {
            return Err(invalid(format!(
                "{kind} and {other_kind} outputs resolve to the same path: {}",
                path.display()
            ))
            .into());
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("bdd100k_mlp_control: {error}");
        std::process::exit(2);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = parse_args()? else {
        return Ok(());
    };
    validate_new_output_paths(&args)?;
    if args.evaluate_only {
        return evaluate_natural_dev_checkpoint(&args);
    }
    let started = Instant::now();
    let data_started = Instant::now();
    let (train_raw, dev_raw) = match args.sampling {
        Sampling::Balanced => bdd_shared::load_balanced_continuous_diagnostic(
            &args.train_manifest,
            &args.dev_manifest,
            &args.image_root,
            args.train_limit,
            args.dev_limit,
            args.seed,
        )?,
        Sampling::Natural => bdd_shared::load_natural_continuous_diagnostic(
            &args.train_manifest,
            &args.dev_manifest,
            &args.image_root,
            args.train_limit,
            args.dev_limit,
            args.seed,
        )?,
    };
    let data_seconds = data_started.elapsed().as_secs_f64();
    let train = as_examples(train_raw);
    let dev = as_examples(dev_raw);
    validate_datasets(&train, &dev)?;
    let train_sample_ids: Vec<&str> = train
        .iter()
        .map(|example| example.sample_id.as_str())
        .collect();
    let dev_sample_ids: Vec<&str> = dev
        .iter()
        .map(|example| example.sample_id.as_str())
        .collect();
    let train_class_counts = label_counts(&train);
    let dev_class_counts = label_counts(&dev);

    if let Some(path) = &args.export_features {
        let mut samples = Vec::with_capacity(train.len() + dev.len());
        samples.extend(train.iter().map(|example| {
            json!({
                "split":"train",
                "sample_id":&example.sample_id,
                "shape":[16,48],
                "features":&example.features,
            })
        }));
        samples.extend(dev.iter().map(|example| {
            json!({
                "split":"dev",
                "sample_id":&example.sample_id,
                "shape":[16,48],
                "features":&example.features,
            })
        }));
        let feature_artifact = json!({
            "schema":"bdd100k-cra-continuous-input-export-v1",
            "features_only":true,
            "labels_included":false,
            "official_test_used":false,
            "label_mapping":"excluded; join by sample_id to the frozen train/dev manifests",
            "train_seed":args.seed,
            "dev_seed":args.seed ^ 0xa5a5_5a5a,
            "preprocessing":"exact features returned by the CRA continuous input encoder; 16 rows x 48 RGB values, each already scaled by 1/sqrt(48)",
            "samples":samples,
        });
        publish_json(path, &feature_artifact)?;
        if args.export_only {
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "schema":"bdd100k-cra-continuous-input-export-status-v1",
                    "status":"exported_without_model_initialization_or_training",
                    "feature_path":path,
                    "train_samples":train.len(),
                    "dev_samples":dev.len(),
                    "data_load_seconds":data_seconds,
                    "train_sample_ids":train_sample_ids,
                    "dev_sample_ids":dev_sample_ids,
                    "official_test_used":false,
                }))?
            );
            return Ok(());
        }
    }

    let mut model = Mlp::new(args.seed)?;
    let initial_parameters = model.optimizer.values().clone();
    let initial_fingerprint = stable_fingerprint(&initial_parameters);
    let initial_train = evaluate(&model, &train)?;
    let initial_dev = evaluate(&model, &dev)?;
    let initial = json!({"epoch":0,"train":initial_train,"dev":initial_dev});
    println!("{}", serde_json::to_string(&initial)?);

    let training_started = Instant::now();
    let mut epoch_reports = Vec::new();
    let mut total_training_seconds = 0.0;
    let mut total_evaluation_seconds = 0.0;
    for epoch in 0..args.epochs {
        let mut order: Vec<usize> = (0..train.len()).collect();
        let shuffle_seed = args.seed ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        bdd_shared::shuffle_diagnostic_indices(&mut order, shuffle_seed);
        let epoch_started = Instant::now();
        for indices in order.chunks(BATCH_SIZE) {
            let batch: Vec<Example> = indices.iter().map(|&index| train[index].clone()).collect();
            let _ = model.train_batch(&batch)?;
        }
        let train_seconds = epoch_started.elapsed().as_secs_f64();
        total_training_seconds += train_seconds;
        if (epoch + 1) % args.eval_every == 0 || epoch + 1 == args.epochs {
            let evaluation_started = Instant::now();
            let train_metrics = evaluate(&model, &train)?;
            let dev_metrics = evaluate(&model, &dev)?;
            let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
            total_evaluation_seconds += evaluation_seconds;
            let report = EpochReport {
                epoch: epoch + 1,
                optimizer_updates: model.optimizer.step_count(),
                train_seconds,
                evaluation_seconds,
                train: train_metrics,
                dev: dev_metrics,
            };
            println!("{}", serde_json::to_string(&report)?);
            epoch_reports.push(report);
        }
    }
    let training_wall_seconds = training_started.elapsed().as_secs_f64();
    let (parameter_delta_l2, changed_parameter_count) =
        parameter_delta(&initial_parameters, model.optimizer.values())?;
    let final_fingerprint = stable_fingerprint(model.optimizer.values());
    let parameter_count = model.parameter_count();
    let checkpoint = Checkpoint {
        schema: "bdd100k-mlp-control-checkpoint-v1",
        architecture: "768-10-ReLU-6",
        label_order: LABELS,
        input_features: INPUTS,
        hidden_width: HIDDEN,
        seed: args.seed,
        preprocessing: PREPROCESSING,
        parameter_count,
        parameter_fingerprint: final_fingerprint.clone(),
        parameters: model.optimizer.values().clone(),
    };
    if let Some(path) = &args.checkpoint_out {
        let checkpoint_value = serde_json::to_value(&checkpoint)?;
        publish_json(path, &checkpoint_value)?;
    }
    let final_train = evaluate(&model, &train)?;
    let final_dev = evaluate(&model, &dev)?;
    let curves = json!({
        "train_cross_entropy":epoch_reports.iter().map(|entry| json!({"epoch":entry.epoch,"value":entry.train.cross_entropy})).collect::<Vec<_>>(),
        "dev_cross_entropy":epoch_reports.iter().map(|entry| json!({"epoch":entry.epoch,"value":entry.dev.cross_entropy})).collect::<Vec<_>>(),
        "train_accuracy":epoch_reports.iter().map(|entry| json!({"epoch":entry.epoch,"value":entry.train.accuracy})).collect::<Vec<_>>(),
        "dev_accuracy":epoch_reports.iter().map(|entry| json!({"epoch":entry.epoch,"value":entry.dev.accuracy})).collect::<Vec<_>>(),
    });
    let report = json!({
        "schema":"bdd100k-mlp-control-run-v1",
        "status":"completed",
        "data":{
            "train_manifest":args.train_manifest,
            "dev_manifest":args.dev_manifest,
            "image_root":args.image_root,
            "sampling":args.sampling.as_str(),
            "train_limit":train.len(),
            "dev_limit":dev.len(),
            "train_class_counts":LABELS.iter().enumerate().map(|(label, name)| json!({"label":name,"count":train_class_counts[label]})).collect::<Vec<_>>(),
            "dev_class_counts":LABELS.iter().enumerate().map(|(label, name)| json!({"label":name,"count":dev_class_counts[label]})).collect::<Vec<_>>(),
            "seed":args.seed,
            "dev_seed":args.seed ^ 0xa5a5_5a5a,
            "label_order":LABELS,
            "train_sample_ids":train_sample_ids,
            "dev_sample_ids":dev_sample_ids,
            "official_test_used":false,
            "input_features":INPUTS,
            "input_preprocessing":checkpoint.preprocessing,
        },
        "model":{
            "architecture":checkpoint.architecture,
            "parameters":parameter_count,
            "initialization":"Xavier uniform, deterministic cra_general SplitMix64 seed",
            "initial_fingerprint":initial_fingerprint,
            "final_fingerprint":final_fingerprint,
            "parameter_delta_l2":parameter_delta_l2,
            "changed_parameter_count":changed_parameter_count,
            "checkpoint_path":args.checkpoint_out,
        },
        "optimizer":{
            "name":"cra_general::optim::AdamW",
            "learning_rate":LEARNING_RATE,
            "beta1":0.9,
            "beta2":0.95,
            "epsilon":1e-8,
            "weight_decay":0.0,
            "max_grad_norm":1.0,
            "batch_size":BATCH_SIZE,
            "epochs_requested":args.epochs,
            "optimizer_updates":model.optimizer.step_count(),
            "shuffle_rule":"seed ^ (epoch_zero_based * 0x9e3779b97f4a7c15), CRA start_step=0 case",
        },
        "timing_seconds":{
            "data_load":data_seconds,
            "training_and_interleaved_evaluation_wall":training_wall_seconds,
            "summed_training_epochs":total_training_seconds,
            "summed_evaluation":total_evaluation_seconds,
            "total":started.elapsed().as_secs_f64(),
        },
        "cold":{"train":initial["train"].clone(),"dev":initial["dev"].clone()},
        "curves":curves,
        "epochs":epoch_reports,
        "final":{"train":final_train,"dev":final_dev},
        "checkpoint":{
            "schema":checkpoint.schema,
            "fingerprint":checkpoint.parameter_fingerprint,
            "path":args.checkpoint_out,
        },
        "limitations":[
            if args.sampling == Sampling::Balanced {
                "balanced 120-image Dev is a controlled diagnostic subset, not the natural-distribution full Dev score"
            } else {
                "the selected natural-distribution Dev rows remain a diagnostic set and have prior exploratory exposure"
            },
            "parameter count and compute are not exactly matched to GeneralCraLm; this is a learning-path control, not an architecture superiority claim",
            "small MLP receives the same CRA numeric patch components flattened, while CRA learns a projection and recurrent computation over 16 tokens",
            "G02 video/scene isolation remains partial in the frozen manifest",
        ],
    });
    if let Some(path) = &args.report_out {
        publish_json(path, &report)?;
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn evaluate_natural_dev_checkpoint(args: &Args) -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let checkpoint_path = args
        .checkpoint_in
        .as_deref()
        .ok_or_else(|| invalid("--evaluate-only requires --checkpoint-in PATH"))?;
    let checkpoint_started = Instant::now();
    let checkpoint = load_checkpoint(checkpoint_path)?;
    let model = Mlp::from_values(&checkpoint.parameters)?;
    let checkpoint_load_seconds = checkpoint_started.elapsed().as_secs_f64();
    let checkpoint_fingerprint = stable_fingerprint(model.optimizer.values());

    let data_started = Instant::now();
    let dev_raw = bdd_shared::load_natural_continuous_dev_diagnostic(
        &args.train_manifest,
        &args.dev_manifest,
        &args.image_root,
    )?;
    let data_load_seconds = data_started.elapsed().as_secs_f64();
    let dev = as_examples(dev_raw);
    let dev_sample_ids: Vec<&str> = dev
        .iter()
        .map(|example| example.sample_id.as_str())
        .collect();

    let evaluation_started = Instant::now();
    let metrics = evaluate(&model, &dev)?;
    let evaluation_seconds = evaluation_started.elapsed().as_secs_f64();
    let parameter_delta_l2 = parameter_delta(&checkpoint.parameters, model.optimizer.values())?.0;
    let post_evaluation_fingerprint = stable_fingerprint(model.optimizer.values());
    if model.optimizer.step_count() != 0
        || parameter_delta_l2 != 0.0
        || checkpoint_fingerprint != post_evaluation_fingerprint
    {
        return Err(
            invalid("read-only evaluation changed MLP parameters or optimizer state").into(),
        );
    }

    let report = json!({
        "schema":"bdd100k-mlp-natural-dev-evaluation-v1",
        "status":"completed_read_only_evaluation",
        "data":{
            "train_manifest":args.train_manifest,
            "dev_manifest":args.dev_manifest,
            "image_root":args.image_root,
            "evaluation_split":"all rows from the frozen natural-distribution Dev manifest, in manifest order",
            "examples":dev.len(),
            "sample_ids":dev_sample_ids,
            "label_order":LABELS,
            "input_features":INPUTS,
            "input_preprocessing":PREPROCESSING,
            "official_test_used":false,
            "sealed_eval_used":false,
        },
        "model":{
            "architecture":checkpoint.architecture,
            "checkpoint_schema":checkpoint.schema,
            "checkpoint_path":checkpoint_path,
            "checkpoint_seed":checkpoint.seed,
            "parameter_count":checkpoint.parameter_count,
            "checkpoint_fingerprint":checkpoint.parameter_fingerprint,
            "checkpoint_fingerprint_verified":true,
            "label_order_verified":true,
            "input_dimension_verified":true,
        },
        "read_only":{
            "training_performed":false,
            "optimizer_state_loaded":false,
            "optimizer_updates":model.optimizer.step_count(),
            "parameter_delta_l2":parameter_delta_l2,
            "fingerprint_before":checkpoint_fingerprint,
            "fingerprint_after":post_evaluation_fingerprint,
        },
        "metrics":metrics,
        "timing_seconds":{
            "checkpoint_load_and_validation":checkpoint_load_seconds,
            "data_load":data_load_seconds,
            "evaluation":evaluation_seconds,
            "total":started.elapsed().as_secs_f64(),
        },
        "limitations":[
            "This is a read-only evaluation of one frozen MLP checkpoint on Dev; it is not a sealed evaluation or architecture-ranking result",
            "The model checkpoint stores weights only; an idle zero-step optimizer is constructed solely to reuse the MLP forward evaluator",
            "Weather labels in the selected 96-image training subset were not manually adjudicated",
        ],
    });
    if let Some(path) = &args.report_out {
        publish_json(path, &report)?;
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

fn validate_datasets(train: &[Example], dev: &[Example]) -> Result<(), Box<dyn Error>> {
    if train.is_empty() || dev.is_empty() {
        return Err(invalid("train and Dev diagnostic selections must be nonempty").into());
    }
    for example in train.iter().chain(dev) {
        validate_example(example)?;
    }
    Ok(())
}

fn label_counts(examples: &[Example]) -> [usize; CLASSES] {
    let mut counts = [0; CLASSES];
    for example in examples {
        if example.label < CLASSES {
            counts[example.label] += 1;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::{
        Args, CLASSES, Checkpoint, Example, HIDDEN, INPUTS, LABELS, Mlp, PREPROCESSING, Sampling,
        evaluate, load_checkpoint, stable_fingerprint, validate_new_output_paths,
    };
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn synthetic_examples() -> Vec<Example> {
        let mut examples = Vec::new();
        for label in 0..6 {
            for sample in 0..4 {
                let mut features = vec![0.0; INPUTS];
                features[label * 8 + sample] = 0.1;
                features[48 * 7 + label * 4 + sample] = 0.08;
                examples.push(Example {
                    sample_id: format!("synthetic-{label}-{sample}"),
                    label,
                    features,
                });
            }
        }
        examples
    }

    #[test]
    fn scratch_model_has_parameter_count_close_to_generic_cra_probe() {
        let model = Mlp::new(42).unwrap();
        assert_eq!(
            model.parameter_count(),
            INPUTS * HIDDEN + HIDDEN + HIDDEN * 6 + 6
        );
        assert_eq!(model.parameter_count(), 7_756);
    }

    #[test]
    fn gradient_update_changes_parameters_and_lowers_synthetic_loss() {
        let examples = synthetic_examples();
        let mut model = Mlp::new(42).unwrap();
        let before = evaluate(&model, &examples).unwrap().cross_entropy;
        for _ in 0..120 {
            for batch in examples.chunks(8) {
                model.train_batch(batch).unwrap();
            }
        }
        let after = evaluate(&model, &examples).unwrap().cross_entropy;
        assert_eq!(
            model.optimizer.step_count(),
            120 * examples.len().div_ceil(8) as u64
        );
        assert!(
            after < before,
            "synthetic CE did not fall: {before} -> {after}"
        );
        assert!((0.0..=1.0).contains(&evaluate(&model, &examples).unwrap().accuracy));
    }

    #[test]
    fn output_preflight_rejects_existing_targets_and_accepts_new_targets() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "cra-bdd-mlp-output-preflight-{}-{unique}",
            std::process::id()
        ));
        std::fs::create_dir(&directory).unwrap();
        let existing = directory.join("existing-report.json");
        std::fs::write(&existing, b"existing").unwrap();

        let args = |report_out: PathBuf| Args {
            train_manifest: PathBuf::new(),
            dev_manifest: PathBuf::new(),
            image_root: PathBuf::new(),
            seed: 42,
            sampling: Sampling::Balanced,
            train_limit: 96,
            dev_limit: 120,
            epochs: 200,
            eval_every: 20,
            checkpoint_in: None,
            checkpoint_out: None,
            report_out: Some(report_out),
            export_features: None,
            export_only: false,
            evaluate_only: false,
        };
        assert!(validate_new_output_paths(&args(existing.clone())).is_err());

        let new_target = directory.join("new-report.json");
        assert!(validate_new_output_paths(&args(new_target.clone())).is_ok());
        assert!(!new_target.exists());

        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn checkpoint_loader_checks_dimensions_labels_and_fingerprint() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-bdd-mlp-checkpoint-validation-{}-{unique}.json",
            std::process::id()
        ));
        let model = Mlp::new(42).unwrap();
        let parameters = model.optimizer.values().clone();
        let checkpoint = Checkpoint {
            schema: "bdd100k-mlp-control-checkpoint-v1",
            architecture: "768-10-ReLU-6",
            label_order: LABELS,
            input_features: INPUTS,
            hidden_width: HIDDEN,
            seed: 42,
            preprocessing: PREPROCESSING,
            parameter_count: model.parameter_count(),
            parameter_fingerprint: stable_fingerprint(&parameters),
            parameters,
        };
        std::fs::write(&path, serde_json::to_vec(&checkpoint).unwrap()).unwrap();
        let loaded = load_checkpoint(&path).unwrap();
        let loaded_model = Mlp::from_values(&loaded.parameters).unwrap();
        assert_eq!(loaded_model.parameter_count(), 7_756);
        assert_eq!(loaded_model.optimizer.step_count(), 0);
        let fingerprint_before = stable_fingerprint(loaded_model.optimizer.values());
        evaluate(&loaded_model, &synthetic_examples()).unwrap();
        assert_eq!(loaded_model.optimizer.step_count(), 0);
        assert_eq!(
            stable_fingerprint(loaded_model.optimizer.values()),
            fingerprint_before
        );

        let mut wrong_input_dimension = serde_json::to_value(&checkpoint).unwrap();
        wrong_input_dimension["input_features"] = serde_json::json!(INPUTS - 1);
        std::fs::write(&path, serde_json::to_vec(&wrong_input_dimension).unwrap()).unwrap();
        assert!(load_checkpoint(&path).is_err());

        let mut wrong_label_order = serde_json::to_value(&checkpoint).unwrap();
        wrong_label_order["label_order"][0] = serde_json::json!("snowy");
        std::fs::write(&path, serde_json::to_vec(&wrong_label_order).unwrap()).unwrap();
        assert!(load_checkpoint(&path).is_err());

        let mut wrong_fingerprint = serde_json::to_value(&checkpoint).unwrap();
        wrong_fingerprint["parameter_fingerprint"] = serde_json::json!("fnv1a64:bad");
        std::fs::write(&path, serde_json::to_vec(&wrong_fingerprint).unwrap()).unwrap();
        assert!(load_checkpoint(&path).is_err());
        std::fs::remove_file(path).unwrap();
        assert_eq!(CLASSES, LABELS.len());
    }
}
