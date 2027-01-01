//! CPU-only BDD100K six-class weather classification pipeline smoke.
//!
//! This runner consumes only explicitly supplied frozen train/dev CSVs. It
//! decodes JPEGs with the pure-Rust jpeg-decoder crate, then performs lossy
//! adaptive RGB block averaging and per-channel quantization before passing
//! image tokens to the existing GeneralCraLm. It is a single-arm feasibility
//! probe, not an architecture comparison.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::{self, Cursor, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

use cra_general::LmConfig;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::tensor::Tensor;
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::weights::init_lm;
use jpeg_decoder::{Decoder, PixelFormat};
use serde_json::{Value, json};

const LABELS: [&str; 6] = [
    "rainy",
    "snowy",
    "foggy",
    "clear",
    "overcast",
    "partly_cloudy",
];
const BOS_ID: usize = 0;
const IMAGE_TOKEN_BASE: usize = 1;
const CONTINUOUS_GRID: usize = 4;
const CONTINUOUS_PATCH_SIDE: usize = 4;
const CONTINUOUS_PATCH_FEATURES: usize = 4 * 4 * 3;
const CONTINUOUS_BOS_FEATURE: usize = BOS_ID;
const CONTINUOUS_QUERY_FEATURE: usize = CONTINUOUS_PATCH_FEATURES + 1;
const CONTINUOUS_PATCH_SCALE: f64 = 0.14433756729740643;

#[derive(Debug)]
struct Args {
    train_manifest: PathBuf,
    dev_manifest: PathBuf,
    image_root: PathBuf,
    input_mode: InputMode,
    class_weighting: ClassWeighting,
    sampling: Sampling,
    dev_sampling: Sampling,
    train_limit: usize,
    dev_limit: usize,
    train_eval_limit: Option<usize>,
    train_eval_every: Option<usize>,
    epochs: usize,
    eval_every: usize,
    batch_size: usize,
    seed: u64,
    width: usize,
    slots: usize,
    pair_cap: usize,
    grid: usize,
    continuous_grid: usize,
    bins: usize,
    learning_rate: Option<f64>,
    checkpoint_out: Option<PathBuf>,
    checkpoint_in: Option<PathBuf>,
    evaluate_only: bool,
    export_predictions: Option<PathBuf>,
    diagnostic_gradients: bool,
    predict_image: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy)]
enum Sampling {
    Balanced,
    Natural,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputMode {
    Discrete,
    Continuous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassWeighting {
    Uniform,
    SqrtInverse,
    InverseFrequency,
}

impl ClassWeighting {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "sqrt-inverse" => Ok(Self::SqrtInverse),
            "inverse-frequency" => Ok(Self::InverseFrequency),
            _ => Err(invalid(
                "class weighting must be uniform, sqrt-inverse, or inverse-frequency".into(),
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::SqrtInverse => "sqrt-inverse",
            Self::InverseFrequency => "inverse-frequency",
        }
    }
}

impl InputMode {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value {
            "discrete" => Ok(Self::Discrete),
            "continuous" => Ok(Self::Continuous),
            _ => Err(invalid("input mode must be discrete or continuous".into())),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete_quantized_tokens",
            Self::Continuous => "continuous_rgb_patch_features",
        }
    }
}

impl Sampling {
    fn parse(value: &str) -> Result<Self, io::Error> {
        match value {
            "balanced" => Ok(Self::Balanced),
            "natural" => Ok(Self::Natural),
            _ => Err(invalid("sampling must be balanced or natural".into())),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Balanced => "balanced_controlled",
            Self::Natural => "natural_manifest_distribution",
        }
    }
}

impl Args {
    fn parse() -> Result<Option<Self>, Box<dyn Error>> {
        let mut values = BTreeMap::<String, String>::new();
        let mut evaluate_only = false;
        let mut diagnostic_gradients = false;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                print_help();
                return Ok(None);
            }
            if flag == "--evaluate-only" {
                evaluate_only = true;
                continue;
            }
            if flag == "--diagnostic-gradients" {
                diagnostic_gradients = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| invalid(format!("missing value for {flag}")))?;
            if values.insert(flag.clone(), value).is_some() {
                return Err(invalid(format!("duplicate argument {flag}")).into());
            }
        }
        let take = |name: &str| -> Result<String, io::Error> {
            values
                .get(name)
                .cloned()
                .ok_or_else(|| invalid(format!("required argument {name} is missing")))
        };
        let number = |name: &str, default: &str| -> Result<usize, io::Error> {
            values.get(name).map_or_else(
                || Ok(default.parse().expect("numeric default")),
                |value| {
                    value
                        .parse()
                        .map_err(|error| invalid(format!("invalid {name}: {error}")))
                },
            )
        };
        let seed = values.get("--seed").map_or(Ok(42u64), |value| {
            value
                .parse()
                .map_err(|error| invalid(format!("invalid --seed: {error}")))
        })?;
        let learning_rate = values
            .get("--learning-rate")
            .map(|value| {
                value
                    .parse()
                    .map_err(|error| invalid(format!("invalid --learning-rate: {error}")))
            })
            .transpose()?;
        let sampling = Sampling::parse(
            values
                .get("--sampling")
                .map(String::as_str)
                .unwrap_or("balanced"),
        )?;
        let dev_sampling = Sampling::parse(
            values
                .get("--dev-sampling")
                .map(String::as_str)
                .unwrap_or_else(|| {
                    values
                        .get("--sampling")
                        .map(String::as_str)
                        .unwrap_or("balanced")
                }),
        )?;
        let input_mode = InputMode::parse(
            values
                .get("--input-mode")
                .map(String::as_str)
                .unwrap_or("discrete"),
        )?;
        let class_weighting = ClassWeighting::parse(
            values
                .get("--class-weighting")
                .map(String::as_str)
                .unwrap_or("uniform"),
        )?;
        let predict_image = values.get("--predict-image").map(PathBuf::from);
        let prediction_mode = predict_image.is_some();
        validate_prediction_arguments(
            prediction_mode,
            values.contains_key("--input-mode"),
            values.contains_key("--checkpoint-in"),
            values.contains_key("--checkpoint-out"),
            evaluate_only,
            values.contains_key("--bins"),
            values.contains_key("--grid"),
            values.contains_key("--continuous-grid"),
            input_mode,
        )?;
        let known = [
            "--predict-image",
            "--train-manifest",
            "--dev-manifest",
            "--image-root",
            "--input-mode",
            "--class-weighting",
            "--sampling",
            "--dev-sampling",
            "--train-limit",
            "--dev-limit",
            "--train-eval-limit",
            "--train-eval-every",
            "--epochs",
            "--eval-every",
            "--batch-size",
            "--seed",
            "--width",
            "--slots",
            "--pair-cap",
            "--grid",
            "--continuous-grid",
            "--bins",
            "--learning-rate",
            "--checkpoint-out",
            "--checkpoint-in",
            "--export-predictions",
        ];
        if let Some(unknown) = values.keys().find(|name| !known.contains(&name.as_str())) {
            return Err(invalid(format!("unknown argument {unknown}")).into());
        }
        let result = Self {
            train_manifest: if prediction_mode {
                PathBuf::new()
            } else {
                take("--train-manifest")?.into()
            },
            dev_manifest: if prediction_mode {
                PathBuf::new()
            } else {
                take("--dev-manifest")?.into()
            },
            image_root: if prediction_mode {
                PathBuf::new()
            } else {
                take("--image-root")?.into()
            },
            input_mode,
            class_weighting,
            sampling,
            dev_sampling,
            train_limit: number("--train-limit", "256")?,
            dev_limit: number("--dev-limit", "120")?,
            train_eval_limit: values
                .get("--train-eval-limit")
                .map(|value| value.parse::<usize>())
                .transpose()
                .map_err(|error| invalid(format!("invalid --train-eval-limit: {error}")))?,
            train_eval_every: values
                .get("--train-eval-every")
                .map(|value| value.parse::<usize>())
                .transpose()
                .map_err(|error| invalid(format!("invalid --train-eval-every: {error}")))?,
            epochs: number("--epochs", "2")?,
            eval_every: number("--eval-every", "1")?,
            batch_size: number("--batch-size", "8")?,
            seed,
            width: number("--width", "16")?,
            slots: number("--slots", "2")?,
            pair_cap: number("--pair-cap", "2")?,
            grid: number("--grid", "4")?,
            continuous_grid: number("--continuous-grid", "4")?,
            bins: number("--bins", "16")?,
            learning_rate,
            checkpoint_out: values.get("--checkpoint-out").map(PathBuf::from),
            checkpoint_in: values.get("--checkpoint-in").map(PathBuf::from),
            evaluate_only,
            export_predictions: values.get("--export-predictions").map(PathBuf::from),
            diagnostic_gradients,
            predict_image,
        };
        if prediction_mode && (result.diagnostic_gradients || result.train_eval_every.is_some()) {
            return Err(invalid(
                "training diagnostics cannot be combined with --predict-image".into(),
            )
            .into());
        }
        let preprocessing_invalid = result.grid == 0
            || result.grid > 8
            || !(1..=6).contains(&result.continuous_grid)
            || (result.input_mode == InputMode::Continuous
                && (result.grid != CONTINUOUS_GRID || result.bins != 16))
            || !(2..=256).contains(&result.bins);
        let training_invalid = result.train_limit < LABELS.len()
            || result.dev_limit < LABELS.len()
            || result
                .train_eval_limit
                .is_some_and(|limit| limit < LABELS.len())
            || (!result.evaluate_only && result.epochs == 0)
            || result.eval_every == 0
            || result.batch_size == 0
            || result.width == 0
            || result.slots == 0
            || result.pair_cap == 0
            || (result.class_weighting != ClassWeighting::Uniform
                && result.input_mode != InputMode::Continuous)
            || result
                .learning_rate
                .is_some_and(|learning_rate| !learning_rate.is_finite() || learning_rate <= 0.0);
        if preprocessing_invalid || (!prediction_mode && training_invalid) {
            return Err(invalid(
                "limits must be at least 6, epochs/batch/model positive, grid 1..=8, continuous-grid 1..=6, bins 2..=256, continuous mode requires grid=4 and bins=16, sqrt-inverse weighting requires continuous mode, and learning rate finite/positive".into(),
            )
            .into());
        }
        if result.evaluate_only && result.checkpoint_out.is_some() {
            return Err(
                invalid("--checkpoint-out cannot be used with --evaluate-only".into()).into(),
            );
        }
        if result.evaluate_only && result.checkpoint_in.is_none() {
            return Err(invalid("--evaluate-only requires --checkpoint-in".into()).into());
        }
        if result.train_eval_every.is_some() && result.train_eval_limit.is_none() {
            return Err(invalid(
                "--train-eval-every requires --train-eval-limit to select a fixed in-sample subset"
                    .into(),
            )
            .into());
        }
        if result.train_eval_every == Some(0) {
            return Err(invalid("--train-eval-every must be positive".into()).into());
        }
        if result.evaluate_only && result.train_eval_every.is_some() {
            return Err(invalid(
                "--train-eval-every is a training-curve option and cannot be used with --evaluate-only".into(),
            )
            .into());
        }
        if result.evaluate_only && result.train_eval_limit.is_some() {
            return Err(invalid(
                "--train-eval-limit is an in-sample training diagnostic and cannot be used with --evaluate-only".into(),
            )
            .into());
        }
        if result.export_predictions.is_some() && !result.evaluate_only {
            return Err(invalid(
                "--export-predictions is allowed only with --evaluate-only; exports are selected-Dev evaluations, never training predictions".into(),
            )
            .into());
        }
        if result.diagnostic_gradients
            && (result.evaluate_only
                || result.input_mode != InputMode::Continuous
                || result.class_weighting != ClassWeighting::Uniform)
        {
            return Err(invalid(
                "--diagnostic-gradients requires training with continuous inputs and uniform class weighting so its raw six-class CE cotangent matches the actual batch objective".into(),
            )
            .into());
        }
        if let (Some(input), Some(output)) = (&result.checkpoint_in, &result.checkpoint_out) {
            if input == output {
                return Err(invalid(
                    "--checkpoint-in and --checkpoint-out must be different paths".into(),
                )
                .into());
            }
        }
        Ok(Some(result))
    }
}

fn validate_prediction_arguments(
    prediction_mode: bool,
    input_mode_explicit: bool,
    checkpoint_in_present: bool,
    checkpoint_out_present: bool,
    evaluate_only: bool,
    bins_explicit: bool,
    grid_explicit: bool,
    continuous_grid_explicit: bool,
    input_mode: InputMode,
) -> Result<(), io::Error> {
    if !prediction_mode {
        return Ok(());
    }
    if !input_mode_explicit {
        return Err(invalid(
            "--predict-image requires explicit --input-mode because checkpoints do not store preprocessing metadata".into(),
        ));
    }
    if !checkpoint_in_present {
        return Err(invalid("--predict-image requires --checkpoint-in".into()));
    }
    if !bins_explicit {
        return Err(invalid("--predict-image requires explicit --bins".into()));
    }
    match input_mode {
        InputMode::Discrete if !grid_explicit => {
            return Err(invalid(
                "--predict-image with discrete input requires explicit --grid".into(),
            ));
        }
        InputMode::Continuous if !continuous_grid_explicit => {
            return Err(invalid(
                "--predict-image with continuous input requires explicit --continuous-grid".into(),
            ));
        }
        _ => {}
    }
    if checkpoint_out_present {
        return Err(invalid(
            "--checkpoint-out is not allowed with --predict-image".into(),
        ));
    }
    if evaluate_only {
        return Err(invalid(
            "--evaluate-only cannot be combined with --predict-image".into(),
        ));
    }
    Ok(())
}

fn print_help() {
    println!(
        "bdd100k_weather --train-manifest PATH --dev-manifest PATH --image-root PATH [--input-mode discrete|continuous] [--continuous-grid N (continuous, 1..=6; default 4)] [--class-weighting uniform|sqrt-inverse|inverse-frequency (continuous only)] [--sampling balanced|natural] [--dev-sampling balanced|natural] [--train-limit N] [--dev-limit N] [--train-eval-limit N] [--train-eval-every N] [--epochs N] [--eval-every N] [--batch-size N] [--seed N] [--width N] [--slots N] [--pair-cap N] [--grid N] [--bins N] [--learning-rate FLOAT] [--checkpoint-in PATH] [--checkpoint-out NEW_PATH] [--diagnostic-gradients (continuous, uniform, training only)] [--evaluate-only [--export-predictions NEW.jsonl]]\n       bdd100k_weather --predict-image PATH --checkpoint-in PATH --input-mode discrete|continuous [--grid N] [--continuous-grid N] [--bins N]"
    );
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[derive(Debug, Clone)]
struct Sample {
    sample_id: String,
    image_path: PathBuf,
    label: usize,
    source_group_id: String,
    duplicate_group_id: String,
    sha256: String,
}

fn parse_csv_row(line: &str) -> Result<Vec<String>, io::Error> {
    let mut row = Vec::new();
    let mut field = String::new();
    let mut chars = line.chars().peekable();
    let mut quoted = false;
    while let Some(ch) = chars.next() {
        match (ch, quoted) {
            ('"', true) if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            ('"', _) => quoted = !quoted,
            (',', false) => row.push(std::mem::take(&mut field)),
            (value, _) => field.push(value),
        }
    }
    if quoted {
        return Err(invalid("unterminated quoted CSV field".into()));
    }
    row.push(field);
    Ok(row)
}

fn read_manifest(path: &Path, expected_split: &str) -> Result<Vec<Sample>, Box<dyn Error>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header = parse_csv_row(
        lines
            .next()
            .ok_or_else(|| invalid("empty manifest".into()))?,
    )?;
    let mut columns = BTreeMap::new();
    for (index, name) in header.iter().enumerate() {
        columns.insert(name.as_str(), index);
    }
    for required in [
        "dataset",
        "sample_id",
        "image_path",
        "label",
        "official_split",
        "comparison_split",
        "source_group_id",
        "duplicate_group_id",
        "sha256",
    ] {
        if !columns.contains_key(required) {
            return Err(invalid(format!("manifest missing column {required}")).into());
        }
    }
    let field = |row: &[String], name: &str| -> Result<String, io::Error> {
        let index = columns[name];
        row.get(index)
            .cloned()
            .ok_or_else(|| invalid(format!("row has no field {name}")))
    };
    let mut samples = Vec::new();
    let mut ids = BTreeSet::new();
    for (line_index, line) in lines.enumerate() {
        if line.is_empty() {
            continue;
        }
        let row = parse_csv_row(line.trim_end_matches('\r'))?;
        let line_no = line_index + 2;
        if field(&row, "dataset")? != "bdd100k" {
            return Err(invalid(format!("manifest row {line_no} is not bdd100k")).into());
        }
        let comparison_split = field(&row, "comparison_split")?;
        if comparison_split != expected_split {
            return Err(invalid(format!(
                "manifest row {line_no} says split {comparison_split}, expected {expected_split}"
            ))
            .into());
        }
        if field(&row, "official_split")? != "train" {
            return Err(invalid(format!(
                "manifest row {line_no} is not from the official train split"
            ))
            .into());
        }
        let label_name = field(&row, "label")?;
        let label = LABELS
            .iter()
            .position(|candidate| *candidate == label_name)
            .ok_or_else(|| {
                invalid(format!(
                    "manifest row {line_no} has invalid label {label_name}"
                ))
            })?;
        let sample_id = field(&row, "sample_id")?;
        if !ids.insert(sample_id.clone()) {
            return Err(invalid(format!("duplicate sample_id {sample_id}")).into());
        }
        let image_path = PathBuf::from(field(&row, "image_path")?);
        if image_path.as_os_str().is_empty()
            || image_path
                .components()
                .any(|component| !matches!(component, Component::Normal(_)))
            || image_path.components().next() != Some(Component::Normal("train".as_ref()))
        {
            return Err(invalid(format!(
                "manifest row {line_no} image path must be relative, stay under train/, and contain no traversal"
            ))
            .into());
        }
        samples.push(Sample {
            sample_id,
            image_path,
            label,
            source_group_id: field(&row, "source_group_id")?,
            duplicate_group_id: field(&row, "duplicate_group_id")?,
            sha256: field(&row, "sha256")?,
        });
    }
    if samples.is_empty() {
        return Err(invalid(format!("{} manifest has no rows", expected_split)).into());
    }
    Ok(samples)
}

fn validate_split_isolation(train: &[Sample], dev: &[Sample]) -> Result<(), io::Error> {
    let checks: [(&str, BTreeSet<&str>, BTreeSet<&str>); 4] = [
        (
            "sample_id",
            train
                .iter()
                .map(|sample| sample.sample_id.as_str())
                .collect(),
            dev.iter().map(|sample| sample.sample_id.as_str()).collect(),
        ),
        (
            "source_group_id",
            train
                .iter()
                .map(|sample| sample.source_group_id.as_str())
                .collect(),
            dev.iter()
                .map(|sample| sample.source_group_id.as_str())
                .collect(),
        ),
        (
            "duplicate_group_id",
            train
                .iter()
                .map(|sample| sample.duplicate_group_id.as_str())
                .collect(),
            dev.iter()
                .map(|sample| sample.duplicate_group_id.as_str())
                .collect(),
        ),
        (
            "sha256",
            train.iter().map(|sample| sample.sha256.as_str()).collect(),
            dev.iter().map(|sample| sample.sha256.as_str()).collect(),
        ),
    ];
    for (name, train_values, dev_values) in checks {
        if let Some(shared) = train_values.intersection(&dev_values).next() {
            return Err(invalid(format!("train/dev share {name} {shared}")));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let other = (self.next() % (index as u64 + 1)) as usize;
            values.swap(index, other);
        }
    }
}

pub(crate) fn shuffle_diagnostic_indices(order: &mut [usize], seed: u64) {
    Rng(seed).shuffle(order);
}

fn select_samples(
    samples: &[Sample],
    limit: usize,
    sampling: Sampling,
    seed: u64,
) -> Result<Vec<Sample>, io::Error> {
    let limit = limit.min(samples.len());
    let mut rng = Rng(seed);
    match sampling {
        Sampling::Natural => {
            let mut indices: Vec<usize> = (0..samples.len()).collect();
            rng.shuffle(&mut indices);
            Ok(indices[..limit]
                .iter()
                .map(|&index| samples[index].clone())
                .collect())
        }
        Sampling::Balanced => {
            let base = limit / LABELS.len();
            let extra = limit % LABELS.len();
            let mut selected = Vec::with_capacity(limit);
            for class in 0..LABELS.len() {
                let mut class_samples: Vec<Sample> = samples
                    .iter()
                    .filter(|sample| sample.label == class)
                    .cloned()
                    .collect();
                rng.shuffle(&mut class_samples);
                let quota = base + usize::from(class < extra);
                if class_samples.len() < quota {
                    return Err(invalid(format!(
                        "balanced sampling requested {quota} {} images but split contains {}",
                        LABELS[class],
                        class_samples.len()
                    )));
                }
                selected.extend_from_slice(&class_samples[..quota]);
            }
            rng.shuffle(&mut selected);
            Ok(selected)
        }
    }
}

fn class_counts(samples: &[Sample]) -> Vec<Value> {
    LABELS
        .iter()
        .enumerate()
        .map(|(label, name)| {
            json!({"label":name,"count":samples.iter().filter(|sample| sample.label == label).count()})
        })
        .collect()
}

fn manifest_class_counts(samples: &[Sample]) -> [usize; 6] {
    let mut counts = [0usize; 6];
    for sample in samples {
        counts[sample.label] += 1;
    }
    counts
}

fn class_weights_from_train_counts(
    train_counts: &[usize; 6],
    weighting: ClassWeighting,
) -> Result<Vec<f64>, io::Error> {
    match weighting {
        ClassWeighting::Uniform => Ok(vec![1.0; LABELS.len()]),
        ClassWeighting::SqrtInverse => {
            let total: usize = train_counts.iter().sum();
            if total == 0 {
                return Err(invalid(
                    "cannot compute class weights from an empty train manifest".into(),
                ));
            }
            if let Some((label, _)) = train_counts
                .iter()
                .enumerate()
                .find(|(_, count)| **count == 0)
            {
                return Err(invalid(format!(
                    "cannot compute sqrt-inverse weighting: train manifest has zero examples for {}",
                    LABELS[label]
                )));
            }
            let raw: Vec<f64> = train_counts
                .iter()
                .map(|count| 1.0 / (*count as f64).sqrt())
                .collect();
            let train_sample_weighted_mean = train_counts
                .iter()
                .zip(&raw)
                .map(|(count, weight)| *count as f64 * weight)
                .sum::<f64>()
                / total as f64;
            Ok(raw
                .into_iter()
                .map(|weight| weight / train_sample_weighted_mean)
                .collect())
        }
        ClassWeighting::InverseFrequency => {
            let total: usize = train_counts.iter().sum();
            if total == 0 {
                return Err(invalid(
                    "cannot compute class weights from an empty train manifest".into(),
                ));
            }
            if let Some((label, _)) = train_counts
                .iter()
                .enumerate()
                .find(|(_, count)| **count == 0)
            {
                return Err(invalid(format!(
                    "cannot compute inverse-frequency weighting: train manifest has zero examples for {}",
                    LABELS[label]
                )));
            }
            let total = total as f64;
            let class_count = LABELS.len() as f64;
            Ok(train_counts
                .iter()
                .map(|count| total / (class_count * *count as f64))
                .collect())
        }
    }
}

fn decode_jpeg(path: &Path) -> Result<(usize, usize, PixelFormat, Vec<u8>), Box<dyn Error>> {
    decode_jpeg_bytes(&fs::read(path)?)
        .map_err(|error| invalid(format!("could not decode {}: {error}", path.display())).into())
}

fn decode_jpeg_bytes(bytes: &[u8]) -> Result<(usize, usize, PixelFormat, Vec<u8>), Box<dyn Error>> {
    let mut decoder = Decoder::new(Cursor::new(bytes));
    let pixels = decoder.decode()?;
    let info = decoder
        .info()
        .ok_or_else(|| invalid("JPEG metadata missing after decode".into()))?;
    Ok((
        usize::from(info.width),
        usize::from(info.height),
        info.pixel_format,
        pixels,
    ))
}

fn image_tokens(
    width: usize,
    height: usize,
    format: PixelFormat,
    pixels: &[u8],
    grid: usize,
    bins: usize,
) -> Result<Vec<usize>, io::Error> {
    if width == 0 || height == 0 || grid == 0 || grid > width || grid > height || bins < 2 {
        return Err(invalid(
            "image dimensions, grid and bins must be positive".into(),
        ));
    }
    let channels = match format {
        PixelFormat::RGB24 => 3,
        PixelFormat::L8 => 1,
        other => {
            return Err(invalid(format!(
                "unsupported JPEG pixel format {other:?}; only RGB24 and L8 are accepted"
            )));
        }
    };
    let expected = width
        .checked_mul(height)
        .and_then(|count| count.checked_mul(channels))
        .ok_or_else(|| invalid("decoded image dimensions overflow".into()))?;
    if pixels.len() != expected {
        return Err(invalid(format!(
            "decoded JPEG buffer length {} does not match expected {expected}",
            pixels.len()
        )));
    }
    let mut tokens = Vec::with_capacity(grid * grid * 3);
    for grid_y in 0..grid {
        let top = grid_y * height / grid;
        let bottom = ((grid_y + 1) * height / grid).max(top + 1).min(height);
        for grid_x in 0..grid {
            let left = grid_x * width / grid;
            let right = ((grid_x + 1) * width / grid).max(left + 1).min(width);
            let pixel_count = (bottom - top) * (right - left);
            for rgb_channel in 0..3 {
                let mut sum = 0u64;
                for y in top..bottom {
                    for x in left..right {
                        let offset = (y * width + x) * channels;
                        let channel_value = match format {
                            PixelFormat::RGB24 => u64::from(pixels[offset + rgb_channel]),
                            PixelFormat::L8 => u64::from(pixels[offset]),
                            _ => unreachable!("unsupported pixel formats were rejected above"),
                        };
                        sum += channel_value;
                    }
                }
                let mean = (sum / pixel_count as u64).min(255) as usize;
                let channel_bin = mean * bins / 256;
                tokens.push(IMAGE_TOKEN_BASE + rgb_channel * bins + channel_bin);
            }
        }
    }
    Ok(tokens)
}

#[derive(Debug, Clone)]
struct Example {
    tokens: Vec<usize>,
    label: usize,
    continuous_features: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
struct PreparedImageInput {
    tokens: Vec<usize>,
    continuous_features: Option<Vec<f64>>,
    original_width: usize,
    original_height: usize,
}

fn encode_image_pixels(
    width: usize,
    height: usize,
    format: PixelFormat,
    pixels: &[u8],
    input_mode: InputMode,
    grid: usize,
    continuous_grid: usize,
    bins: usize,
) -> Result<(Vec<usize>, Option<Vec<f64>>), io::Error> {
    match input_mode {
        InputMode::Discrete => {
            let mut tokens = vec![BOS_ID];
            tokens.extend(image_tokens(width, height, format, pixels, grid, bins)?);
            tokens.push(IMAGE_TOKEN_BASE + 3 * bins);
            Ok((tokens, None))
        }
        InputMode::Continuous => {
            let (tokens, features) = encode_continuous_features(
                width,
                height,
                format,
                pixels,
                continuous_grid,
                vocab_size(bins),
            )?;
            Ok((tokens, Some(features)))
        }
    }
}

fn prepare_image_bytes(
    bytes: &[u8],
    input_mode: InputMode,
    grid: usize,
    continuous_grid: usize,
    bins: usize,
) -> Result<PreparedImageInput, Box<dyn Error>> {
    let (original_width, original_height, format, pixels) = decode_jpeg_bytes(bytes)?;
    let (tokens, continuous_features) = encode_image_pixels(
        original_width,
        original_height,
        format,
        &pixels,
        input_mode,
        grid,
        continuous_grid,
        bins,
    )?;
    Ok(PreparedImageInput {
        tokens,
        continuous_features,
        original_width,
        original_height,
    })
}

fn load_examples(
    samples: &[Sample],
    image_root: &Path,
    train_root: &Path,
    input_mode: InputMode,
    grid: usize,
    continuous_grid: usize,
    bins: usize,
) -> Result<Vec<Example>, Box<dyn Error>> {
    let mut examples = Vec::with_capacity(samples.len());
    for sample in samples {
        let path = fs::canonicalize(image_root.join(&sample.image_path))?;
        if !path.starts_with(train_root) {
            return Err(invalid(format!(
                "{} image resolves outside the official train image directory",
                sample.sample_id
            ))
            .into());
        }
        let (width, height, format, pixels) = decode_jpeg(&path)
            .map_err(|error| invalid(format!("{}: {error}", sample.sample_id)))?;
        let (tokens, continuous_features) = encode_image_pixels(
            width,
            height,
            format,
            &pixels,
            input_mode,
            grid,
            continuous_grid,
            bins,
        )?;
        examples.push(Example {
            tokens,
            label: sample.label,
            continuous_features,
        });
    }
    Ok(examples)
}

/// A minimal view of the same continuous RGB-patch inputs consumed by the
/// General CRA runner. Other Rust diagnostic binaries may import this file as
/// a module and reuse both this split-safe loader and the exact CRA image
/// preprocessing instead of implementing a second resize path.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct DiagnosticExample {
    pub(crate) sample_id: String,
    pub(crate) label: usize,
    /// Flattened row-major [4, 4, 48] RGB patch features, after the CRA
    /// runner's area resize, [0,1] normalization, and 1/sqrt(48) scaling.
    pub(crate) features: Vec<f64>,
}

fn flatten_continuous_diagnostic_examples(
    samples: &[Sample],
    examples: &[Example],
) -> Result<Vec<DiagnosticExample>, Box<dyn Error>> {
    if samples.len() != examples.len() {
        return Err(invalid("diagnostic sample/feature counts do not match".into()).into());
    }
    samples
        .iter()
        .zip(examples)
        .map(|(sample, example)| {
            let features = example.continuous_features.as_ref().ok_or_else(|| {
                invalid("continuous diagnostic example is missing patch features".into())
            })?;
            let vocab = vocab_size(16);
            let expected = (1 + CONTINUOUS_GRID * CONTINUOUS_GRID + 1) * vocab;
            if features.len() != expected {
                return Err(invalid(format!(
                    "continuous feature length {} differs from expected {expected}",
                    features.len()
                ))
                .into());
            }
            let mut flattened =
                Vec::with_capacity(CONTINUOUS_GRID * CONTINUOUS_GRID * CONTINUOUS_PATCH_FEATURES);
            for patch in 0..CONTINUOUS_GRID * CONTINUOUS_GRID {
                let row_start = (patch + 1) * vocab + IMAGE_TOKEN_BASE;
                flattened
                    .extend_from_slice(&features[row_start..row_start + CONTINUOUS_PATCH_FEATURES]);
            }
            Ok(DiagnosticExample {
                sample_id: sample.sample_id.clone(),
                label: sample.label,
                features: flattened,
            })
        })
        .collect()
}

#[allow(dead_code)]
pub(crate) fn load_balanced_continuous_diagnostic(
    train_manifest_path: &Path,
    dev_manifest_path: &Path,
    image_root_path: &Path,
    train_limit: usize,
    dev_limit: usize,
    seed: u64,
) -> Result<(Vec<DiagnosticExample>, Vec<DiagnosticExample>), Box<dyn Error>> {
    if train_limit < LABELS.len() || dev_limit < LABELS.len() {
        return Err(invalid("diagnostic train/dev limits must be at least six".into()).into());
    }
    let train_manifest = read_manifest(train_manifest_path, "train")?;
    let dev_manifest = read_manifest(dev_manifest_path, "dev")?;
    validate_split_isolation(&train_manifest, &dev_manifest)?;
    let train_samples = select_samples(&train_manifest, train_limit, Sampling::Balanced, seed)?;
    let dev_samples = select_samples(
        &dev_manifest,
        dev_limit,
        Sampling::Balanced,
        seed ^ 0xa5a5_5a5a,
    )?;
    let image_root = fs::canonicalize(image_root_path)?;
    let train_root = fs::canonicalize(image_root.join("train"))?;
    if train_root != image_root.join("train") {
        return Err(
            invalid("image_root/train must be a real directory, not a symlink".into()).into(),
        );
    }
    let train = load_examples(
        &train_samples,
        &image_root,
        &train_root,
        InputMode::Continuous,
        CONTINUOUS_GRID,
        CONTINUOUS_GRID,
        16,
    )?;
    let dev = load_examples(
        &dev_samples,
        &image_root,
        &train_root,
        InputMode::Continuous,
        CONTINUOUS_GRID,
        CONTINUOUS_GRID,
        16,
    )?;
    Ok((
        flatten_continuous_diagnostic_examples(&train_samples, &train)?,
        flatten_continuous_diagnostic_examples(&dev_samples, &dev)?,
    ))
}

/// Load deterministic natural-distribution samples from the frozen Train and
/// Dev manifests with CRA's continuous RGB preprocessing. When both limits
/// cover their manifests, every row is used exactly once; seed-derived order
/// matches the main runner's natural sampler.
#[allow(dead_code)]
pub(crate) fn load_natural_continuous_diagnostic(
    train_manifest_path: &Path,
    dev_manifest_path: &Path,
    image_root_path: &Path,
    train_limit: usize,
    dev_limit: usize,
    seed: u64,
) -> Result<(Vec<DiagnosticExample>, Vec<DiagnosticExample>), Box<dyn Error>> {
    let train_manifest = read_manifest(train_manifest_path, "train")?;
    let dev_manifest = read_manifest(dev_manifest_path, "dev")?;
    validate_split_isolation(&train_manifest, &dev_manifest)?;
    let train_samples = select_samples(&train_manifest, train_limit, Sampling::Natural, seed)?;
    let dev_samples = select_samples(
        &dev_manifest,
        dev_limit,
        Sampling::Natural,
        seed ^ 0xa5a5_5a5a,
    )?;

    let image_root = fs::canonicalize(image_root_path)?;
    let train_root = fs::canonicalize(image_root.join("train"))?;
    if train_root != image_root.join("train") {
        return Err(
            invalid("image_root/train must be a real directory, not a symlink".into()).into(),
        );
    }
    let train = load_examples(
        &train_samples,
        &image_root,
        &train_root,
        InputMode::Continuous,
        CONTINUOUS_GRID,
        CONTINUOUS_GRID,
        16,
    )?;
    let dev = load_examples(
        &dev_samples,
        &image_root,
        &train_root,
        InputMode::Continuous,
        CONTINUOUS_GRID,
        CONTINUOUS_GRID,
        16,
    )?;
    Ok((
        flatten_continuous_diagnostic_examples(&train_samples, &train)?,
        flatten_continuous_diagnostic_examples(&dev_samples, &dev)?,
    ))
}

/// Load every image from the frozen Dev manifest with the same continuous
/// image encoder used by CRA. This bridge is intended for read-only
/// diagnostics such as evaluating a separately trained MLP; it never samples
/// or loads training images, but reads the train manifest to retain the
/// existing split-isolation check.
#[allow(dead_code)]
pub(crate) fn load_natural_continuous_dev_diagnostic(
    train_manifest_path: &Path,
    dev_manifest_path: &Path,
    image_root_path: &Path,
) -> Result<Vec<DiagnosticExample>, Box<dyn Error>> {
    let train_manifest = read_manifest(train_manifest_path, "train")?;
    let dev_manifest = read_manifest(dev_manifest_path, "dev")?;
    validate_split_isolation(&train_manifest, &dev_manifest)?;

    let image_root = fs::canonicalize(image_root_path)?;
    let train_root = fs::canonicalize(image_root.join("train"))?;
    if train_root != image_root.join("train") {
        return Err(
            invalid("image_root/train must be a real directory, not a symlink".into()).into(),
        );
    }
    let examples = load_examples(
        &dev_manifest,
        &image_root,
        &train_root,
        InputMode::Continuous,
        CONTINUOUS_GRID,
        CONTINUOUS_GRID,
        16,
    )?;
    flatten_continuous_diagnostic_examples(&dev_manifest, &examples)
}

fn resize_area_rgb_square(
    width: usize,
    height: usize,
    format: PixelFormat,
    pixels: &[u8],
    output_size: usize,
) -> Result<Vec<f64>, io::Error> {
    if width == 0 || height == 0 || output_size == 0 {
        return Err(invalid(
            "continuous image and resize dimensions must be positive".into(),
        ));
    }
    let channels = match format {
        PixelFormat::RGB24 => 3,
        PixelFormat::L8 => 1,
        other => {
            return Err(invalid(format!(
                "continuous mode does not support JPEG format {other:?}"
            )));
        }
    };
    let expected = width
        .checked_mul(height)
        .and_then(|count| count.checked_mul(channels))
        .ok_or_else(|| invalid("decoded image dimensions overflow".into()))?;
    if pixels.len() != expected {
        return Err(invalid(format!(
            "decoded JPEG buffer length {} does not match expected {expected}",
            pixels.len()
        )));
    }

    let mut resized = vec![0.0; output_size * output_size * 3];
    let source_scale_y = height as f64 / output_size as f64;
    let source_scale_x = width as f64 / output_size as f64;
    for output_y in 0..output_size {
        let y0 = output_y as f64 * source_scale_y;
        let y1 = (output_y + 1) as f64 * source_scale_y;
        for output_x in 0..output_size {
            let x0 = output_x as f64 * source_scale_x;
            let x1 = (output_x + 1) as f64 * source_scale_x;
            let mut weighted = [0.0; 3];
            let mut total_weight = 0.0;
            let first_y = y0.floor() as usize;
            let last_y = (y1.ceil() as usize).min(height);
            let first_x = x0.floor() as usize;
            let last_x = (x1.ceil() as usize).min(width);
            for source_y in first_y..last_y {
                let weight_y = (y1.min((source_y + 1) as f64) - y0.max(source_y as f64)).max(0.0);
                for source_x in first_x..last_x {
                    let weight_x =
                        (x1.min((source_x + 1) as f64) - x0.max(source_x as f64)).max(0.0);
                    let weight = weight_x * weight_y;
                    if weight == 0.0 {
                        continue;
                    }
                    let offset = (source_y * width + source_x) * channels;
                    for channel in 0..3 {
                        let value = match format {
                            PixelFormat::RGB24 => pixels[offset + channel],
                            PixelFormat::L8 => pixels[offset],
                            _ => unreachable!("unsupported formats were rejected above"),
                        };
                        weighted[channel] += f64::from(value) * weight;
                    }
                    total_weight += weight;
                }
            }
            if total_weight <= 0.0 {
                return Err(invalid(
                    "area resize produced an empty source region".into(),
                ));
            }
            let output_offset = (output_y * output_size + output_x) * 3;
            for channel in 0..3 {
                resized[output_offset + channel] = weighted[channel] / total_weight / 255.0;
            }
        }
    }
    Ok(resized)
}

fn encode_continuous_features(
    width: usize,
    height: usize,
    format: PixelFormat,
    pixels: &[u8],
    grid: usize,
    vocab: usize,
) -> Result<(Vec<usize>, Vec<f64>), io::Error> {
    if !(1..=6).contains(&grid) {
        return Err(invalid("continuous patch grid must be in 1..=6".into()));
    }
    if vocab != 56 || CONTINUOUS_PATCH_FEATURES + 8 != vocab {
        return Err(invalid(
            "continuous mode requires the 56-token vocabulary".into(),
        ));
    }
    let image_size = grid * CONTINUOUS_PATCH_SIDE;
    let resized = resize_area_rgb_square(width, height, format, pixels, image_size)?;
    let query_position = 1 + grid * grid;
    let sequence_len = query_position + 1;
    let query_id = class_token_base(16) - 1;
    let mut tokens = vec![0usize; sequence_len];
    tokens[0] = BOS_ID;
    tokens[query_position] = query_id;
    let mut features = vec![0.0; sequence_len * vocab];
    features[CONTINUOUS_BOS_FEATURE] = 1.0;
    for patch_y in 0..grid {
        for patch_x in 0..grid {
            let patch_index = patch_y * grid + patch_x;
            let feature_row = 1 + patch_index;
            for pixel_y in 0..CONTINUOUS_PATCH_SIDE {
                for pixel_x in 0..CONTINUOUS_PATCH_SIDE {
                    let pixel_index = pixel_y * CONTINUOUS_PATCH_SIDE + pixel_x;
                    let image_y = patch_y * CONTINUOUS_PATCH_SIDE + pixel_y;
                    let image_x = patch_x * CONTINUOUS_PATCH_SIDE + pixel_x;
                    let image_offset = (image_y * image_size + image_x) * 3;
                    for channel in 0..3 {
                        let feature_column = IMAGE_TOKEN_BASE + channel * 16 + pixel_index;
                        features[feature_row * vocab + feature_column] =
                            resized[image_offset + channel] * CONTINUOUS_PATCH_SCALE;
                    }
                }
            }
        }
    }
    features[query_position * vocab + CONTINUOUS_QUERY_FEATURE] = 1.0;
    Ok((tokens, features))
}

fn continuous_feature_tensor(
    examples: &[Example],
    vocab: usize,
    include_target_row: bool,
) -> Result<Tensor, Box<dyn Error>> {
    if examples.is_empty() {
        return Err(invalid("continuous feature batch cannot be empty".into()).into());
    }
    let input_len = examples[0].tokens.len();
    if examples
        .iter()
        .any(|example| example.tokens.len() != input_len)
    {
        return Err(
            invalid("continuous feature batch must have a uniform sequence length".into()).into(),
        );
    }
    let sequence_len = input_len + usize::from(include_target_row);
    let mut data = Vec::with_capacity(examples.len() * sequence_len * vocab);
    for example in examples {
        let features = example.continuous_features.as_ref().ok_or_else(|| {
            invalid("continuous mode example is missing its feature vectors".into())
        })?;
        if features.len() != input_len * vocab {
            return Err(invalid(format!(
                "continuous feature buffer has {} values; expected {}",
                features.len(),
                input_len * vocab
            ))
            .into());
        }
        data.extend_from_slice(features);
        if include_target_row {
            data.resize(data.len() + vocab, 0.0);
        }
    }
    Ok(Tensor::from_vec(
        vec![examples.len(), sequence_len, vocab],
        data,
    )?)
}

fn class_token_base(bins: usize) -> usize {
    IMAGE_TOKEN_BASE + 3 * bins + 1
}

fn vocab_size(bins: usize) -> usize {
    class_token_base(bins) + LABELS.len()
}

fn record_class_prediction(
    confusion: &mut [[usize; LABELS.len()]; LABELS.len()],
    conditional_ce_sums: &mut [f64; LABELS.len()],
    true_label: usize,
    predicted_label: usize,
    conditional_ce: f64,
) {
    confusion[true_label][predicted_label] += 1;
    conditional_ce_sums[true_label] += conditional_ce;
}

fn conditional_ce_metrics_by_class(
    confusion: &[[usize; LABELS.len()]; LABELS.len()],
    conditional_ce_sums: &[f64; LABELS.len()],
) -> Vec<Value> {
    LABELS
        .iter()
        .enumerate()
        .map(|(class, label)| {
            let support: usize = confusion[class].iter().sum();
            let mean_conditional_ce =
                (support > 0).then_some(conditional_ce_sums[class] / support as f64);
            json!({
                "label":label,
                "support":support,
                "mean_conditional_ce":mean_conditional_ce
            })
        })
        .collect()
}

fn stable_class_probabilities(class_logits: &[f64]) -> Result<[f64; LABELS.len()], io::Error> {
    if class_logits.len() != LABELS.len() {
        return Err(invalid(format!(
            "expected {} class logits, got {}",
            LABELS.len(),
            class_logits.len()
        )));
    }
    if class_logits.iter().any(|value| !value.is_finite()) {
        return Err(invalid("class logits must all be finite".into()));
    }
    let maximum = class_logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let exponentials: Vec<f64> = class_logits
        .iter()
        .map(|value| (value - maximum).exp())
        .collect();
    let denominator: f64 = exponentials.iter().sum();
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(invalid("class softmax denominator is invalid".into()));
    }
    Ok(std::array::from_fn(|class| {
        exponentials[class] / denominator
    }))
}

fn predict_prepared_image(
    trainer: &Trainer,
    prepared: &PreparedImageInput,
    input_mode: InputMode,
    grid: usize,
    continuous_grid: usize,
    bins: usize,
    checkpoint_path: &Path,
) -> Result<Value, Box<dyn Error>> {
    let vocab = vocab_size(bins);
    let actual = trainer.model().config();
    let expected = LmConfig::new(
        vocab,
        actual.width,
        actual.slots,
        actual.pair_cap,
        actual.max_tokens,
    )?;
    validate_checkpoint_compatibility(trainer, &expected, prepared.tokens.len())?;
    if let Some(features) = &prepared.continuous_features {
        if features.len() != prepared.tokens.len() * vocab {
            return Err(invalid(format!(
                "continuous image features have {} values; expected {}",
                features.len(),
                prepared.tokens.len() * vocab
            ))
            .into());
        }
    }
    let sequence_len = prepared.tokens.len();
    let token_batch = TokenBatch::from_i64(
        vec![1, sequence_len],
        prepared.tokens.iter().map(|&token| token as i64).collect(),
        None,
    )?;
    let forward = match input_mode {
        InputMode::Discrete => trainer.model().forward_low_memory(&token_batch)?,
        InputMode::Continuous => {
            let features = Tensor::from_vec(
                vec![1, sequence_len, vocab],
                prepared
                    .continuous_features
                    .as_ref()
                    .ok_or_else(|| invalid("continuous image is missing features".into()))?
                    .clone(),
            )?;
            trainer
                .model()
                .forward_continuous_low_memory(&token_batch, &features)?
        }
    };
    let query_position = sequence_len - 1;
    let offset = query_position * vocab;
    let full_logits = &forward.logits().data()[offset..offset + vocab];
    let class_base = class_token_base(bins);
    let class_logits: [f64; LABELS.len()] =
        std::array::from_fn(|class| full_logits[class_base + class]);
    let probabilities = stable_class_probabilities(&class_logits)?;
    let predicted = top_class_index(&class_logits);
    let class_probabilities: Vec<Value> = LABELS
        .iter()
        .enumerate()
        .map(|(class, label)| {
            json!({
                "label":label,
                "token_id":class_base + class,
                "probability":probabilities[class]
            })
        })
        .collect();
    let class_logits_report: Vec<Value> = LABELS
        .iter()
        .enumerate()
        .map(|(class, label)| json!({"label":label,"logit":class_logits[class]}))
        .collect();
    let (grid_kind, reported_grid, input_resolution) = match input_mode {
        InputMode::Discrete => ("quantized_token_grid", grid, [grid, grid]),
        InputMode::Continuous => (
            "continuous_patch_grid",
            continuous_grid,
            [continuous_grid * CONTINUOUS_PATCH_SIDE; 2],
        ),
    };
    Ok(json!({
        "schema":"cra-bdd100k-single-image-prediction-v1",
        "result_kind":"single_image_prediction_not_benchmark_score",
        "predicted_class":LABELS[predicted],
        "predicted_class_index":predicted,
        "predicted_class_probability":probabilities[predicted],
        "conditional_class_probabilities":class_probabilities,
        "conditional_class_logits":class_logits_report,
        "checkpoint":{"path":checkpoint_path,"step":trainer.step_count(),"dimensions":{"vocab_size":actual.vocab_size,"width":actual.width,"slots":actual.slots,"pair_cap":actual.pair_cap,"max_tokens":actual.max_tokens,"layers":trainer.model().layer_count(),"rounds":trainer.model().round_count()}},
        "input":{"mode":input_mode.as_str(),"grid_kind":grid_kind,"grid":reported_grid,"original_resolution":[prepared.original_width,prepared.original_height],"model_input_resolution":input_resolution,"sequence_tokens":sequence_len,"query_position":query_position},
        "preprocessing_warning":"The checkpoint does not store preprocessing semantics. The caller supplied input-mode/grid/bins; they must match the training preprocessing. Shape compatibility alone does not establish semantic compatibility.",
        "data_usage":{"train_manifest_read":false,"dev_manifest_read":false,"ground_truth_label_read":false,"training_performed":false,"optimizer_updated":false},
        "scope_limit":"This is a single supplied-image prediction, not a benchmark score; no accuracy, calibration, or dataset-split claim is made."
    }))
}

fn run_prediction(args: &Args, image_path: &Path) -> Result<(), Box<dyn Error>> {
    let image_path = fs::canonicalize(image_path)?;
    let checkpoint_path = args
        .checkpoint_in
        .as_ref()
        .ok_or_else(|| invalid("--predict-image requires --checkpoint-in".into()))?;
    let trainer = Trainer::load_checkpoint(checkpoint_path)?;
    let bytes = fs::read(&image_path)?;
    let prepared = prepare_image_bytes(
        &bytes,
        args.input_mode,
        args.grid,
        args.continuous_grid,
        args.bins,
    )?;
    let mut report = predict_prepared_image(
        &trainer,
        &prepared,
        args.input_mode,
        args.grid,
        args.continuous_grid,
        args.bins,
        checkpoint_path,
    )?;
    report["image_path"] = json!(image_path);
    println!("{report}");
    Ok(())
}

fn top_class_index(class_logits: &[f64; LABELS.len()]) -> usize {
    (0..LABELS.len())
        .max_by(|&left, &right| class_logits[left].total_cmp(&class_logits[right]))
        .expect("the six-class label set is non-empty")
}

fn subtract_class_bias(
    class_logits: &[f64; LABELS.len()],
    class_bias: &[f64; LABELS.len()],
) -> [f64; LABELS.len()] {
    std::array::from_fn(|class| class_logits[class] - class_bias[class])
}

fn class_recall_metrics(confusion: &[[usize; LABELS.len()]; LABELS.len()]) -> Vec<Value> {
    LABELS
        .iter()
        .enumerate()
        .map(|(class, label)| {
            let support: usize = confusion[class].iter().sum();
            let recall = (support > 0).then_some(confusion[class][class] as f64 / support as f64);
            json!({"label":label,"support":support,"recall":recall})
        })
        .collect()
}

fn accumulate_class_score_sums(
    true_label: usize,
    probabilities: &[f64; LABELS.len()],
    class_logits: &[f64; LABELS.len()],
    probability_sums: &mut [[f64; LABELS.len()]; LABELS.len()],
    logit_sums: &mut [[f64; LABELS.len()]; LABELS.len()],
) {
    for class in 0..LABELS.len() {
        probability_sums[true_label][class] += probabilities[class];
        logit_sums[true_label][class] += class_logits[class];
    }
}

fn mean_score_matrix_by_true_label(
    confusion: &[[usize; LABELS.len()]; LABELS.len()],
    score_sums: &[[f64; LABELS.len()]; LABELS.len()],
) -> Vec<Value> {
    (0..LABELS.len())
        .map(|true_label| {
            let support: usize = confusion[true_label].iter().sum();
            if support == 0 {
                Value::Null
            } else {
                json!(score_sums[true_label].map(|sum| sum / support as f64))
            }
        })
        .collect()
}

fn lm_head_class_bias_by_label(bias: &[f64], class_base: usize) -> Result<Vec<Value>, io::Error> {
    let end = class_base + LABELS.len();
    if bias.len() < end {
        return Err(invalid(format!(
            "lm_head.bias has {} entries; class range ends at {end}",
            bias.len()
        )));
    }
    if bias[class_base..end].iter().any(|value| !value.is_finite()) {
        return Err(invalid("lm_head class biases must all be finite".into()));
    }
    Ok(LABELS
        .iter()
        .enumerate()
        .map(|(class, label)| {
            json!({
                "label":label,
                "token_id":class_base + class,
                "bias":bias[class_base + class]
            })
        })
        .collect())
}

fn evaluate(
    trainer: &Trainer,
    examples: &[Example],
    batch_size: usize,
    vocab: usize,
    bins: usize,
    input_mode: InputMode,
) -> Result<Value, Box<dyn Error>> {
    Ok(evaluate_with_records(trainer, examples, batch_size, vocab, bins, input_mode, None)?.0)
}

fn evaluate_with_records(
    trainer: &Trainer,
    examples: &[Example],
    batch_size: usize,
    vocab: usize,
    bins: usize,
    input_mode: InputMode,
    sample_metadata: Option<&[Sample]>,
) -> Result<(Value, Vec<Value>), Box<dyn Error>> {
    if examples.is_empty() {
        return Err(invalid("evaluation set cannot be empty".into()).into());
    }
    if sample_metadata.is_some_and(|samples| samples.len() != examples.len()) {
        return Err(
            invalid("evaluation sample metadata length does not match examples".into()).into(),
        );
    }
    let base = class_token_base(bins);
    let query_position = examples[0].tokens.len() - 1;
    let mut confusion = [[0usize; LABELS.len()]; LABELS.len()];
    let mut conditional_ce_sums = [0.0; LABELS.len()];
    let mut conditional_probability_sums = [[0.0; LABELS.len()]; LABELS.len()];
    let mut class_logit_sums = [[0.0; LABELS.len()]; LABELS.len()];
    let head_bias = trainer
        .model()
        .weights()
        .tensor("lm_head.bias")
        .ok_or_else(|| invalid("model is missing lm_head.bias".into()))?;
    let class_bias_by_label = lm_head_class_bias_by_label(head_bias.data(), base)?;
    let class_bias: [f64; LABELS.len()] =
        std::array::from_fn(|class| head_bias.data()[base + class]);
    let mut conditional_ce = 0.0;
    let mut full_vocab_ce = 0.0;
    let mut non_class_top1 = 0usize;
    let mut full_vocab_correct = 0usize;
    let mut supported_f1_sum = 0.0;
    let mut supported_class_count = 0usize;
    let mut bias_subtracted_confusion = [[0usize; LABELS.len()]; LABELS.len()];
    let mut predictions = Vec::with_capacity(sample_metadata.map_or(0, <[Sample]>::len));
    let mut global_index = 0usize;
    for chunk in examples.chunks(batch_size) {
        let seq_len = chunk[0].tokens.len();
        let flat: Vec<i64> = chunk
            .iter()
            .flat_map(|example| example.tokens.iter().map(|&token| token as i64))
            .collect();
        let batch = TokenBatch::from_i64(vec![chunk.len(), seq_len], flat, None)?;
        let forward = match input_mode {
            InputMode::Discrete => trainer.model().forward_low_memory(&batch)?,
            InputMode::Continuous => {
                let features = continuous_feature_tensor(chunk, vocab, false)?;
                trainer
                    .model()
                    .forward_continuous_low_memory(&batch, &features)?
            }
        };
        for (row, example) in chunk.iter().enumerate() {
            let offset = (row * seq_len + query_position) * vocab;
            let scores = &forward.logits().data()[offset..offset + vocab];
            let target = base + example.label;
            full_vocab_ce += cross_entropy(scores, target);
            let class_logits: [f64; LABELS.len()] =
                std::array::from_fn(|class| scores[base + class]);
            let class_probabilities = stable_class_probabilities(&class_logits)?;
            let example_conditional_ce = cross_entropy(&class_logits, example.label);
            conditional_ce += example_conditional_ce;
            let top1 = (0..vocab)
                .max_by(|&left, &right| scores[left].total_cmp(&scores[right]))
                .unwrap();
            if top1 == target {
                full_vocab_correct += 1;
            }
            if !(base..base + LABELS.len()).contains(&top1) {
                non_class_top1 += 1;
            }
            let prediction = top_class_index(&class_logits);
            if let Some(samples) = sample_metadata {
                let sample = &samples[global_index];
                predictions.push(json!({
                    "schema":"cra-bdd100k-dev-prediction-v1",
                    "record_type":"selected_dev_prediction",
                    "split":"dev",
                    "evaluation_scope":"selected_dev_only",
                    "training_predictions":false,
                    "sealed_eval_used":false,
                    "sample_id":sample.sample_id,
                    "true_label":LABELS[example.label],
                    "true_label_index":example.label,
                    "predicted_label":LABELS[prediction],
                    "predicted_label_index":prediction,
                    "class_probabilities":LABELS.iter().enumerate().map(|(class, label)| json!({
                        "label":label,
                        "token_id":base + class,
                        "probability":class_probabilities[class]
                    })).collect::<Vec<_>>()
                }));
            }
            record_class_prediction(
                &mut confusion,
                &mut conditional_ce_sums,
                example.label,
                prediction,
                example_conditional_ce,
            );
            let no_class_bias_logits = subtract_class_bias(&class_logits, &class_bias);
            let no_bias_prediction = top_class_index(&no_class_bias_logits);
            bias_subtracted_confusion[example.label][no_bias_prediction] += 1;
            accumulate_class_score_sums(
                example.label,
                &class_probabilities,
                &class_logits,
                &mut conditional_probability_sums,
                &mut class_logit_sums,
            );
            global_index += 1;
        }
    }
    let total = examples.len();
    let correct: usize = (0..LABELS.len()).map(|class| confusion[class][class]).sum();
    let mut f1_sum = 0.0;
    let mut per_class = Vec::with_capacity(LABELS.len());
    for class in 0..LABELS.len() {
        let tp = confusion[class][class] as f64;
        let support: usize = confusion[class].iter().sum();
        let predicted: usize = (0..LABELS.len()).map(|truth| confusion[truth][class]).sum();
        let precision = if predicted == 0 {
            0.0
        } else {
            tp / predicted as f64
        };
        let recall = if support == 0 {
            0.0
        } else {
            tp / support as f64
        };
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        f1_sum += f1;
        if support > 0 {
            supported_f1_sum += f1;
            supported_class_count += 1;
        }
        per_class.push(json!({
            "label":LABELS[class],
            "support":support,
            "predicted":predicted,
            "precision":precision,
            "recall":recall,
            "f1":f1,
            "mean_conditional_ce":if support == 0 { None } else { Some(conditional_ce_sums[class] / support as f64) }
        }));
    }
    let conditional_ce_metrics = conditional_ce_metrics_by_class(&confusion, &conditional_ce_sums);
    let conditional_probability_means =
        mean_score_matrix_by_true_label(&confusion, &conditional_probability_sums);
    let class_logit_means = mean_score_matrix_by_true_label(&confusion, &class_logit_sums);
    let bias_subtracted_recalls = class_recall_metrics(&bias_subtracted_confusion);
    Ok((
        json!({
            "examples":total,
            "accuracy":correct as f64 / total as f64,
            "class_conditional_accuracy":correct as f64 / total as f64,
            "full_vocabulary_top1_accuracy":full_vocab_correct as f64 / total as f64,
            "macro_f1_all_six":f1_sum / LABELS.len() as f64,
            "macro_f1_supported_classes_only":if supported_class_count == 0 { 0.0 } else { supported_f1_sum / supported_class_count as f64 },
            "zero_support_classes":per_class.iter().filter_map(|metrics| {
                (metrics["support"].as_u64() == Some(0)).then(|| metrics["label"].clone())
            }).collect::<Vec<_>>(),
            "mean_full_vocabulary_ce":full_vocab_ce / total as f64,
            "mean_class_conditional_ce":conditional_ce / total as f64,
            "confusion_matrix_labels":LABELS,
            "confusion_matrix":confusion,
            "mean_conditional_ce_by_class":conditional_ce_metrics,
            "mean_conditional_class_probabilities_by_true_label":{
                "true_label_rows":LABELS,
                "class_columns":LABELS,
                "values":conditional_probability_means,
                "probability_scope":"softmax across the six class logits only, then mean over examples of each true label"
            },
            "mean_class_logits_by_true_label":{
                "true_label_rows":LABELS,
                "class_columns":LABELS,
                "values":class_logit_means,
                "mean_scope":"mean over examples of each true label"
            },
            "lm_head_class_bias":class_bias_by_label,
            "bias_subtracted_class_diagnostic_only":{
                "diagnostic_only":true,
                "formula":"argmax over six classes of (class_logit - that class token's lm_head.bias)",
                "true_label_rows":LABELS,
                "class_columns":LABELS,
                "confusion_matrix":bias_subtracted_confusion,
                "per_class_recall":bias_subtracted_recalls
            },
            "non_class_token_top1_rate":non_class_top1 as f64 / total as f64,
            "class_metrics":per_class
        }),
        predictions,
    ))
}

fn cross_entropy(logits: &[f64], target: usize) -> f64 {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_sum_exp = logits
        .iter()
        .map(|value| (value - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    log_sum_exp - logits[target]
}

fn build_episodes(examples: &[Example], bins: usize) -> Vec<MaskedSupervisedEpisode> {
    let class_base = class_token_base(bins);
    examples
        .iter()
        .map(|example| {
            let mut token_ids: Vec<i64> =
                example.tokens.iter().map(|&token| token as i64).collect();
            token_ids.push((class_base + example.label) as i64);
            let target_position = token_ids.len() - 1;
            MaskedSupervisedEpisode {
                token_ids,
                targets: vec![MaskedSupervisedTarget {
                    token_position: target_position,
                    allowed_token_ids: (class_token_base(bins) as i64
                        ..(class_token_base(bins) + LABELS.len()) as i64)
                        .collect(),
                    target_token_id: (class_base + example.label) as i64,
                }],
                candidate_memory: None,
                feedback_seen: None,
            }
        })
        .collect()
}

fn validate_checkpoint_compatibility(
    trainer: &Trainer,
    expected: &LmConfig,
    input_sequence_length: usize,
) -> Result<(), io::Error> {
    let actual = *trainer.model().config();
    let mut mismatches = Vec::new();
    for (field, found, requested) in [
        ("vocab_size", actual.vocab_size, expected.vocab_size),
        ("max_tokens", actual.max_tokens, expected.max_tokens),
        ("width", actual.width, expected.width),
        ("slots", actual.slots, expected.slots),
        ("pair_cap", actual.pair_cap, expected.pair_cap),
    ] {
        if found != requested {
            mismatches.push(format!(
                "{field}: checkpoint={found}, requested={requested}"
            ));
        }
    }
    if let Err(error) = validate_input_capacity(actual.max_tokens, input_sequence_length) {
        mismatches.push(error.to_string());
    }
    if trainer.model().layer_count() != 1 {
        mismatches.push(format!(
            "layer_count: checkpoint={}, requested=1",
            trainer.model().layer_count()
        ));
    }
    if trainer.model().round_count() != 1 {
        mismatches.push(format!(
            "round_count: checkpoint={}, requested=1",
            trainer.model().round_count()
        ));
    }
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(invalid(format!(
            "checkpoint is incompatible with BDD100K inputs: {}",
            mismatches.join("; ")
        )))
    }
}

fn validate_input_capacity(
    model_capacity: usize,
    input_sequence_length: usize,
) -> Result<(), io::Error> {
    if input_sequence_length > model_capacity {
        return Err(invalid(format!(
            "input sequence length {input_sequence_length} exceeds model position capacity {model_capacity}"
        )));
    }
    Ok(())
}

fn save_checkpoint_new(trainer: &Trainer, path: &Path) -> Result<(), Box<dyn Error>> {
    let reservation = OpenOptions::new().write(true).create_new(true).open(path)?;
    drop(reservation);
    if let Err(error) = trainer.save_checkpoint(path) {
        let _ = fs::remove_file(path);
        return Err(error.into());
    }
    Ok(())
}

fn save_prediction_jsonl_new(path: &Path, records: &[Value]) -> Result<(), Box<dyn Error>> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let result = (|| -> Result<(), Box<dyn Error>> {
        for record in records {
            serde_json::to_writer(&mut file, record)?;
            file.write_all(b"\n")?;
        }
        file.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(path);
    }
    result
}

fn parameter_snapshot(trainer: &Trainer) -> BTreeMap<String, Vec<f64>> {
    trainer
        .model()
        .weights()
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.data().to_vec()))
        .collect()
}

struct ValueSummary {
    l2_norm: f64,
    finite: bool,
    nonzero_values: usize,
    tensor_count: usize,
    nonzero_tensors: usize,
}

impl Default for ValueSummary {
    fn default() -> Self {
        Self {
            l2_norm: 0.0,
            finite: true,
            nonzero_values: 0,
            tensor_count: 0,
            nonzero_tensors: 0,
        }
    }
}

impl ValueSummary {
    fn add(&mut self, values: &[f64]) {
        self.tensor_count += 1;
        let mut tensor_nonzero = false;
        for &value in values {
            self.finite &= value.is_finite();
            self.l2_norm = self.l2_norm.hypot(value);
            if value != 0.0 {
                tensor_nonzero = true;
                self.nonzero_values += 1;
            }
        }
        self.nonzero_tensors += usize::from(tensor_nonzero);
    }

    fn as_json(&self) -> Value {
        json!({
            "l2_norm":self.l2_norm,
            "finite":self.finite,
            "nonzero_values":self.nonzero_values,
            "tensor_count":self.tensor_count,
            "nonzero_tensors":self.nonzero_tensors
        })
    }
}

fn parameter_group(name: &str) -> &'static str {
    if name == "token_embedding.weight" {
        "token_embedding"
    } else if name.starts_with("core.") {
        "core"
    } else if name.starts_with("lm_head.") {
        "lm_head"
    } else {
        "other"
    }
}

fn summarize_named_values<'a>(values: impl Iterator<Item = (&'a str, &'a [f64])>) -> Value {
    let mut groups: BTreeMap<&'static str, ValueSummary> = BTreeMap::new();
    let mut total = ValueSummary::default();
    for (name, tensor) in values {
        let group = parameter_group(name);
        groups.entry(group).or_default().add(tensor);
        total.add(tensor);
    }
    json!({
        "total":total.as_json(),
        "groups":groups.into_iter().map(|(name, summary)| (name, summary.as_json())).collect::<BTreeMap<_,_>>()
    })
}

fn weight_delta_report(
    before: &BTreeMap<String, Vec<f64>>,
    after: &BTreeMap<String, Vec<f64>>,
    reference: &str,
) -> Result<Value, io::Error> {
    if before.len() != after.len() {
        return Err(invalid(
            "weight-delta snapshots contain different tensor counts".into(),
        ));
    }
    let mut deltas = BTreeMap::new();
    let mut reference_values = BTreeMap::new();
    for (name, old) in before {
        let new = after
            .get(name)
            .ok_or_else(|| invalid(format!("weight-delta snapshot is missing tensor {name}")))?;
        if old.len() != new.len() {
            return Err(invalid(format!("weight-delta shape mismatch for {name}")));
        }
        deltas.insert(
            name.clone(),
            old.iter()
                .zip(new)
                .map(|(old, new)| new - old)
                .collect::<Vec<_>>(),
        );
        reference_values.insert(name.clone(), old.clone());
    }
    let delta_summary = summarize_named_values(
        deltas
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_slice())),
    );
    let reference_summary = summarize_named_values(
        reference_values
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor.as_slice())),
    );
    let delta_norm = delta_summary["total"]["l2_norm"].as_f64().unwrap_or(0.0);
    let reference_norm = reference_summary["total"]["l2_norm"]
        .as_f64()
        .unwrap_or(0.0);
    Ok(json!({
        "measurement":"parameter_weight_delta_not_gradient",
        "reference":reference,
        "has_nonzero_update":delta_summary["total"]["nonzero_values"].as_u64().unwrap_or(0) > 0,
        "relative_l2_to_reference":if reference_norm == 0.0 { None } else { Some(delta_norm / reference_norm) },
        "delta":delta_summary,
        "reference_weights":reference_summary
    }))
}

fn raw_supervised_gradient_probe(
    trainer: &Trainer,
    examples: &[Example],
    samples: &[Sample],
    bins: usize,
    vocab: usize,
) -> Result<Value, Box<dyn Error>> {
    if examples.is_empty() || examples.len() != samples.len() {
        return Err(
            invalid("gradient probe requires a non-empty aligned training batch".into()).into(),
        );
    }
    let episodes = build_episodes(examples, bins);
    let batch_size = episodes.len();
    let sequence_len = episodes[0].token_ids.len();
    if episodes
        .iter()
        .any(|episode| episode.token_ids.len() != sequence_len || episode.targets.len() != 1)
    {
        return Err(invalid(
            "gradient probe expects one uniform-length class target per example".into(),
        )
        .into());
    }
    let token_ids: Vec<i64> = episodes
        .iter()
        .flat_map(|episode| episode.token_ids.iter().copied())
        .collect();
    let batch = TokenBatch::from_i64(vec![batch_size, sequence_len], token_ids, None)?;
    let features = continuous_feature_tensor(examples, vocab, true)?;
    let forward = trainer
        .model()
        .forward_continuous_low_memory(&batch, &features)?;
    let class_base = class_token_base(bins);
    let mut cotangent = vec![0.0; batch_size * sequence_len * vocab];
    let mut mean_ce = 0.0;
    let mut target_records = Vec::with_capacity(batch_size);
    for (row, (episode, sample)) in episodes.iter().zip(samples).enumerate() {
        let target = &episode.targets[0];
        if target.allowed_token_ids
            != (class_base as i64..(class_base + LABELS.len()) as i64).collect::<Vec<_>>()
            || target.target_token_id != (class_base + sample.label) as i64
        {
            return Err(invalid("gradient-probe target support does not match the actual six-class training episode".into()).into());
        }
        let score_position = target.token_position.checked_sub(1).ok_or_else(|| {
            invalid("gradient-probe class target has no causal logits position".into())
        })?;
        let logits_offset = (row * sequence_len + score_position) * vocab;
        let scores = &forward.logits().data()[logits_offset..logits_offset + vocab];
        let class_logits: [f64; LABELS.len()] =
            std::array::from_fn(|class| scores[class_base + class]);
        let probabilities = stable_class_probabilities(&class_logits)?;
        mean_ce += cross_entropy(&class_logits, sample.label) / batch_size as f64;
        for class in 0..LABELS.len() {
            cotangent[logits_offset + class_base + class] = (probabilities[class]
                - if class == sample.label { 1.0 } else { 0.0 })
                / batch_size as f64;
        }
        target_records.push(json!({
            "sample_id":&sample.sample_id,
            "true_label":LABELS[sample.label],
            "target_token_position":target.token_position,
            "causal_logits_position":score_position,
            "allowed_token_ids":&target.allowed_token_ids
        }));
    }
    let cotangent = Tensor::from_vec(vec![batch_size, sequence_len, vocab], cotangent)?;
    let gradients = forward.backward(&cotangent)?;
    let parameters = summarize_named_values(
        gradients
            .params()
            .iter()
            .map(|(name, values)| (name.as_str(), values.as_slice())),
    );
    let input = ValueSummary {
        l2_norm: gradients
            .input()
            .iter()
            .fold(0.0, |norm, value| norm.hypot(*value)),
        finite: gradients.input().iter().all(|value| value.is_finite()),
        nonzero_values: gradients
            .input()
            .iter()
            .filter(|value| **value != 0.0)
            .count(),
        tensor_count: 1,
        nonzero_tensors: usize::from(gradients.input().iter().any(|value| *value != 0.0)),
    };
    Ok(json!({
        "measurement":"raw_gradient_before_adam_update",
        "objective":"mean over actual batch of the same uniform six-class masked categorical CE used by the CRA training runner",
        "ce_loss":mean_ce,
        "batch":{"matches_actual_training_batch":true,"batch_size":batch_size,"sample_ids":samples.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),"target_rows":target_records},
        "input_gradient":input.as_json(),
        "parameter_gradients":parameters,
        "gradient_norm_semantics":"raw reverse-mode gradients before AdamW and before max-gradient-norm clipping; not parameter updates"
    }))
}

fn should_evaluate_epoch(epoch_1based: usize, total_epochs: usize, interval: usize) -> bool {
    epoch_1based == total_epochs || epoch_1based % interval == 0
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = Args::parse()? else {
        return Ok(());
    };
    if let Some(image_path) = args.predict_image.as_deref() {
        return run_prediction(&args, image_path);
    }
    if args
        .export_predictions
        .as_ref()
        .is_some_and(|path| path.exists())
    {
        return Err(invalid(
            "--export-predictions path already exists; refusing to overwrite it".into(),
        )
        .into());
    }
    let stage_started = Instant::now();
    let train_all = read_manifest(&args.train_manifest, "train")?;
    let dev_all = read_manifest(&args.dev_manifest, "dev")?;
    validate_split_isolation(&train_all, &dev_all)?;
    let train_manifest_class_counts = manifest_class_counts(&train_all);
    let class_weights = if args.evaluate_only {
        vec![1.0; LABELS.len()]
    } else {
        class_weights_from_train_counts(&train_manifest_class_counts, args.class_weighting)?
    };
    let train_sampling_seed = args.seed;
    let dev_sampling_seed = args.seed ^ 0xa5a5_5a5a;
    let train_selected = select_samples(
        &train_all,
        args.train_limit,
        args.sampling,
        train_sampling_seed,
    )?;
    let dev_selected = select_samples(
        &dev_all,
        args.dev_limit,
        args.dev_sampling,
        dev_sampling_seed,
    )?;
    let image_root = fs::canonicalize(&args.image_root)?;
    let train_root = fs::canonicalize(image_root.join("train"))?;
    if train_root != image_root.join("train") {
        return Err(
            invalid("image_root/train must be a real directory, not a symlink".into()).into(),
        );
    }
    let train = if args.evaluate_only {
        Vec::new()
    } else {
        load_examples(
            &train_selected,
            &image_root,
            &train_root,
            args.input_mode,
            args.grid,
            args.continuous_grid,
            args.bins,
        )?
    };
    let dev = load_examples(
        &dev_selected,
        &image_root,
        &train_root,
        args.input_mode,
        args.grid,
        args.continuous_grid,
        args.bins,
    )?;
    let vocab = vocab_size(args.bins);
    let sequence_len = dev[0].tokens.len() + 1;
    let model_capacity = match args.input_mode {
        InputMode::Discrete => 3 * args.grid * args.grid + 3,
        InputMode::Continuous => 3 * CONTINUOUS_GRID * CONTINUOUS_GRID + 3,
    };
    validate_input_capacity(model_capacity, sequence_len)?;
    if !args.evaluate_only && train[0].tokens.len() != dev[0].tokens.len() {
        return Err(
            invalid("train and Dev inputs produced different sequence lengths".into()).into(),
        );
    }
    let config = LmConfig::new(vocab, args.width, args.slots, args.pair_cap, model_capacity)?;
    let mut trainer = if let Some(checkpoint) = &args.checkpoint_in {
        let trainer = Trainer::load_checkpoint(checkpoint)?;
        validate_checkpoint_compatibility(&trainer, &config, sequence_len)?;
        trainer
    } else {
        let model = GeneralCraLm::new(config, init_lm(&config, args.seed))?;
        Trainer::new(
            model,
            TrainConfig {
                lr: args.learning_rate.unwrap_or(0.001),
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )?
    };
    if args
        .checkpoint_out
        .as_ref()
        .is_some_and(|path| path.exists())
    {
        return Err(invalid(
            "--checkpoint-out already exists; refusing to train before an overwrite failure".into(),
        )
        .into());
    }
    if let (Some(input), Some(output)) = (&args.checkpoint_in, &args.checkpoint_out) {
        if fs::canonicalize(input).ok() == fs::canonicalize(output).ok() {
            return Err(invalid(
                "--checkpoint-in and --checkpoint-out resolve to the same path".into(),
            )
            .into());
        }
    }
    let step_at_start = trainer.step_count();
    let saved_learning_rate = trainer.config().lr;
    let learning_rate = args.learning_rate.unwrap_or(saved_learning_rate);
    let parameter_count: usize = trainer
        .model()
        .weights()
        .iter()
        .map(|(_, tensor)| tensor.numel())
        .sum();
    let run_start_weights = parameter_snapshot(&trainer);
    let cold_started = Instant::now();
    let (cold, cold_predictions) = if args.export_predictions.is_some() {
        evaluate_with_records(
            &trainer,
            &dev,
            args.batch_size,
            vocab,
            args.bins,
            args.input_mode,
            Some(&dev_selected),
        )?
    } else {
        (
            evaluate(
                &trainer,
                &dev,
                args.batch_size,
                vocab,
                args.bins,
                args.input_mode,
            )?,
            Vec::new(),
        )
    };
    let cold_seconds = cold_started.elapsed().as_secs_f64();
    let run_epochs = if args.evaluate_only { 0 } else { args.epochs };
    let (train_eval_samples, train_eval_examples) = if let Some(limit) = args.train_eval_limit {
        let selected = select_samples(
            &train_selected,
            limit,
            args.sampling,
            args.seed ^ 0x243f_6a88_85a3_08d3,
        )?;
        let by_id: BTreeMap<&str, &Example> = train_selected
            .iter()
            .zip(&train)
            .map(|(sample, example)| (sample.sample_id.as_str(), example))
            .collect();
        let examples = selected
            .iter()
            .map(|sample| {
                by_id
                    .get(sample.sample_id.as_str())
                    .map(|example| (*example).clone())
                    .ok_or_else(|| {
                        invalid(format!(
                            "in-sample example {} is missing from the selected training batch",
                            sample.sample_id
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        (Some(selected), Some(examples))
    } else {
        (None, None)
    };
    let mut initial_train_eval_seconds = 0.0;
    let initial_train_eval = if args.train_eval_every.is_some() {
        if let (Some(samples), Some(examples)) = (&train_eval_samples, &train_eval_examples) {
            let started = Instant::now();
            let metrics = evaluate(
                &trainer,
                examples,
                args.batch_size,
                vocab,
                args.bins,
                args.input_mode,
            )?;
            initial_train_eval_seconds = started.elapsed().as_secs_f64();
            Some(json!({
                "is_in_sample":true,
                "role":"selected training examples before this run's updates",
                "metrics":metrics,
                "sample_ids":samples.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),
                "class_counts":class_counts(samples)
            }))
        } else {
            None
        }
    } else {
        None
    };
    let mut epoch_reports = Vec::with_capacity(run_epochs);
    let mut epoch_dev_seconds = 0.0;
    let mut train_eval_curve_seconds = 0.0;
    let mut shuffle_seeds = Vec::with_capacity(run_epochs);
    let mut first_gradient_probe = None;
    let mut first_update_delta = None;
    let mut first_update_step = None;
    let mut first_optimizer_gradient_report = None;
    for epoch in 0..run_epochs {
        let mut order: Vec<usize> = (0..train.len()).collect();
        let shuffle_seed = args.seed
            ^ step_at_start.rotate_left(17)
            ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        shuffle_seeds.push(shuffle_seed);
        shuffle_diagnostic_indices(&mut order, shuffle_seed);
        let epoch_started = Instant::now();
        for indices in order.chunks(args.batch_size) {
            let batch: Vec<Example> = indices.iter().map(|&i| train[i].clone()).collect();
            let episodes = build_episodes(&batch, args.bins);
            let is_first_update = first_update_delta.is_none();
            let before_first_update = if is_first_update {
                if args.diagnostic_gradients {
                    let batch_samples: Vec<Sample> =
                        indices.iter().map(|&i| train_selected[i].clone()).collect();
                    first_gradient_probe = Some(raw_supervised_gradient_probe(
                        &trainer,
                        &batch,
                        &batch_samples,
                        args.bins,
                        vocab,
                    )?);
                }
                Some(parameter_snapshot(&trainer))
            } else {
                None
            };
            let step_before_update = trainer.step_count();
            let supervised_report = match args.input_mode {
                InputMode::Discrete => {
                    trainer.train_masked_supervised_batch(&episodes, learning_rate)?
                }
                InputMode::Continuous => {
                    let features = continuous_feature_tensor(&batch, vocab, true)?;
                    if args.class_weighting == ClassWeighting::Uniform {
                        trainer.train_continuous_masked_supervised_batch(
                            &episodes,
                            &features,
                            learning_rate,
                        )?
                    } else {
                        let episode_weights: Vec<f64> = batch
                            .iter()
                            .map(|example| class_weights[example.label])
                            .collect();
                        trainer
                            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                                &episodes,
                                &features,
                                &episode_weights,
                                learning_rate,
                            )?
                    }
                }
            };
            if is_first_update {
                let raw_probe_norm = first_gradient_probe.as_ref().and_then(|probe: &Value| {
                    probe["parameter_gradients"]["total"]["l2_norm"].as_f64()
                });
                first_optimizer_gradient_report = Some(json!({
                    "measurement":"trainer_reported_raw_gradient_before_clipping_not_parameter_delta",
                    "parameter_gradient_l2_before_clipping":supervised_report.grad_norm,
                    "max_gradient_norm_clipping_scale":supervised_report.clipping_scale,
                    "optimizer_step":supervised_report.step,
                    "independent_raw_probe_parameter_gradient_l2":raw_probe_norm,
                    "absolute_probe_vs_trainer_norm_difference":raw_probe_norm.map(|norm| (norm - supervised_report.grad_norm).abs()),
                    "interpretation":"Trainer's norm is the actual training update gradient norm; the independently constructed probe uses the exact same first training batch and six-class masked CE objective. AdamW changes are recorded separately as weight deltas."
                }));
            }
            if let Some(before) = before_first_update {
                first_update_delta = Some(weight_delta_report(
                    &before,
                    &parameter_snapshot(&trainer),
                    "weights immediately before the first real training batch",
                )?);
                first_update_step = Some(json!({
                    "optimizer_step_before":step_before_update,
                    "optimizer_step_after":trainer.step_count(),
                    "batch_size":indices.len()
                }));
            }
        }
        let training_epoch_seconds = epoch_started.elapsed().as_secs_f64();
        let (metrics, dev_seconds) =
            if should_evaluate_epoch(epoch + 1, run_epochs, args.eval_every) {
                let eval_started = Instant::now();
                let metrics = evaluate(
                    &trainer,
                    &dev,
                    args.batch_size,
                    vocab,
                    args.bins,
                    args.input_mode,
                )?;
                let dev_seconds = eval_started.elapsed().as_secs_f64();
                epoch_dev_seconds += dev_seconds;
                (Some(metrics), dev_seconds)
            } else {
                (None, 0.0)
            };
        let train_eval = train_eval_samples
            .as_ref()
            .zip(train_eval_examples.as_ref())
            .filter(|_| {
                args.train_eval_every
                    .is_some_and(|interval| should_evaluate_epoch(epoch + 1, run_epochs, interval))
            });
        let (train_metrics, train_eval_seconds) = if let Some((samples, examples)) = train_eval {
            let eval_started = Instant::now();
            let metrics = evaluate(
                &trainer,
                examples,
                args.batch_size,
                vocab,
                args.bins,
                args.input_mode,
            )?;
            let elapsed = eval_started.elapsed().as_secs_f64();
            train_eval_curve_seconds += elapsed;
            (
                Some(json!({
                    "is_in_sample":true,
                    "role":"selected training examples used by this run's optimizer",
                    "metrics":metrics,
                    "sample_ids":samples.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),
                    "class_counts":class_counts(samples)
                })),
                elapsed,
            )
        } else {
            (None, 0.0)
        };
        epoch_reports.push(json!({
            "epoch":epoch + 1,
            "train_seconds":training_epoch_seconds,
            "dev_evaluated":metrics.is_some(),
            "dev_seconds":dev_seconds,
            "dev":metrics,
            "train_eval_evaluated":train_metrics.is_some(),
            "train_eval_seconds":train_eval_seconds,
            "train_eval":train_metrics
        }));
    }
    let train_eval_load_seconds = 0.0;
    let mut train_eval_forward_seconds = 0.0;
    let train_eval = if let (Some(selected), Some(examples)) =
        (&train_eval_samples, &train_eval_examples)
    {
        let forward_started = Instant::now();
        let metrics = evaluate(
            &trainer,
            examples,
            args.batch_size,
            vocab,
            args.bins,
            args.input_mode,
        )?;
        train_eval_forward_seconds = forward_started.elapsed().as_secs_f64();
        Some(
            json!({"is_in_sample":true,"role":"selected training examples used by this run's optimizer","metrics":metrics,"sample_ids":selected.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),"class_counts":class_counts(selected)}),
        )
    } else {
        None
    };
    let train_seconds: f64 = epoch_reports
        .iter()
        .map(|report| report["train_seconds"].as_f64().unwrap_or(0.0))
        .sum();
    if let Some(path) = &args.checkpoint_out {
        save_checkpoint_new(&trainer, path)?;
    }
    let parameter_update_diagnostics = if run_epochs > 0 {
        Some(json!({
            "reference":if args.checkpoint_in.is_some() { "loaded checkpoint before this run's updates" } else { "random initialization before this run's updates" },
            "optimizer_step_at_start":step_at_start,
            "optimizer_step_at_end":trainer.step_count(),
            "updates_this_run":trainer.step_count() - step_at_start,
            "first_actual_update":{
                "step":first_update_step,
                "raw_gradient_probe":first_gradient_probe,
                "trainer_gradient_report":first_optimizer_gradient_report,
                "parameter_weight_delta":first_update_delta
            },
            "end_of_run_parameter_weight_delta":weight_delta_report(
                &run_start_weights,
                &parameter_snapshot(&trainer),
                if args.checkpoint_in.is_some() { "checkpoint weights loaded before this run" } else { "randomly initialized weights before this run" }
            )?,
            "semantics":"gradient measurements describe the pre-AdamW objective derivative; first-update and end-of-run reports are parameter weight deltas and are not gradients"
        }))
    } else {
        None
    };
    let prediction_export = if let Some(path) = &args.export_predictions {
        save_prediction_jsonl_new(path, &cold_predictions)?;
        Some(json!({
            "path":path,
            "format":"JSONL; one JSON object per selected Dev image",
            "schema":"cra-bdd100k-dev-prediction-v1",
            "records":cold_predictions.len(),
            "scope":"selected rows from the explicitly supplied Dev manifest only",
            "training_predictions":false,
            "sealed_eval_used":false,
            "overwrite_policy":"create_new; existing paths are rejected"
        }))
    } else {
        None
    };
    let total_stage_wall_seconds = stage_started.elapsed().as_secs_f64();
    let input_representation = match args.input_mode {
        InputMode::Discrete => json!({
            "mode":args.input_mode.as_str(),
            "description":"lossy adaptive RGB block mean, each channel independently floor-quantized; raster-order channel tokens",
            "grid":args.grid,
            "bins_per_channel":args.bins,
            "image_tokens":3 * args.grid * args.grid,
            "training_sequence_tokens":sequence_len,
            "query_position":dev[0].tokens.len() - 1,
            "target_position":dev[0].tokens.len(),
            "vocabulary_size":vocab
        }),
        InputMode::Continuous => json!({
            "mode":args.input_mode.as_str(),
            "description":format!("RGB image area-resized to {}x{}, split into {}x{} patches; each patch is a 48-value continuous RGB vector", args.continuous_grid * CONTINUOUS_PATCH_SIDE, args.continuous_grid * CONTINUOUS_PATCH_SIDE, args.continuous_grid, args.continuous_grid),
            "continuous_grid":args.continuous_grid,
            "image_resize":{"method":"area average","width":args.continuous_grid * CONTINUOUS_PATCH_SIDE,"height":args.continuous_grid * CONTINUOUS_PATCH_SIDE},
            "patch_grid":[args.continuous_grid,args.continuous_grid],
            "patch_count":args.continuous_grid * args.continuous_grid,
            "continuous_features_per_patch":CONTINUOUS_PATCH_FEATURES,
            "normalization":"RGB values divided by 255 to [0,1] after area resize, then each 48-value patch vector multiplied by 1/sqrt(48) so its L2 norm is at most 1",
            "feature_layout":{"pixel_channels":"1..48; channel-major groups R=1..16, G=17..32, B=33..48, with row-major pixels per channel; these coordinates align with existing discrete image-token embedding rows","bos_feature":CONTINUOUS_BOS_FEATURE,"query_feature":CONTINUOUS_QUERY_FEATURE,"class_feature_dimensions":"50..55 are never activated in input features"},
            "positions":{"bos":0,"patches":format!("1..{}", 1 + args.continuous_grid * args.continuous_grid),"query":1 + args.continuous_grid * args.continuous_grid,"class_target":2 + args.continuous_grid * args.continuous_grid},
            "input_sequence_tokens":dev[0].tokens.len(),
            "training_sequence_tokens_including_target":sequence_len,
            "checkpoint_position_capacity":model_capacity,
            "target_row":"all-zero continuous feature vector; class label is represented only in the masked target token ID",
            "vocabulary_size":vocab,
            "weight_transfer_limit":"reuses the existing discrete token embedding rows as a linear basis over continuous feature coordinates; no new parameters or pretrained visual semantics are added",
            "position_semantics_note":if args.continuous_grid == CONTINUOUS_GRID { "grid=4 preserves the previous 16x16 input position layout" } else { "changing continuous-grid changes the image resolution and patch positions; checkpoint position embeddings are reused from the prior 16x16 layout, so position semantics shift" }
        }),
    };
    println!(
        "{}",
        json!({
            "schema":if args.input_mode == InputMode::Continuous { "cra-bdd100k-weather-general-input-v3" } else { "cra-bdd100k-weather-patch-token-smoke-v1" },
            "status":if args.evaluate_only { "checkpoint_dev_evaluation" } else if args.checkpoint_in.is_some() { "exploratory_checkpoint_continuation" } else { "exploratory_single_arm_smoke" },
            "dataset":{
                "name":"BDD100K weather classification",
                "reference_manifest_id":"a482787ed0b9b5aa9738dd66953694a634ffd0770212a9e4fc1a4204bdf994e1",
                "reference_manifest_id_verified_against_inputs":false,
                "train_manifest":args.train_manifest,
                "dev_manifest":args.dev_manifest,
                "image_root":args.image_root,
                "official_test_used":false,
                "sealed_eval_used":false,
                "g02_video_scene_isolation":"PARTIAL; frozen manifest source_group_id is a per-image sample key, not authoritative video metadata",
                "label_order":LABELS,
                "classes":LABELS.len(),
                "sampling":{
                    "method":args.sampling.as_str(),
                    "dev_method":args.dev_sampling.as_str(),
                    "train_seed":train_sampling_seed,
                    "dev_seed":dev_sampling_seed,
                    "train_limit_requested":args.train_limit,
                    "dev_limit_requested":args.dev_limit,
                    "train_selected":train_selected.len(),
                    "dev_selected":dev.len(),
                    "train_class_counts":class_counts(&train_selected),
                    "train_manifest_class_counts":LABELS.iter().enumerate().map(|(label, name)| json!({"label":name,"count":train_manifest_class_counts[label]})).collect::<Vec<_>>(),
                    "dev_class_counts":class_counts(&dev_selected),
                    "train_sample_ids":train_selected.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),
                    "dev_sample_ids":dev_selected.iter().map(|sample| &sample.sample_id).collect::<Vec<_>>(),
                    "note":"balanced is a controlled equal-per-class smoke; natural samples the frozen manifest distribution and resembles the prior full-data experiment's imbalance"
                },
                "train_manifest_rows":train_all.len(),
                "dev_manifest_rows":dev_all.len()
            },
            "input_representation":input_representation,
            "supervision":"one class token after query; allowed_token_ids restrict the training loss to the six class tokens, yielding six-way categorical CE",
            "class_conditional_ce_is_training_objective":true,
            "full_vocabulary_ce_is_diagnostic_only":true,
            "model":{
                "arm":"GeneralCraLm",
                "seed":args.seed,
                "width":args.width,
                "slots":args.slots,
                "pair_cap":args.pair_cap,
                "layers":1,
                "rounds":1,
                "max_tokens":model_capacity,
                "parameters":parameter_count,
                "device":"cpu",
                "precision":"f64",
                "checkpoint_path":args.checkpoint_out,
                "checkpoint_input":args.checkpoint_in,
                "checkpoint_contains_optimizer_state":args.checkpoint_out.is_some() || args.checkpoint_in.is_some(),
                "continuous_input_reuses_existing_embedding":args.input_mode == InputMode::Continuous
            },
            "training":{
                "epochs_requested_this_run":run_epochs,
                "eval_every_epochs":args.eval_every,
                "train_eval_every_epochs":args.train_eval_every,
                "train_eval_subset_role":"explicitly marked in-sample training examples; never a held-out generalization estimate",
                "dev_evaluated_epochs":epoch_reports.iter().filter_map(|report| {
                    report["dev_evaluated"].as_bool().filter(|evaluated| *evaluated).and_then(|_| report["epoch"].as_u64())
                }).collect::<Vec<_>>(),
                "batch_size":args.batch_size,
                "optimizer_step_at_start":step_at_start,
                "optimizer_step_at_end":trainer.step_count(),
                "updates_this_run":trainer.step_count() - step_at_start,
                "cumulative_updates":trainer.step_count(),
                "learning_rate":learning_rate,
                "checkpoint_saved_learning_rate":saved_learning_rate,
                "learning_rate_overridden":args.learning_rate.is_some(),
                "evaluate_only":args.evaluate_only,
                "class_weighting":{
                    "strategy":args.class_weighting.as_str(),
                    "applied_to_training":!args.evaluate_only && args.input_mode == InputMode::Continuous,
                    "weighted_batch_mean_api_used":!args.evaluate_only && args.input_mode == InputMode::Continuous && args.class_weighting != ClassWeighting::Uniform,
                    "weights_source":"frozen full train manifest only, before sampling; Dev and sealed-eval labels are never used",
                    "train_sampling_method":args.sampling.as_str(),
                    "sampled_train_limit":args.train_limit,
                    "sampled_train_class_counts":class_counts(&train_selected),
                    "count_scope":"all rows in the frozen train manifest",
                    "class_weight_formula":match args.class_weighting { ClassWeighting::Uniform => "w_c=1", ClassWeighting::SqrtInverse => "raw_c=1/sqrt(train_count_c); divide by the train-sample-weighted mean Σ_c(train_count_c·raw_c)/N so the full-train weighted mean is 1", ClassWeighting::InverseFrequency => "w_c=N/(K*n_c), where N is the full train-row count, K=6, and n_c is the full train count for class c; the full-train sample-weighted mean is 1" },
                    "batch_reduction":"mean_i(weight_i * episode_CE_i) = sum_i(weight_i * episode_CE_i) / B; B is the actual number of episodes in this batch, not sum of episode weights",
                    "classes":LABELS.iter().enumerate().map(|(label, name)| json!({"label":name,"train_count":train_manifest_class_counts[label],"weight":class_weights[label]})).collect::<Vec<_>>()
                },
                "shuffle_protocol":"deterministic invocation-local shuffles derived from CLI seed, starting optimizer step and local epoch index; checkpoint does not store shuffle RNG or epoch metadata, so resumed order is reproducible from this run's inputs but is not claimed to equal uninterrupted training",
                "shuffle_seeds":shuffle_seeds,
                "train_seconds":train_seconds,
                "epoch_dev_seconds":epoch_dev_seconds,
                "train_eval_load_seconds":train_eval_load_seconds,
                "train_eval_feature_loading":"reuses examples already decoded for training; no second image decode",
                "train_eval_initial_seconds":initial_train_eval_seconds,
                "train_eval_curve_seconds":train_eval_curve_seconds,
                "train_eval_forward_seconds":train_eval_forward_seconds,
                "cold_dev_seconds":cold_seconds,
                "total_stage_wall_seconds":total_stage_wall_seconds,
                "train_examples_per_second":(train.len() * run_epochs) as f64 / train_seconds.max(f64::MIN_POSITIVE)
            },
            "initial_dev":{"role":if args.checkpoint_in.is_some() { "loaded_checkpoint_before_this_run" } else { "random_initialization" },"metrics":cold,"seconds":cold_seconds},
            "cold_dev":if args.checkpoint_in.is_none() { Some(json!({"metrics":cold,"seconds":cold_seconds})) } else { None },
            "initial_train_eval":initial_train_eval,
            "train_eval":train_eval,
            "epochs_report":epoch_reports,
            "parameter_update_diagnostics":parameter_update_diagnostics,
            "prediction_export":prediction_export,
            "limits":[
                "single CRA arm only; no Transformer, MLP or CNN baseline",
                if args.input_mode == InputMode::Continuous { "continuous RGB patches are projected through the existing vocab embedding matrix; this is not a pretrained vision encoder or a new parameterized input adapter" } else { "lossy spatial/color pooling and quantized token input; not a continuous-pixel model" },
                "balanced smoke differs from the natural six-class distribution; both sampling mode and class support are recorded",
                "training uses six-class masked CE; full-vocabulary CE/top-1 are diagnostics only",
                "macro_f1_all_six assigns zero to classes with zero dev support; such labels are listed and a supported-class-only macro F1 is also reported",
                "train/dev scene isolation remains PARTIAL because authoritative video grouping is unavailable",
                "exploratory pipeline smoke only; not a formal comparison or evidence of a CRA advantage",
                "sealed eval.csv is not opened by this runner"
            ]
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("bdd100k_weather: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONTINUOUS_BOS_FEATURE, CONTINUOUS_GRID, CONTINUOUS_PATCH_FEATURES, CONTINUOUS_PATCH_SCALE,
        CONTINUOUS_QUERY_FEATURE, ClassWeighting, Example, InputMode, LABELS, Sample, Sampling,
        accumulate_class_score_sums, build_episodes, class_counts, class_recall_metrics,
        class_token_base, class_weights_from_train_counts, conditional_ce_metrics_by_class,
        continuous_feature_tensor, decode_jpeg_bytes, encode_continuous_features, evaluate,
        image_tokens, lm_head_class_bias_by_label, manifest_class_counts,
        mean_score_matrix_by_true_label, parse_csv_row, predict_prepared_image,
        prepare_image_bytes, raw_supervised_gradient_probe, read_manifest, record_class_prediction,
        save_checkpoint_new, save_prediction_jsonl_new, select_samples, should_evaluate_epoch,
        stable_class_probabilities, subtract_class_bias, top_class_index,
        validate_checkpoint_compatibility, validate_input_capacity, validate_prediction_arguments,
        validate_split_isolation, vocab_size, weight_delta_report,
    };
    use cra_general::LmConfig;
    use cra_general::lm::GeneralCraLm;
    use cra_general::train::{TrainConfig, Trainer};
    use cra_general::weights::init_lm;
    use jpeg_decoder::PixelFormat;
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    fn prediction_test_trainer(config: LmConfig) -> Trainer {
        let model = GeneralCraLm::new(config, init_lm(&config, 77)).unwrap();
        Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap()
    }

    fn sample(index: usize, label: usize) -> Sample {
        Sample {
            sample_id: format!("sample-{index}"),
            image_path: format!("train/{index}.jpg").into(),
            label,
            source_group_id: format!("source-{index}"),
            duplicate_group_id: format!("dup-{index}"),
            sha256: format!("hash-{index}"),
        }
    }

    #[test]
    fn csv_parser_handles_quoted_commas_and_escaped_quotes() {
        assert_eq!(
            parse_csv_row("x,\"a,b\",\"say \"\"hi\"\"\"").unwrap(),
            ["x", "a,b", "say \"hi\""]
        );
    }

    #[test]
    fn manifest_rejects_non_train_official_split_and_paths() {
        let path = std::env::temp_dir().join(format!(
            "cra-bdd-weather-manifest-{}.csv",
            std::process::id()
        ));
        let header = "dataset,sample_id,image_path,raw_label,label,official_split,comparison_split,source_group_id,duplicate_group_id,sha256,pair_id\n";
        fs::write(
            &path,
            format!("{header}bdd100k,x,val/x.jpg,clear,clear,val,train,s,d,h,\n"),
        )
        .unwrap();
        assert!(read_manifest(&path, "train").is_err());
        fs::write(
            &path,
            format!("{header}bdd100k,x,val/x.jpg,clear,clear,train,train,s,d,h,\n"),
        )
        .unwrap();
        assert!(read_manifest(&path, "train").is_err());
        let _ = fs::remove_file(path);
    }

    #[test]
    fn decodes_generated_synthetic_rgb_jpeg_with_pure_rust_decoder() {
        let jpeg = include_bytes!("testdata/bdd_synthetic_rgb_16x16.jpg");
        let (width, height, format, pixels) = decode_jpeg_bytes(jpeg).unwrap();
        assert_eq!((width, height, format), (16, 16, PixelFormat::RGB24));
        assert_eq!(pixels.len(), 16 * 16 * 3);
        let tokens = image_tokens(width, height, format, &pixels, 4, 16).unwrap();
        assert_eq!(tokens.len(), 4 * 4 * 3);
    }

    #[test]
    fn balanced_sampling_reports_equal_class_counts() {
        let samples: Vec<Sample> = (0..60).map(|index| sample(index, index % 6)).collect();
        let selected = select_samples(&samples, 24, Sampling::Balanced, 42).unwrap();
        assert_eq!(selected.len(), 24);
        assert!(LABELS.iter().enumerate().all(|(class, _)| {
            selected
                .iter()
                .filter(|sample| sample.label == class)
                .count()
                == 4
        }));
        assert_eq!(class_counts(&selected).len(), 6);
    }

    #[test]
    fn natural_sampling_with_full_limit_covers_every_manifest_row_once() {
        let mut samples = Vec::new();
        for (label, count) in [2usize, 3, 4, 5, 6, 7].into_iter().enumerate() {
            let base = samples.len();
            samples.extend((0..count).map(|index| sample(base + index, label)));
        }
        let selected = select_samples(&samples, samples.len(), Sampling::Natural, 42).unwrap();
        let expected_ids: std::collections::BTreeSet<&str> =
            samples.iter().map(|item| item.sample_id.as_str()).collect();
        let selected_ids: std::collections::BTreeSet<&str> = selected
            .iter()
            .map(|item| item.sample_id.as_str())
            .collect();
        assert_eq!(selected.len(), samples.len());
        assert_eq!(selected_ids, expected_ids);
        assert_eq!(selected_ids.len(), selected.len());
        assert_eq!(class_counts(&selected), class_counts(&samples));
    }

    #[test]
    fn parameter_delta_report_separates_embedding_core_head_and_is_not_gradient() {
        let before = BTreeMap::from([
            ("token_embedding.weight".to_owned(), vec![1.0, 2.0]),
            ("core.output.weight".to_owned(), vec![3.0, 4.0]),
            ("lm_head.bias".to_owned(), vec![4.0, 5.0]),
        ]);
        let after = BTreeMap::from([
            ("token_embedding.weight".to_owned(), vec![2.0, 2.0]),
            ("core.output.weight".to_owned(), vec![5.0, 4.0]),
            ("lm_head.bias".to_owned(), vec![4.0, 8.0]),
        ]);
        let report = weight_delta_report(&before, &after, "test checkpoint").unwrap();
        assert_eq!(report["measurement"], "parameter_weight_delta_not_gradient");
        assert_eq!(report["delta"]["groups"]["token_embedding"]["l2_norm"], 1.0);
        assert_eq!(report["delta"]["groups"]["core"]["l2_norm"], 2.0);
        assert_eq!(report["delta"]["groups"]["lm_head"]["l2_norm"], 3.0);
        assert_eq!(report["has_nonzero_update"], true);
    }

    #[test]
    fn raw_gradient_probe_matches_the_actual_uniform_continuous_training_batch() {
        let vocab = vocab_size(16);
        let config = LmConfig::new(vocab, 4, 2, 2, 51).unwrap();
        let mut trainer = prediction_test_trainer(config);
        let examples: Vec<Example> = (0..2)
            .map(|row| {
                let sequence_len = 1 + CONTINUOUS_GRID * CONTINUOUS_GRID + 1;
                let mut features = vec![0.0; sequence_len * vocab];
                features[CONTINUOUS_BOS_FEATURE] = 1.0;
                for patch in 0..CONTINUOUS_GRID * CONTINUOUS_GRID {
                    let start = (patch + 1) * vocab + 1;
                    for coordinate in 0..CONTINUOUS_PATCH_FEATURES {
                        features[start + coordinate] =
                            (row as f64 + 1.0) * (coordinate as f64 + 1.0) * 1e-4;
                    }
                }
                features[(sequence_len - 1) * vocab + CONTINUOUS_QUERY_FEATURE] = 1.0;
                Example {
                    tokens: vec![0; sequence_len],
                    label: row,
                    continuous_features: Some(features),
                }
            })
            .collect();
        let samples = vec![sample(0, 0), sample(1, 1)];
        let probe =
            raw_supervised_gradient_probe(&trainer, &examples, &samples, 16, vocab).unwrap();
        assert_eq!(probe["batch"]["matches_actual_training_batch"], true);
        assert_eq!(probe["input_gradient"]["finite"], true);
        assert!(probe["input_gradient"]["l2_norm"].as_f64().unwrap() > 0.0);
        for group in ["token_embedding", "core", "lm_head"] {
            assert_eq!(
                probe["parameter_gradients"]["groups"][group]["finite"],
                true
            );
            assert!(
                probe["parameter_gradients"]["groups"][group]["l2_norm"]
                    .as_f64()
                    .unwrap()
                    > 0.0
            );
        }

        let episodes = build_episodes(&examples, 16);
        let features = continuous_feature_tensor(&examples, vocab, true).unwrap();
        let actual = trainer
            .train_continuous_masked_supervised_batch(&episodes, &features, 0.001)
            .unwrap();
        let probe_norm = probe["parameter_gradients"]["total"]["l2_norm"]
            .as_f64()
            .unwrap();
        assert!((probe_norm - actual.grad_norm).abs() < 1e-12);
        assert_eq!(trainer.step_count(), 1);
    }

    #[test]
    fn prediction_jsonl_uses_create_new_and_writes_only_one_record_per_line() {
        let suffix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "cra-bdd-predictions-{}-{suffix}.jsonl",
            std::process::id()
        ));
        let records = vec![
            serde_json::json!({"sample_id":"a","split":"dev"}),
            serde_json::json!({"sample_id":"b","split":"dev"}),
        ];
        save_prediction_jsonl_new(&path, &records).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(lines[0]).unwrap(),
            records[0]
        );
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(lines[1]).unwrap(),
            records[1]
        );
        assert!(save_prediction_jsonl_new(&path, &records).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), text);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn uniform_weights_are_exactly_one_for_every_class() {
        let counts = [4063, 4456, 104, 29922, 7026, 3905];
        assert_eq!(
            ClassWeighting::parse("uniform").unwrap(),
            ClassWeighting::Uniform
        );
        assert_eq!(
            class_weights_from_train_counts(&counts, ClassWeighting::Uniform).unwrap(),
            vec![1.0; LABELS.len()]
        );
    }

    #[test]
    fn inverse_frequency_weights_match_full_train_reference_counts_and_mean_one() {
        let train_counts = [4063usize, 4456, 104, 29922, 7026, 3905];
        let total: usize = train_counts.iter().sum();
        let weights =
            class_weights_from_train_counts(&train_counts, ClassWeighting::InverseFrequency)
                .unwrap();
        for (count, weight) in train_counts.iter().zip(&weights) {
            let expected = total as f64 / (LABELS.len() as f64 * *count as f64);
            assert!((weight - expected).abs() < 1e-12);
        }
        let sample_weighted_mean = train_counts
            .iter()
            .zip(&weights)
            .map(|(count, weight)| *count as f64 * weight)
            .sum::<f64>()
            / total as f64;
        assert!((sample_weighted_mean - 1.0).abs() < 1e-12);
        assert_eq!(
            ClassWeighting::parse("inverse-frequency").unwrap(),
            ClassWeighting::InverseFrequency
        );
    }

    #[test]
    fn weighted_continuous_training_with_unit_weights_matches_uniform_api() {
        let pixels = vec![96u8, 144, 192]
            .into_iter()
            .cycle()
            .take(16 * 16 * 3)
            .collect::<Vec<_>>();
        let (tokens, continuous_features) =
            encode_continuous_features(16, 16, PixelFormat::RGB24, &pixels, 4, 56).unwrap();
        let examples = [
            Example {
                tokens: tokens.clone(),
                label: 3,
                continuous_features: Some(continuous_features.clone()),
            },
            Example {
                tokens,
                label: 5,
                continuous_features: Some(continuous_features),
            },
        ];
        let episodes = build_episodes(&examples, 16);
        let features = continuous_feature_tensor(&examples, 56, true).unwrap();
        let config = LmConfig::new(56, 4, 1, 1, 19).unwrap();
        let make_trainer = || {
            let model = GeneralCraLm::new(config, init_lm(&config, 71)).unwrap();
            Trainer::new(
                model,
                TrainConfig {
                    lr: 0.001,
                    beta1: 0.9,
                    beta2: 0.95,
                    epsilon: 1e-8,
                    weight_decay: 0.0,
                    max_grad_norm: 1.0,
                },
            )
            .unwrap()
        };
        let mut uniform = make_trainer();
        let mut weighted = make_trainer();
        let uniform_report = uniform
            .train_continuous_masked_supervised_batch(&episodes, &features, 0.001)
            .unwrap();
        let weighted_unit_report = weighted
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &episodes,
                &features,
                &[1.0, 1.0],
                0.001,
            )
            .unwrap();
        let mut weighted_scaled = make_trainer();
        let weighted_scaled_report = weighted_scaled
            .train_continuous_masked_supervised_batch_with_batch_mean_episode_weights(
                &episodes,
                &features,
                &[3.0, 3.0],
                0.001,
            )
            .unwrap();
        assert_eq!(uniform.step_count(), weighted.step_count());
        assert!((uniform_report.grad_norm - weighted_unit_report.grad_norm).abs() < 1e-12);
        assert!(uniform_report.grad_norm > 0.0);
        assert!(
            (weighted_scaled_report.grad_norm / uniform_report.grad_norm - 3.0).abs() < 1e-10,
            "batch-mean weight scale must be retained"
        );
        let uniform_weights = uniform.model().weights();
        let weighted_weights = weighted.model().weights();
        assert_eq!(uniform_weights.len(), weighted_weights.len());
        let mut weighted_tensors = weighted_weights.iter();
        for (uniform_name, uniform_tensor) in uniform_weights.iter() {
            let (weighted_name, weighted_tensor) = weighted_tensors.next().unwrap();
            assert_eq!(uniform_name, weighted_name);
            assert_eq!(uniform_tensor.shape(), weighted_tensor.shape());
            for (left, right) in uniform_tensor.data().iter().zip(weighted_tensor.data()) {
                assert!(
                    (left - right).abs() < 1e-12,
                    "{uniform_name}: {left} != {right}"
                );
            }
        }
    }

    #[test]
    fn sqrt_inverse_weights_use_full_train_counts_and_match_reference_recipe() {
        let mut train_manifest = Vec::new();
        for (label, count) in [4usize, 9, 1, 16, 25, 36].into_iter().enumerate() {
            let base = train_manifest.len();
            train_manifest.extend((0..count).map(|index| sample(base + index, label)));
        }
        let full_train_counts = manifest_class_counts(&train_manifest);
        assert_eq!(full_train_counts, [4, 9, 1, 16, 25, 36]);
        let balanced_subset = select_samples(&train_manifest, 6, Sampling::Balanced, 7).unwrap();
        assert_eq!(manifest_class_counts(&balanced_subset), [1; 6]);
        let full_train_weights =
            class_weights_from_train_counts(&full_train_counts, ClassWeighting::SqrtInverse)
                .unwrap();
        let subset_weights = class_weights_from_train_counts(
            &manifest_class_counts(&balanced_subset),
            ClassWeighting::SqrtInverse,
        )
        .unwrap();
        assert_ne!(full_train_weights, subset_weights);
        let weighted_mean = full_train_counts
            .iter()
            .zip(&full_train_weights)
            .map(|(count, weight)| *count as f64 * weight)
            .sum::<f64>()
            / full_train_counts.iter().sum::<usize>() as f64;
        assert!((weighted_mean - 1.0).abs() < 1e-12);

        let reference_counts = [4063, 4456, 104, 29922, 7026, 3905];
        let reference_weights =
            class_weights_from_train_counts(&reference_counts, ClassWeighting::SqrtInverse)
                .unwrap();
        let expected = [1.6874, 1.6113, 10.5472, 0.6218, 1.2832, 1.7212];
        for (actual, expected) in reference_weights.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-4, "{actual} != {expected}");
        }
    }

    #[test]
    fn sqrt_inverse_weights_reject_missing_training_classes() {
        assert!(
            class_weights_from_train_counts(&[4, 0, 3, 8, 9, 12], ClassWeighting::SqrtInverse)
                .is_err()
        );
        assert!(
            class_weights_from_train_counts(&[4, 0, 3, 8, 9, 12], ClassWeighting::InverseFrequency)
                .is_err()
        );
    }

    #[test]
    fn split_validation_rejects_duplicate_group_leakage() {
        let train = vec![sample(0, 0)];
        let mut dev = vec![sample(1, 1)];
        dev[0].duplicate_group_id = train[0].duplicate_group_id.clone();
        assert!(validate_split_isolation(&train, &dev).is_err());
    }

    #[test]
    fn evaluation_schedule_runs_interval_epochs_and_always_the_final_epoch() {
        let evaluated: Vec<usize> = (1..=5)
            .filter(|&epoch| should_evaluate_epoch(epoch, 5, 3))
            .collect();
        assert_eq!(evaluated, [3, 5]);

        let evaluated_every_epoch: Vec<usize> = (1..=4)
            .filter(|&epoch| should_evaluate_epoch(epoch, 4, 1))
            .collect();
        assert_eq!(evaluated_every_epoch, [1, 2, 3, 4]);

        let evaluated_with_large_interval: Vec<usize> = (1..=4)
            .filter(|&epoch| should_evaluate_epoch(epoch, 4, 9))
            .collect();
        assert_eq!(evaluated_with_large_interval, [4]);
    }

    #[test]
    fn evaluation_summary_keeps_true_label_rows_prediction_columns_and_class_ce() {
        let mut confusion = [[0usize; LABELS.len()]; LABELS.len()];
        let mut conditional_ce_sums = [0.0; LABELS.len()];
        record_class_prediction(&mut confusion, &mut conditional_ce_sums, 0, 1, 1.0);
        record_class_prediction(&mut confusion, &mut conditional_ce_sums, 0, 0, 3.0);
        record_class_prediction(&mut confusion, &mut conditional_ce_sums, 2, 5, 4.5);
        record_class_prediction(&mut confusion, &mut conditional_ce_sums, 5, 2, 2.5);

        let serialized = serde_json::to_value(confusion).unwrap();
        let matrix_rows = serialized.as_array().unwrap();
        assert_eq!(matrix_rows.len(), 6);
        assert!(
            matrix_rows
                .iter()
                .all(|row| row.as_array().unwrap().len() == 6)
        );
        assert_eq!(matrix_rows[0][0], 1);
        assert_eq!(matrix_rows[0][1], 1);
        assert_eq!(matrix_rows[2][5], 1);
        assert_eq!(matrix_rows[5][2], 1);
        assert_eq!(LABELS[0], "rainy");
        assert_eq!(LABELS[5], "partly_cloudy");

        let per_class = conditional_ce_metrics_by_class(&confusion, &conditional_ce_sums);
        assert_eq!(per_class[0]["label"], "rainy");
        assert_eq!(per_class[0]["support"], 2);
        assert_eq!(per_class[0]["mean_conditional_ce"].as_f64(), Some(2.0));
        assert_eq!(per_class[1]["support"], 0);
        assert_eq!(per_class[1]["mean_conditional_ce"], serde_json::Value::Null);
        assert_eq!(per_class[2]["label"], "foggy");
        assert_eq!(per_class[2]["support"], 1);
        assert_eq!(per_class[2]["mean_conditional_ce"].as_f64(), Some(4.5));
        assert_eq!(per_class[5]["support"], 1);
        assert_eq!(per_class[5]["mean_conditional_ce"].as_f64(), Some(2.5));
    }

    #[test]
    fn class_score_matrices_are_stable_support_averages_and_expose_head_bias() {
        let extreme =
            stable_class_probabilities(&[1000.0, 999.0, 998.0, 997.0, 996.0, 995.0]).unwrap();
        assert!(extreme.iter().all(|probability| probability.is_finite()));
        assert!((extreme.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(stable_class_probabilities(&[f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());

        let mut confusion = [[0usize; LABELS.len()]; LABELS.len()];
        let mut probability_sums = [[0.0; LABELS.len()]; LABELS.len()];
        let mut logit_sums = [[0.0; LABELS.len()]; LABELS.len()];
        confusion[0][1] = 1;
        accumulate_class_score_sums(
            0,
            &[0.2, 0.8, 0.0, 0.0, 0.0, 0.0],
            &[2.0, 8.0, 0.0, 0.0, 0.0, 0.0],
            &mut probability_sums,
            &mut logit_sums,
        );
        confusion[0][0] = 1;
        accumulate_class_score_sums(
            0,
            &[0.6, 0.4, 0.0, 0.0, 0.0, 0.0],
            &[6.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            &mut probability_sums,
            &mut logit_sums,
        );
        confusion[2][5] = 1;
        accumulate_class_score_sums(
            2,
            &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            &[0.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            &mut probability_sums,
            &mut logit_sums,
        );
        let probability_means = mean_score_matrix_by_true_label(&confusion, &probability_sums);
        let logit_means = mean_score_matrix_by_true_label(&confusion, &logit_sums);
        assert!((probability_means[0][0].as_f64().unwrap() - 0.4).abs() < 1e-12);
        assert!((probability_means[0][1].as_f64().unwrap() - 0.6).abs() < 1e-12);
        assert_eq!(logit_means[0][0].as_f64(), Some(4.0));
        assert_eq!(logit_means[0][1].as_f64(), Some(6.0));
        assert_eq!(probability_means[1], serde_json::Value::Null);
        assert_eq!(logit_means[1], serde_json::Value::Null);
        assert_eq!(probability_means[2][5].as_f64(), Some(1.0));
        assert_eq!(logit_means[2][5].as_f64(), Some(10.0));

        let mut bias = vec![0.0; 56];
        for class in 0..LABELS.len() {
            bias[50 + class] = class as f64 + 0.25;
        }
        let bias_report = lm_head_class_bias_by_label(&bias, 50).unwrap();
        assert_eq!(bias_report[0]["label"], "rainy");
        assert_eq!(bias_report[0]["token_id"], 50);
        assert_eq!(bias_report[0]["bias"].as_f64(), Some(0.25));
        assert_eq!(bias_report[5]["label"], "partly_cloudy");
        assert_eq!(bias_report[5]["token_id"], 55);
        assert_eq!(bias_report[5]["bias"].as_f64(), Some(5.25));

        let logits = [1.0, 2.0, -10.0, -10.0, -10.0, -10.0];
        let class_bias = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        let original_prediction = top_class_index(&logits);
        let bias_subtracted_prediction =
            top_class_index(&subtract_class_bias(&logits, &class_bias));
        assert_eq!(original_prediction, 1);
        assert_eq!(bias_subtracted_prediction, 0);
        let mut original_confusion = [[0usize; LABELS.len()]; LABELS.len()];
        let mut ce_sums = [0.0; LABELS.len()];
        record_class_prediction(
            &mut original_confusion,
            &mut ce_sums,
            0,
            original_prediction,
            0.5,
        );
        let mut bias_diagnostic_confusion = [[0usize; LABELS.len()]; LABELS.len()];
        bias_diagnostic_confusion[0][bias_subtracted_prediction] += 1;
        assert_eq!(original_confusion[0][1], 1);
        assert_eq!(original_confusion[0][0], 0);
        assert_eq!(bias_diagnostic_confusion[0][0], 1);
        let adjusted_recalls = class_recall_metrics(&bias_diagnostic_confusion);
        assert_eq!(adjusted_recalls[0]["support"], 1);
        assert_eq!(adjusted_recalls[0]["recall"].as_f64(), Some(1.0));
        assert_eq!(adjusted_recalls[1]["recall"], serde_json::Value::Null);
    }

    #[test]
    fn rgb_patch_encoder_is_lossy_but_shape_is_fixed() {
        let pixels = vec![
            255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 10, 10, 10, 10, 10, 10, 20, 20, 20, 20,
            20, 20, 30, 30, 30, 30, 30, 30, 40, 40, 40, 40, 40, 40,
        ];
        let tokens = image_tokens(4, 3, PixelFormat::RGB24, &pixels, 2, 16).unwrap();
        assert_eq!(tokens.len(), 12);
        assert!(tokens.iter().all(|token| (1..=48).contains(token)));
        assert_eq!(&tokens[..3], &[8, 24, 33]);
    }

    #[test]
    fn class_targets_follow_requested_six_label_order() {
        assert_eq!(
            LABELS,
            [
                "rainy",
                "snowy",
                "foggy",
                "clear",
                "overcast",
                "partly_cloudy"
            ]
        );
        assert_eq!(vocab_size(16), 56);
        assert_eq!(class_token_base(16), 50);
        let example = Example {
            tokens: vec![0, 1, 2, 50],
            label: 5,
            continuous_features: None,
        };
        let episodes = build_episodes(&[example], 16);
        assert_eq!(episodes[0].targets[0].target_token_id, 55);
        assert_eq!(episodes[0].targets[0].token_position, 4);
        assert_eq!(episodes[0].token_ids.len(), 5);
        assert_eq!(
            episodes[0].targets[0].allowed_token_ids,
            [50, 51, 52, 53, 54, 55]
        );
    }

    #[test]
    fn prediction_requires_explicit_preprocessing_and_checkpoint_without_output_path() {
        let all_missing = (false, false, false, false, false);
        assert!(
            validate_prediction_arguments(
                true,
                false,
                true,
                false,
                false,
                true,
                true,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                false,
                false,
                false,
                true,
                true,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                false,
                false,
                true,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                false,
                true,
                true,
                false,
                InputMode::Continuous
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                true,
                false,
                true,
                true,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                true,
                true,
                true,
                true,
                InputMode::Discrete
            )
            .is_err()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                false,
                true,
                true,
                false,
                InputMode::Discrete
            )
            .is_ok()
        );
        assert!(
            validate_prediction_arguments(
                true,
                true,
                true,
                false,
                false,
                true,
                false,
                true,
                InputMode::Continuous
            )
            .is_ok()
        );
        assert!(
            validate_prediction_arguments(
                all_missing.0,
                all_missing.1,
                all_missing.2,
                all_missing.3,
                all_missing.4,
                false,
                false,
                false,
                InputMode::Discrete,
            )
            .is_ok()
        );
    }

    #[test]
    fn single_image_prediction_matches_evaluation_and_never_updates_or_reads_labels() {
        let jpeg = include_bytes!("testdata/bdd_synthetic_rgb_16x16.jpg");
        for input_mode in [InputMode::Discrete, InputMode::Continuous] {
            let config = LmConfig::new(56, 4, 1, 1, 51).unwrap();
            let trainer = prediction_test_trainer(config);
            let step_before = trainer.step_count();
            let prepared = prepare_image_bytes(jpeg, input_mode, 4, 4, 16).unwrap();
            let prediction = predict_prepared_image(
                &trainer,
                &prepared,
                input_mode,
                4,
                4,
                16,
                Path::new("synthetic-checkpoint.cra"),
            )
            .unwrap();
            let probabilities = prediction["conditional_class_probabilities"]
                .as_array()
                .unwrap();
            assert_eq!(probabilities.len(), LABELS.len());
            let probability_sum = probabilities
                .iter()
                .map(|entry| entry["probability"].as_f64().unwrap())
                .sum::<f64>();
            assert!((probability_sum - 1.0).abs() < 1e-12);
            assert_eq!(prediction["checkpoint"]["step"], step_before);
            assert_eq!(prediction["input"]["mode"], input_mode.as_str());
            assert_eq!(
                prediction["result_kind"],
                "single_image_prediction_not_benchmark_score"
            );
            assert_eq!(prediction["data_usage"]["train_manifest_read"], false);
            assert_eq!(prediction["data_usage"]["dev_manifest_read"], false);
            assert_eq!(prediction["data_usage"]["ground_truth_label_read"], false);
            assert_eq!(prediction["data_usage"]["training_performed"], false);
            assert_eq!(prediction["data_usage"]["optimizer_updated"], false);
            assert!(prediction.get("ground_truth_label").is_none());
            assert!(prediction.get("label").is_none());
            assert!(
                prediction["preprocessing_warning"]
                    .as_str()
                    .unwrap()
                    .contains("does not store preprocessing semantics")
            );

            // The label exists only in this separate evaluate fixture; the prediction API
            // receives PreparedImageInput, which has no label field.
            let example = Example {
                tokens: prepared.tokens.clone(),
                label: 2,
                continuous_features: prepared.continuous_features.clone(),
            };
            let evaluated = evaluate(&trainer, &[example], 1, 56, 16, input_mode).unwrap();
            let evaluated_probabilities =
                &evaluated["mean_conditional_class_probabilities_by_true_label"]["values"][2];
            let evaluated_logits = &evaluated["mean_class_logits_by_true_label"]["values"][2];
            let prediction_logits = prediction["conditional_class_logits"].as_array().unwrap();
            for class in 0..LABELS.len() {
                assert_eq!(probabilities[class]["label"], LABELS[class]);
                assert_eq!(prediction_logits[class]["label"], LABELS[class]);
                let predicted_probability = probabilities[class]["probability"].as_f64().unwrap();
                let predicted_logit = prediction_logits[class]["logit"].as_f64().unwrap();
                assert!(
                    (predicted_probability - evaluated_probabilities[class].as_f64().unwrap())
                        .abs()
                        < 1e-12
                );
                assert!(
                    (predicted_logit - evaluated_logits[class].as_f64().unwrap()).abs() < 1e-12
                );
            }
            assert_eq!(trainer.step_count(), step_before);
        }
    }

    #[test]
    fn prediction_rejects_checkpoint_vocab_and_position_capacity_mismatches() {
        let jpeg = include_bytes!("testdata/bdd_synthetic_rgb_16x16.jpg");
        let prepared = prepare_image_bytes(jpeg, InputMode::Continuous, 4, 4, 16).unwrap();
        let wrong_vocab = prediction_test_trainer(LmConfig::new(64, 4, 1, 1, 51).unwrap());
        assert!(
            predict_prepared_image(
                &wrong_vocab,
                &prepared,
                InputMode::Continuous,
                4,
                4,
                16,
                Path::new("wrong-vocab.cra"),
            )
            .is_err()
        );

        let too_short = prediction_test_trainer(LmConfig::new(56, 4, 1, 1, 17).unwrap());
        assert!(
            predict_prepared_image(
                &too_short,
                &prepared,
                InputMode::Continuous,
                4,
                4,
                16,
                Path::new("too-short.cra"),
            )
            .is_err()
        );
    }

    #[test]
    fn checkpoint_round_trips_and_never_overwrites() {
        let config = LmConfig::new(8, 4, 1, 1, 3).unwrap();
        let model = GeneralCraLm::new(config, init_lm(&config, 123)).unwrap();
        let trainer = Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let path =
            std::env::temp_dir().join(format!("cra-bdd-checkpoint-{}.cra", std::process::id()));
        let _ = fs::remove_file(&path);
        save_checkpoint_new(&trainer, &path).unwrap();
        let restored = Trainer::load_checkpoint(&path).unwrap();
        assert_eq!(restored.step_count(), 0);
        validate_checkpoint_compatibility(&restored, &config, 3).unwrap();
        let mismatched = LmConfig::new(8, 5, 1, 1, 3).unwrap();
        assert!(validate_checkpoint_compatibility(&restored, &mismatched, 3).is_err());
        let too_long = LmConfig::new(8, 4, 1, 1, 2).unwrap();
        assert!(validate_checkpoint_compatibility(&restored, &too_long, 3).is_err());

        fs::write(&path, b"preserve-existing-checkpoint").unwrap();
        assert!(save_checkpoint_new(&trainer, &path).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"preserve-existing-checkpoint");
        let _ = fs::remove_file(path);
    }

    #[test]
    fn checkpoint_resume_preserves_optimizer_trajectory() {
        let config = LmConfig::new(56, 4, 1, 1, 5).unwrap();
        let model = GeneralCraLm::new(config, init_lm(&config, 123)).unwrap();
        let mut uninterrupted = Trainer::new(
            model,
            TrainConfig {
                lr: 0.001,
                beta1: 0.9,
                beta2: 0.95,
                epsilon: 1e-8,
                weight_decay: 0.0,
                max_grad_norm: 1.0,
            },
        )
        .unwrap();
        let example = Example {
            tokens: vec![0, 1, 2, 50],
            label: 5,
            continuous_features: None,
        };
        let batch = build_episodes(std::slice::from_ref(&example), 16);
        uninterrupted
            .train_masked_supervised_batch(&batch, 0.001)
            .unwrap();
        let checkpoint =
            std::env::temp_dir().join(format!("cra-bdd-resume-{}.cra", std::process::id()));
        let expected_path = std::env::temp_dir().join(format!(
            "cra-bdd-resume-expected-{}.cra",
            std::process::id()
        ));
        let actual_path =
            std::env::temp_dir().join(format!("cra-bdd-resume-actual-{}.cra", std::process::id()));
        for path in [&checkpoint, &expected_path, &actual_path] {
            let _ = fs::remove_file(path);
        }
        save_checkpoint_new(&uninterrupted, &checkpoint).unwrap();
        let mut resumed = Trainer::load_checkpoint(&checkpoint).unwrap();
        assert_eq!(resumed.step_count(), 1);
        uninterrupted
            .train_masked_supervised_batch(&batch, 0.001)
            .unwrap();
        resumed
            .train_masked_supervised_batch(&batch, 0.001)
            .unwrap();
        assert_eq!(uninterrupted.step_count(), 2);
        assert_eq!(resumed.step_count(), 2);
        save_checkpoint_new(&uninterrupted, &expected_path).unwrap();
        save_checkpoint_new(&resumed, &actual_path).unwrap();
        assert_eq!(
            fs::read(&expected_path).unwrap(),
            fs::read(&actual_path).unwrap()
        );
        for path in [checkpoint, expected_path, actual_path] {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn continuous_encoder_uses_normalized_patch_values_and_separate_control_features() {
        assert_eq!(
            InputMode::Continuous.as_str(),
            "continuous_rgb_patch_features"
        );
        let pixel = [128, 64, 255];
        let pixels: Vec<u8> = pixel.into_iter().cycle().take(16 * 16 * 3).collect();
        let (tokens, features) =
            encode_continuous_features(16, 16, PixelFormat::RGB24, &pixels, 4, 56).unwrap();

        assert_eq!(tokens.len(), 1 + CONTINUOUS_GRID * CONTINUOUS_GRID + 1);
        assert_eq!(3 * CONTINUOUS_GRID * CONTINUOUS_GRID + 3, 51);
        assert_eq!(tokens[0], 0);
        assert_eq!(tokens[17], 49);
        assert_eq!(features.len(), tokens.len() * 56);
        assert_eq!(features[CONTINUOUS_BOS_FEATURE], 1.0);
        assert_eq!(features[CONTINUOUS_QUERY_FEATURE], 0.0);
        let first_patch = &features[56..112];
        assert_eq!(first_patch[0], 0.0);
        assert_eq!(first_patch[1], 128.0 / 255.0 * CONTINUOUS_PATCH_SCALE);
        assert_eq!(first_patch[17], 64.0 / 255.0 * CONTINUOUS_PATCH_SCALE);
        assert_eq!(first_patch[33], CONTINUOUS_PATCH_SCALE);
        let all_white: Vec<u8> = [255, 255, 255]
            .into_iter()
            .cycle()
            .take(16 * 16 * 3)
            .collect();
        let (_, bounded_features) =
            encode_continuous_features(16, 16, PixelFormat::RGB24, &all_white, 4, 56).unwrap();
        let white_patch = &bounded_features[56..112][1..=CONTINUOUS_PATCH_FEATURES];
        let squared_norm: f64 = white_patch.iter().map(|value| value * value).sum();
        assert!(squared_norm <= 1.0 + 1e-12);
        assert!(
            first_patch[CONTINUOUS_QUERY_FEATURE..]
                .iter()
                .all(|value| *value == 0.0)
        );
        let query_row = &features[17 * 56..18 * 56];
        assert_eq!(query_row[CONTINUOUS_QUERY_FEATURE], 1.0);
        assert!(
            query_row[1..=CONTINUOUS_PATCH_FEATURES]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(
            features
                .chunks_exact(56)
                .all(|row| row[50..56].iter().all(|value| *value == 0.0))
        );
    }

    #[test]
    fn continuous_features_do_not_depend_on_class_label_and_target_row_is_zero() {
        let pixel = [32, 128, 224];
        let pixels: Vec<u8> = pixel.into_iter().cycle().take(16 * 16 * 3).collect();
        let (tokens, features) =
            encode_continuous_features(16, 16, PixelFormat::RGB24, &pixels, 4, 56).unwrap();
        let examples = [
            Example {
                tokens: tokens.clone(),
                label: 0,
                continuous_features: Some(features.clone()),
            },
            Example {
                tokens,
                label: 5,
                continuous_features: Some(features),
            },
        ];
        let tensor = continuous_feature_tensor(&examples, 56, true).unwrap();
        assert_eq!(tensor.shape(), &[2, 19, 56]);
        let row_len = 19 * 56;
        assert_eq!(
            &tensor.data()[..row_len],
            &tensor.data()[row_len..2 * row_len],
            "class labels must not alter continuous inputs"
        );
        assert!(
            tensor.data()[18 * 56..19 * 56]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(
            tensor.data()[row_len + 18 * 56..2 * row_len]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert_eq!(
            build_episodes(&examples, 16)[0].targets[0].target_token_id,
            50
        );
        assert_eq!(
            build_episodes(&examples, 16)[1].targets[0].target_token_id,
            55
        );
    }

    #[test]
    fn continuous_grid_six_keeps_feature_vocab_labels_and_position_capacity() {
        let pixel = [40, 120, 240];
        let source_side = 48;
        let pixels: Vec<u8> = pixel
            .into_iter()
            .cycle()
            .take(source_side * source_side * 3)
            .collect();
        let (tokens, features) = encode_continuous_features(
            source_side,
            source_side,
            PixelFormat::RGB24,
            &pixels,
            6,
            56,
        )
        .unwrap();
        assert_eq!(tokens.len(), 38);
        assert_eq!(tokens[37], 49);
        assert_eq!(features.len(), 38 * 56);
        assert!(
            features
                .chunks_exact(56)
                .all(|row| row[50..56].iter().all(|value| *value == 0.0))
        );

        let examples = [
            Example {
                tokens: tokens.clone(),
                label: 1,
                continuous_features: Some(features.clone()),
            },
            Example {
                tokens,
                label: 4,
                continuous_features: Some(features),
            },
        ];
        let training_features = continuous_feature_tensor(&examples, 56, true).unwrap();
        assert_eq!(training_features.shape(), &[2, 39, 56]);
        let row_len = 39 * 56;
        assert_eq!(
            &training_features.data()[..row_len],
            &training_features.data()[row_len..2 * row_len],
            "different class labels must share identical grid-6 input features"
        );
        assert!(
            training_features.data()[38 * 56..39 * 56]
                .iter()
                .all(|value| *value == 0.0)
        );
        assert!(
            training_features.data()[39 * 56 + 38 * 56..2 * 39 * 56]
                .iter()
                .all(|value| *value == 0.0)
        );
        let episodes = build_episodes(&examples, 16);
        assert_eq!(episodes[0].targets[0].token_position, 38);
        assert_eq!(episodes[0].targets[0].target_token_id, 51);
        assert_eq!(episodes[1].targets[0].target_token_id, 54);
        assert!(validate_input_capacity(51, 39).is_ok());
        assert!(validate_input_capacity(38, 39).is_err());
        assert!(
            encode_continuous_features(
                source_side,
                source_side,
                PixelFormat::RGB24,
                &pixels,
                7,
                56
            )
            .is_err()
        );
    }
}
