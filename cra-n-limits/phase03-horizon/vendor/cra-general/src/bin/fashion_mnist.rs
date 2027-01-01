//! Small CPU-only Fashion-MNIST classification smoke for the general CRA.
//!
//! Inputs are deliberately lossy: each non-overlapping grayscale patch is
//! averaged, quantized into a token, and read in raster order. A single class
//! token is supervised after a query token with full-vocabulary CE. This is a
//! pipeline feasibility probe, not a frozen architecture comparison.

use std::error::Error;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cra_general::LmConfig;
use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer};
use cra_general::weights::init_lm;
use serde_json::json;

const CLASS_COUNT: usize = 10;
const BOS_ID: usize = 0;
const IMAGE_TOKEN_BASE: usize = 1;
const SPLIT_SEED: u64 = 0x2026_1206;

#[derive(Debug)]
struct Args {
    images: PathBuf,
    labels: PathBuf,
    epochs: usize,
    batch_size: usize,
    train_limit: usize,
    dev_limit: usize,
    seed: u64,
    width: usize,
    slots: usize,
    pair_cap: usize,
    patch_size: usize,
    bins: usize,
    learning_rate: f64,
}

impl Args {
    fn parse() -> Result<Option<Self>, Box<dyn Error>> {
        let home = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_default();
        let root = home.join(".cache/cra-vision/fashion-mnist");
        let mut args = Self {
            images: root.join("train-images-idx3-ubyte"),
            labels: root.join("train-labels-idx1-ubyte"),
            epochs: 1,
            batch_size: 16,
            train_limit: 1024,
            dev_limit: 256,
            seed: 42,
            width: 16,
            slots: 2,
            pair_cap: 2,
            patch_size: 7,
            bins: 16,
            learning_rate: 0.001,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            if flag == "--help" || flag == "-h" {
                print_help();
                return Ok(None);
            }
            let value = it
                .next()
                .ok_or_else(|| invalid(format!("missing value for {flag}")))?;
            match flag.as_str() {
                "--train-images" => args.images = value.into(),
                "--train-labels" => args.labels = value.into(),
                "--epochs" => args.epochs = parse_num(&flag, &value)?,
                "--batch-size" => args.batch_size = parse_num(&flag, &value)?,
                "--train-limit" => args.train_limit = parse_num(&flag, &value)?,
                "--dev-limit" => args.dev_limit = parse_num(&flag, &value)?,
                "--seed" => args.seed = parse_num(&flag, &value)?,
                "--width" => args.width = parse_num(&flag, &value)?,
                "--slots" => args.slots = parse_num(&flag, &value)?,
                "--pair-cap" => args.pair_cap = parse_num(&flag, &value)?,
                "--patch-size" => args.patch_size = parse_num(&flag, &value)?,
                "--bins" => args.bins = parse_num(&flag, &value)?,
                "--learning-rate" => args.learning_rate = value.parse()?,
                _ => return Err(invalid(format!("unknown option {flag}")).into()),
            }
        }
        if args.epochs == 0
            || args.batch_size == 0
            || args.train_limit < CLASS_COUNT
            || args.dev_limit < CLASS_COUNT
        {
            return Err(invalid(
                "epochs and batch size must be positive; train/dev limits must be at least 10 to include every class".into(),
            )
            .into());
        }
        if !(2..=256).contains(&args.bins) {
            return Err(invalid("bins must be in 2..=256".into()).into());
        }
        if args.patch_size == 0 {
            return Err(invalid("patch size must be positive".into()).into());
        }
        if args.width == 0 || args.slots == 0 || args.pair_cap == 0 {
            return Err(invalid("width, slots, and pair cap must be positive".into()).into());
        }
        if !args.learning_rate.is_finite() || args.learning_rate <= 0.0 {
            return Err(invalid("learning rate must be finite and positive".into()).into());
        }
        Ok(Some(args))
    }
}

fn print_help() {
    println!(
        "fashion-mnist [--train-images PATH] [--train-labels PATH] [--epochs N] [--batch-size N] [--train-limit N] [--dev-limit N] [--seed N] [--width N] [--slots N] [--pair-cap N] [--patch-size N] [--bins N] [--learning-rate FLOAT]"
    );
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn parse_num<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, Box<dyn Error>>
where
    T::Err: Error + 'static,
{
    value
        .parse()
        .map_err(|error| invalid(format!("invalid {name}: {error}")).into())
}

#[derive(Debug)]
struct Dataset {
    rows: usize,
    cols: usize,
    pixels: Vec<u8>,
    labels: Vec<u8>,
}

impl Dataset {
    fn read(images: &Path, labels: &Path) -> Result<Self, Box<dyn Error>> {
        let image_bytes = fs::read(images)?;
        let label_bytes = fs::read(labels)?;
        let (count, rows, cols, pixels) = parse_images(&image_bytes)?;
        let labels = parse_labels(&label_bytes)?;
        if labels.len() != count {
            return Err(invalid(format!(
                "IDX count mismatch: {count} images but {} labels",
                labels.len()
            ))
            .into());
        }
        if labels
            .iter()
            .any(|&label| usize::from(label) >= CLASS_COUNT)
        {
            return Err(invalid("Fashion-MNIST labels must be in 0..10".into()).into());
        }
        Ok(Self {
            rows,
            cols,
            pixels,
            labels,
        })
    }

    fn image_count(&self) -> usize {
        self.labels.len()
    }

    fn encode(&self, index: usize, patch: usize, bins: usize) -> Vec<usize> {
        let patches_y = self.rows / patch;
        let patches_x = self.cols / patch;
        let query_id = IMAGE_TOKEN_BASE + bins;
        let mut tokens = Vec::with_capacity(2 + patches_y * patches_x);
        tokens.push(BOS_ID);
        let image_offset = index * self.rows * self.cols;
        let patch_area = (patch * patch) as u32;
        for py in 0..patches_y {
            for px in 0..patches_x {
                let mut sum = 0u32;
                for dy in 0..patch {
                    for dx in 0..patch {
                        let y = py * patch + dy;
                        let x = px * patch + dx;
                        sum += u32::from(self.pixels[image_offset + y * self.cols + x]);
                    }
                }
                let mean = (sum / patch_area) as usize;
                let bin = (mean * bins / 256).min(bins - 1);
                tokens.push(IMAGE_TOKEN_BASE + bin);
            }
        }
        tokens.push(query_id);
        tokens
    }
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, Box<dyn Error>> {
    let raw: [u8; 4] = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| invalid("truncated IDX header".into()))?
        .try_into()?;
    Ok(u32::from_be_bytes(raw))
}

fn parse_images(bytes: &[u8]) -> Result<(usize, usize, usize, Vec<u8>), Box<dyn Error>> {
    if read_u32(bytes, 0)? != 2051 {
        return Err(invalid("image IDX magic must be 2051".into()).into());
    }
    let count = usize::try_from(read_u32(bytes, 4)?)?;
    let rows = usize::try_from(read_u32(bytes, 8)?)?;
    let cols = usize::try_from(read_u32(bytes, 12)?)?;
    if count == 0 || rows == 0 || cols == 0 {
        return Err(invalid("IDX image count and dimensions must be positive".into()).into());
    }
    let expected = count
        .checked_mul(rows)
        .and_then(|value| value.checked_mul(cols))
        .and_then(|value| value.checked_add(16))
        .ok_or_else(|| invalid("IDX image dimensions overflow".into()))?;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "image IDX length is {}, expected {expected}",
            bytes.len()
        ))
        .into());
    }
    Ok((count, rows, cols, bytes[16..].to_vec()))
}

fn parse_labels(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    if read_u32(bytes, 0)? != 2049 {
        return Err(invalid("label IDX magic must be 2049".into()).into());
    }
    let count = usize::try_from(read_u32(bytes, 4)?)?;
    let expected = count
        .checked_add(8)
        .ok_or_else(|| invalid("IDX label count overflow".into()))?;
    if count == 0 || bytes.len() != expected {
        return Err(invalid(format!(
            "label IDX length is {}, expected {expected}",
            bytes.len()
        ))
        .into());
    }
    Ok(bytes[8..].to_vec())
}

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            values.swap(i, j);
        }
    }
}

fn stratified_split(data: &Dataset) -> (Vec<usize>, Vec<usize>) {
    let mut train = Vec::new();
    let mut dev = Vec::new();
    for class in 0..CLASS_COUNT {
        let mut indices: Vec<usize> = data
            .labels
            .iter()
            .enumerate()
            .filter_map(|(index, &label)| (usize::from(label) == class).then_some(index))
            .collect();
        Rng(SPLIT_SEED ^ class as u64).shuffle(&mut indices);
        let dev_count = if indices.len() > 1 {
            (indices.len() / 10).max(1)
        } else {
            0
        };
        let split = indices.len().saturating_sub(dev_count);
        train.extend_from_slice(&indices[..split]);
        dev.extend_from_slice(&indices[split..]);
    }
    (train, dev)
}

fn balanced_limit(mut indices: Vec<usize>, labels: &[u8], limit: usize) -> Vec<usize> {
    let mut by_class: [Vec<usize>; CLASS_COUNT] = std::array::from_fn(|_| Vec::new());
    for index in indices.drain(..) {
        by_class[usize::from(labels[index])].push(index);
    }
    let mut result = Vec::with_capacity(limit.min(labels.len()));
    let mut positions = [0usize; CLASS_COUNT];
    while result.len() < limit {
        let before = result.len();
        for class in 0..CLASS_COUNT {
            if result.len() == limit {
                break;
            }
            if let Some(&index) = by_class[class].get(positions[class]) {
                result.push(index);
                positions[class] += 1;
            }
        }
        if result.len() == before {
            break;
        }
    }
    result
}

fn has_all_classes(indices: &[usize], labels: &[u8]) -> bool {
    let mut present = [false; CLASS_COUNT];
    for &index in indices {
        present[usize::from(labels[index])] = true;
    }
    present.into_iter().all(|value| value)
}

#[derive(Debug, Clone)]
struct Example {
    prefix: Vec<usize>,
    target: usize,
    label: usize,
}

fn examples(data: &Dataset, indices: &[usize], patch: usize, bins: usize) -> Vec<Example> {
    let class_base = IMAGE_TOKEN_BASE + bins + 1;
    indices
        .iter()
        .map(|&index| {
            let label = usize::from(data.labels[index]);
            Example {
                prefix: data.encode(index, patch, bins),
                target: class_base + label,
                label,
            }
        })
        .collect()
}

fn evaluate(
    trainer: &Trainer,
    examples: &[Example],
    batch_size: usize,
    vocab: usize,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let class_base = vocab - CLASS_COUNT;
    let query_position = examples[0].prefix.len() - 1;
    let mut confusion = [[0usize; CLASS_COUNT]; CLASS_COUNT];
    let mut loss_sum = 0.0;
    let mut class_loss_sum = 0.0;
    let mut full_vocab_correct = 0usize;
    let mut non_class_predictions = 0usize;
    for chunk in examples.chunks(batch_size) {
        let seq_len = chunk[0].prefix.len();
        let flat: Vec<i64> = chunk
            .iter()
            .flat_map(|example| example.prefix.iter().map(|&id| id as i64))
            .collect();
        let batch = TokenBatch::from_i64(vec![chunk.len(), seq_len], flat, None)?;
        let forward = trainer.model().forward_low_memory(&batch)?;
        let logits = forward.logits();
        for (row, example) in chunk.iter().enumerate() {
            let offset = (row * seq_len + query_position) * vocab;
            let scores = &logits.data()[offset..offset + vocab];
            loss_sum += cross_entropy(scores, example.target);
            class_loss_sum +=
                cross_entropy(&scores[class_base..class_base + CLASS_COUNT], example.label);
            let full_prediction = scores
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                .map(|(index, _)| index)
                .unwrap();
            full_vocab_correct += usize::from(full_prediction == example.target);
            non_class_predictions +=
                usize::from(!(class_base..class_base + CLASS_COUNT).contains(&full_prediction));
            let prediction = (0..CLASS_COUNT)
                .max_by(|&a, &b| scores[class_base + a].total_cmp(&scores[class_base + b]))
                .unwrap();
            confusion[example.label][prediction] += 1;
        }
    }
    let total = examples.len();
    let correct: usize = (0..CLASS_COUNT).map(|class| confusion[class][class]).sum();
    let mut f1_sum = 0.0;
    let mut per_class = Vec::with_capacity(CLASS_COUNT);
    for class in 0..CLASS_COUNT {
        let tp = confusion[class][class] as f64;
        let support: usize = confusion[class].iter().sum();
        let predicted: usize = (0..CLASS_COUNT).map(|truth| confusion[truth][class]).sum();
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
        per_class.push(json!({"label":class,"support":support,"f1":f1}));
    }
    Ok(json!({
        "examples":total,
        "class_conditional_accuracy":correct as f64 / total as f64,
        "full_vocabulary_top1_accuracy":full_vocab_correct as f64 / total as f64,
        "non_class_token_prediction_rate":non_class_predictions as f64 / total as f64,
        "macro_f1":f1_sum / CLASS_COUNT as f64,
        "mean_full_vocab_ce":loss_sum / total as f64,
        "mean_class_conditional_ce":class_loss_sum / total as f64,
        "per_class":per_class
    }))
}

fn cross_entropy(scores: &[f64], target: usize) -> f64 {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = scores.iter().map(|score| (score - max).exp()).sum();
    max + sum.ln() - scores[target]
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = Args::parse()? else {
        return Ok(());
    };
    let dataset = Dataset::read(&args.images, &args.labels)?;
    if dataset.rows % args.patch_size != 0 || dataset.cols % args.patch_size != 0 {
        return Err(invalid("patch size must divide both IDX image dimensions".into()).into());
    }
    let (train_all, dev_all) = stratified_split(&dataset);
    let train_ids = balanced_limit(train_all, &dataset.labels, args.train_limit);
    let dev_ids = balanced_limit(dev_all, &dataset.labels, args.dev_limit);
    if !has_all_classes(&train_ids, &dataset.labels) || !has_all_classes(&dev_ids, &dataset.labels)
    {
        return Err(invalid(
            "train/dev limits and source data must retain at least one example from all 10 classes"
                .into(),
        )
        .into());
    }
    let train = examples(&dataset, &train_ids, args.patch_size, args.bins);
    let dev = examples(&dataset, &dev_ids, args.patch_size, args.bins);
    let query_position = train[0].prefix.len() - 1;
    let sequence_len = train[0].prefix.len() + 1;
    let class_base = IMAGE_TOKEN_BASE + args.bins + 1;
    let vocab = class_base + CLASS_COUNT;
    let config = LmConfig::new(vocab, args.width, args.slots, args.pair_cap, sequence_len)?;
    let model = GeneralCraLm::new(config, init_lm(&config, args.seed))?;
    let mut trainer = Trainer::new(
        model,
        TrainConfig {
            lr: args.learning_rate,
            beta1: 0.9,
            beta2: 0.95,
            epsilon: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        },
    )?;
    let parameter_count: usize = trainer
        .model()
        .weights()
        .iter()
        .map(|(_, tensor)| tensor.numel())
        .sum();
    let cold_eval_started = Instant::now();
    let cold_dev = evaluate(&trainer, &dev, args.batch_size, vocab)?;
    let cold_dev_seconds = cold_eval_started.elapsed().as_secs_f64();
    let mut rng = Rng(args.seed);
    let train_started = Instant::now();
    let mut epoch_reports = Vec::with_capacity(args.epochs);
    let mut eval_seconds = 0.0;
    for epoch in 0..args.epochs {
        let mut order: Vec<usize> = (0..train.len()).collect();
        Rng(rng.next() ^ epoch as u64).shuffle(&mut order);
        for indices in order.chunks(args.batch_size) {
            let batch: Vec<MaskedSupervisedEpisode> = indices
                .iter()
                .map(|&i| {
                    let mut token_ids: Vec<i64> =
                        train[i].prefix.iter().map(|&id| id as i64).collect();
                    token_ids.push(train[i].target as i64);
                    MaskedSupervisedEpisode {
                        targets: vec![MaskedSupervisedTarget {
                            token_position: token_ids.len() - 1,
                            allowed_token_ids: (0..vocab as i64).collect(),
                            target_token_id: train[i].target as i64,
                        }],
                        token_ids,
                        candidate_memory: None,
                        feedback_seen: None,
                    }
                })
                .collect();
            trainer.train_masked_supervised_batch(&batch, args.learning_rate)?;
        }
        let eval_started = Instant::now();
        let metrics = evaluate(&trainer, &dev, args.batch_size, vocab)?;
        let elapsed = eval_started.elapsed().as_secs_f64();
        eval_seconds += elapsed;
        epoch_reports.push(json!({"epoch":epoch+1,"dev":metrics,"dev_seconds":elapsed}));
    }
    let train_seconds = train_started.elapsed().as_secs_f64() - eval_seconds;
    println!(
        "{}",
        json!({
            "schema":"cra-fashion-mnist-patch-token-smoke-v1",
            "status":"exploratory_single_arm_smoke",
            "dataset":{
                "name":"Fashion-MNIST IDX training file",
                "image_file":args.images,
                "label_file":args.labels,
                "image_count":dataset.image_count(),
                "rows":dataset.rows,
                "cols":dataset.cols,
                "fixed_split":{"method":"per-class deterministic shuffle; 90% train / 10% dev from the supplied training IDX only","seed":SPLIT_SEED,"train_used":train.len(),"dev_used":dev.len(),"official_test_used":false}
            },
            "input_representation":{
                "description":"lossy non-overlapping patch mean, floor-quantized into image tokens in raster order",
                "patch_size":args.patch_size,
                "bins":args.bins,
                "image_tokens":train[0].prefix.len()-2,
                "sequence_tokens_in_training":sequence_len,
                "query_position":query_position,
                "target_position":query_position+1,
                "full_vocabulary_size":vocab
            },
            "supervision":"one class token at the query successor; full-vocabulary masked cross-entropy",
            "model":{"arm":"GeneralCraLm","seed":args.seed,"width":args.width,"slots":args.slots,"pair_cap":args.pair_cap,"layers":1,"rounds":1,"parameters":parameter_count,"device":"cpu","precision":"f64"},
            "training":{"epochs":args.epochs,"batch_size":args.batch_size,"updates":trainer.step_count(),"learning_rate":args.learning_rate,"train_seconds":train_seconds,"dev_seconds":eval_seconds,"train_examples_per_second":(train.len()*args.epochs) as f64 / train_seconds.max(f64::MIN_POSITIVE)},
            "cold_dev":{"metrics":cold_dev,"seconds":cold_dev_seconds},
            "epochs_report":epoch_reports,
            "limits":["training IDX is split into train/dev; no official test IDX is used","split is sample-level and duplicate/near-duplicate grouping is not audited","patch averaging discards within-patch spatial detail","no Transformer or conventional vision baseline in this single-arm runner","exploratory pipeline smoke only; not evidence of a CRA advantage or multimodal capability"]
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("fashion-mnist: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{CLASS_COUNT, Dataset, parse_images, parse_labels, stratified_split};

    fn u32be(value: u32, out: &mut Vec<u8>) {
        out.extend_from_slice(&value.to_be_bytes());
    }

    #[test]
    fn reads_minimal_raw_idx_headers_and_payloads() {
        let mut images = Vec::new();
        for value in [2051, 1, 2, 2] {
            u32be(value, &mut images);
        }
        images.extend_from_slice(&[0, 1, 2, 255]);
        let parsed = parse_images(&images).unwrap();
        assert_eq!((parsed.0, parsed.1, parsed.2), (1, 2, 2));
        assert_eq!(parsed.3, [0, 1, 2, 255]);

        let mut labels = Vec::new();
        u32be(2049, &mut labels);
        u32be(2, &mut labels);
        labels.extend_from_slice(&[3, 9]);
        assert_eq!(parse_labels(&labels).unwrap(), [3, 9]);
    }

    #[test]
    fn rejects_bad_magic_and_payload_length() {
        let mut images = Vec::new();
        for value in [0, 1, 2, 2] {
            u32be(value, &mut images);
        }
        images.extend_from_slice(&[0; 4]);
        assert!(parse_images(&images).is_err());

        let mut labels = Vec::new();
        u32be(2049, &mut labels);
        u32be(2, &mut labels);
        labels.push(4);
        assert!(parse_labels(&labels).is_err());
    }

    #[test]
    fn stratified_split_is_disjoint_and_covers_all_samples() {
        let data = Dataset {
            rows: 1,
            cols: 1,
            pixels: vec![0; CLASS_COUNT * 2],
            labels: (0..CLASS_COUNT)
                .flat_map(|class| [class as u8, class as u8])
                .collect(),
        };

        let (train, dev) = stratified_split(&data);
        let train_set: BTreeSet<_> = train.iter().copied().collect();
        let dev_set: BTreeSet<_> = dev.iter().copied().collect();

        assert!(train_set.is_disjoint(&dev_set));
        assert_eq!(
            train_set.union(&dev_set).copied().collect::<BTreeSet<_>>(),
            (0..data.image_count()).collect()
        );
    }

    #[test]
    fn patch_encoding_is_independent_of_labels() {
        let pixels = vec![0, 64, 128, 255];
        let mut data = Dataset {
            rows: 2,
            cols: 2,
            pixels,
            labels: vec![1],
        };
        let before = data.encode(0, 1, 16);
        data.labels[0] = 9;
        assert_eq!(data.encode(0, 1, 16), before);
    }
}
