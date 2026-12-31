//! Frozen character-level probe of a BDD CRA checkpoint and its cold seed.
//! The checkpoint has no learned text tokenizer; this is not a language-model
//! benchmark or a claim of language retention.

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use cra_general::lm::{GeneralCraLm, TokenBatch};
use cra_general::train::Trainer;
use cra_general::weights::init_lm;
use serde_json::{json, Value};

const VOCAB: usize = 56;
const TEXT_LAST: usize = 49;
const BOS: i64 = 0;

fn char_id(c: char) -> i64 {
    match c.to_ascii_lowercase() {
        'a'..='z' => 1 + (c.to_ascii_lowercase() as u8 - b'a') as i64,
        ' ' => 27,
        '0'..='9' => 28 + (c as u8 - b'0') as i64,
        '\n' => 38,
        '.' => 39,
        ',' => 40,
        '?' => 41,
        '\'' => 42,
        '-' => 43,
        ':' => 44,
        ';' => 45,
        '!' => 46,
        '(' => 47,
        ')' => 48,
        _ => 49,
    }
}

#[derive(Default)]
struct Stats {
    n: usize,
    full_nll: f64,
    text_nll: f64,
    full_correct: usize,
    text_correct: usize,
    unknown: usize,
}

fn row_nll(scores: &[f64], target: usize) -> f64 {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + scores.iter().map(|v| (v - max).exp()).sum::<f64>().ln() - scores[target]
}

fn argmax(scores: &[f64]) -> usize {
    (0..scores.len())
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .expect("non-empty score row")
}

fn score(model: &GeneralCraLm, text: &str) -> Result<Stats, Box<dyn Error>> {
    let ids: Vec<i64> = text.chars().map(char_id).collect();
    if ids.is_empty() {
        return Err("empty text sample".into());
    }
    let capacity = model
        .config()
        .max_tokens
        .checked_sub(1)
        .ok_or("checkpoint context too short")?;
    let mut out = Stats::default();
    for chunk in ids.chunks(capacity) {
        let mut transcript = Vec::with_capacity(chunk.len() + 1);
        transcript.push(BOS);
        transcript.extend_from_slice(chunk);
        let seq_len = transcript.len();
        let batch = TokenBatch::from_i64(vec![1, seq_len], transcript, None)?;
        let forward = model.forward_low_memory(&batch)?;
        let logits = forward.logits();
        for (pos, &target) in chunk.iter().enumerate() {
            let scores = &logits.data()[pos * VOCAB..(pos + 1) * VOCAB];
            let target = target as usize;
            out.n += 1;
            out.unknown += usize::from(target == TEXT_LAST);
            out.full_nll += row_nll(scores, target);
            out.text_nll += row_nll(&scores[1..=TEXT_LAST], target - 1);
            out.full_correct += usize::from(argmax(scores) == target);
            out.text_correct += usize::from(argmax(&scores[1..=TEXT_LAST]) + 1 == target);
        }
    }
    Ok(out)
}

fn summary(s: &Stats, seconds: f64) -> Value {
    json!({
        "targets":s.n,
        "unknown_targets":s.unknown,
        "unknown_fraction":s.unknown as f64/s.n as f64,
        "full_vocabulary_mean_nll":s.full_nll/s.n as f64,
        "text_vocabulary_conditional_mean_nll":s.text_nll/s.n as f64,
        "full_vocabulary_top1_accuracy":s.full_correct as f64/s.n as f64,
        "text_vocabulary_conditional_top1_accuracy":s.text_correct as f64/s.n as f64,
        "seconds":seconds
    })
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut checkpoint = None;
    let mut data = None;
    let mut max_chars = 4096usize;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("bdd_text_probe --checkpoint PATH --data PATH [--max-chars N]");
            return Ok(());
        }
        let value = args.next().ok_or("missing option value")?;
        match flag.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(value)),
            "--data" => data = Some(PathBuf::from(value)),
            "--max-chars" => max_chars = value.parse()?,
            _ => return Err(format!("unknown option {flag}").into()),
        }
    }
    let checkpoint = checkpoint.ok_or("--checkpoint is required")?;
    let data = data.ok_or("--data is required")?;
    if max_chars == 0 {
        return Err("--max-chars must be positive".into());
    }
    let full_text = fs::read_to_string(&data)?.replace("\r\n", "\n");
    let marker = "\nCHAPTER I.\n";
    let start = full_text.find(marker).ok_or("chapter-I marker missing")? + marker.len();
    let corpus: String = full_text[start..].chars().take(max_chars).collect();
    let trainer = Trainer::load_checkpoint(&checkpoint)?;
    let trained = trainer.model();
    if trained.config().vocab_size != VOCAB
        || trained.layer_count() != 1
        || trained.round_count() != 1
    {
        return Err(
            "probe requires the recorded one-layer, one-round, vocabulary-56 checkpoint".into(),
        );
    }
    let cfg = *trained.config();
    let cold = GeneralCraLm::new(cfg, init_lm(&cfg, 42))?;
    let start_clock = Instant::now();
    let cold_stats = score(&cold, &corpus)?;
    let cold_seconds = start_clock.elapsed().as_secs_f64();
    let start_clock = Instant::now();
    let trained_stats = score(trained, &corpus)?;
    let trained_seconds = start_clock.elapsed().as_secs_f64();

    // Fixed, author-created pairs; length-normalized next-character loss is a
    // weak ordering probe, not a validated semantic language benchmark.
    let pairs = [
        ("the cat sleeps on the mat.", "cat the mat on sleeps the."),
        ("a child reads a book.", "book a reads child a."),
        ("the birds fly over trees.", "trees birds over fly the."),
        ("the dog runs in the park.", "park the in runs dog the."),
        ("rain falls on the road.", "road the on falls rain."),
        ("she opened the small door.", "door small the opened she."),
        ("the sun shines in the sky.", "sky the in shines sun the."),
        (
            "a person walks down the street.",
            "street the down walks person a.",
        ),
    ];
    let mut cold_correct = 0usize;
    let mut trained_correct = 0usize;
    let mut pair_results = Vec::new();
    for (index, (natural, scrambled)) in pairs.iter().enumerate() {
        let ca = score(&cold, natural)?;
        let cb = score(&cold, scrambled)?;
        let ta = score(trained, natural)?;
        let tb = score(trained, scrambled)?;
        let cold_natural = ca.text_nll / ca.n as f64;
        let cold_scrambled = cb.text_nll / cb.n as f64;
        let trained_natural = ta.text_nll / ta.n as f64;
        let trained_scrambled = tb.text_nll / tb.n as f64;
        let cold_win = cold_natural < cold_scrambled;
        let trained_win = trained_natural < trained_scrambled;
        cold_correct += usize::from(cold_win);
        trained_correct += usize::from(trained_win);
        pair_results.push(json!({"pair":index+1,"cold_prefers_natural":cold_win,"vision_checkpoint_prefers_natural":trained_win,"cold_nll_natural":cold_natural,"cold_nll_scrambled":cold_scrambled,"vision_nll_natural":trained_natural,"vision_nll_scrambled":trained_scrambled}));
    }
    println!(
        "{}",
        json!({
            "schema":"cra-frozen-character-probe-v1",
            "checkpoint":checkpoint,
            "checkpoint_step":trainer.step_count(),
            "cold_reference":{"seed":42,"same_model_config":true},
            "data":data,
            "corpus_selection":"first N Unicode characters after literal Chapter I marker, after CRLF normalization",
            "max_chars":max_chars,
            "encoding":"fixed evaluation-only ASCII lowercase char IDs 1..49; 0 BOS; IDs 50..55 excluded from text-only conditional metrics; unsupported characters map to 49",
            "windowing":"BOS plus at most max_tokens-1 characters; reset context at every window",
            "full_vocab_size":VOCAB,
            "text_support_size":TEXT_LAST,
            "cold":summary(&cold_stats,cold_seconds),
            "vision_checkpoint":summary(&trained_stats,trained_seconds),
            "fixed_ordering_probe":{"pairs":pairs.len(),"cold_preferred_natural":cold_correct,"vision_checkpoint_preferred_natural":trained_correct,"items":pair_results},
            "limits":["no text tokenizer or language-trained starting checkpoint is attached","fixed external encoding was not trained as language","character CE and 8 ordering pairs are exploratory only, not language retention, general language ability, or multimodal alignment","no gradients, updates, or sealed weather evaluation"]
        })
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("bdd_text_probe: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::{argmax, char_id, row_nll};
    #[test]
    fn mapping_is_fixed_and_unknown_is_explicit() {
        assert_eq!(char_id('A'), 1);
        assert_eq!(char_id('z'), 26);
        assert_eq!(char_id(' '), 27);
        assert_eq!(char_id('0'), 28);
        assert_eq!(char_id('9'), 37);
        assert_eq!(char_id('☃'), 49);
    }
    #[test]
    fn stable_ce_and_argmax_handle_large_offsets() {
        let a = row_nll(&[1000.0, 1001.0], 1);
        let b = row_nll(&[0.0, 1.0], 1);
        assert!((a - b).abs() < 1e-12);
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
    }
}
