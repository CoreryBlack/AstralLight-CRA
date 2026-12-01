use std::fs;
use std::path::Path;

use serde::Deserialize;
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::{PreTokenizerWrapper, byte_level::ByteLevel};
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{AddedToken, Tokenizer, TokenizerImpl};

use super::{hash, invalid, write_new};

type ByteBpe = TokenizerImpl<
    BPE,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

const PROBES: &[(&str, &str)] = &[
    ("long_integer", "0123456789012345678901234567890123456789"),
    ("numbers_and_signs", "-7.125 + 03/11 = -7.125 + 3/11\n-1e-6"),
    (
        "latex",
        r"\forall\,\epsilon>0,\ \exists N\in\mathbb{N}:\ \left|\frac{1}{n}-0\right|<\epsilon",
    ),
    ("math_unicode", "∀ ε > 0: xₙ → 0, −x ≠ x; ℝ, ∫, ∑, ≤, ≥"),
    (
        "english_terms",
        "Uniform continuity, matrix rank, conditional probability, counterexample.",
    ),
    ("literal_whitespace", "  x  \t=\n\n  y  \r\n"),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextRow {
    text: String,
}

fn fit(train: &[TextRow], target: usize) -> tokenizers::Result<ByteBpe> {
    let mut tokenizer = ByteBpe::new(BPE::default());
    let byte_level = ByteLevel::new(false, false, true);
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.with_decoder(Some(byte_level));
    let mut trainer = BpeTrainer::builder()
        .vocab_size(target)
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .special_tokens(
            ["<|bos|>", "<|eos|>", "<|pad|>"]
                .into_iter()
                .map(|s| AddedToken::from(s, true))
                .collect(),
        )
        .show_progress(false)
        .build();
    tokenizer.train(&mut trainer, train.iter().map(|r| &r.text))?;
    Ok(tokenizer)
}

pub(super) fn audit(input: &[u8], output: &Path) -> tokenizers::Result<()> {
    tokenizers::utils::parallelism::set_parallelism(false);
    let rows = std::str::from_utf8(input)?
        .lines()
        .map(serde_json::from_str::<TextRow>)
        .collect::<Result<Vec<_>, _>>()?;
    if rows.is_empty() {
        return Err(invalid("missing admitted train text").into());
    }
    let mut artifacts = Vec::new();
    let mut reports = Vec::new();
    for requested in [4096, 8192, 16384] {
        let fitted = fit(&rows, requested)?;
        let serial = fitted.to_string(false)?;
        let published = Tokenizer::from_bytes(serial.as_bytes())?;
        let mut probes = Vec::new();
        for (name, source) in PROBES {
            let encoded = published.encode(*source, false)?;
            let decoded = published.decode(encoded.get_ids(), false)?;
            if &decoded != source {
                return Err(
                    invalid(format!("probe roundtrip mismatch: {name}/{requested}")).into(),
                );
            }
            probes.push(serde_json::json!({"name":name,"utf8_bytes":source.len(),"tokens":encoded.len(),"pieces":encoded.get_tokens()}));
        }
        let mut lengths = Vec::with_capacity(rows.len());
        for row in &rows {
            let encoded = published.encode(&*row.text, false)?;
            if published.decode(encoded.get_ids(), false)? != row.text {
                return Err(invalid("training row roundtrip mismatch").into());
            }
            lengths.push(encoded.len());
        }
        lengths.sort_unstable();
        let name = format!("byte-bpe-{requested}.json");
        let actual = published.get_vocab_size(true);
        reports.push(serde_json::json!({
            "model":name,"sha256":hash(serial.as_bytes()), "requested_vocab":requested,"actual_vocab":actual,
            "requested_size_reached":actual == requested,
            "train_tokens_without_boundaries":lengths.iter().sum::<usize>(),
            "train_sample_max_tokens_without_boundaries":lengths.last(),
            "train_samples_over_1024_with_two_boundaries":lengths.iter().filter(|&&n| n + 2 > 1024).count(),
            "roundtrip_train_rows":rows.len(),"probes":probes,
        }));
        artifacts.push((name, serial));
    }
    let mut report = serde_json::to_vec_pretty(&serde_json::json!({
        "status":"synthetic_smoke_only","selected_for_experiment":null,"train_sha256":hash(input),
        "trainer":"tokenizers 0.22.2 ByteLevel BPE, no normalization or prefix space",
        "fit_files":["train.text.jsonl"],"validation_or_test_fit_rows":0,"candidates":reports,
    }))?;
    report.push(b'\n');
    fs::create_dir(output)?;
    for (name, serial) in artifacts {
        write_new(&output.join(name), serial.as_bytes())?;
    }
    write_new(&output.join("report.json"), &report)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_keeps_unseen_symbols_numbers_and_whitespace() {
        tokenizers::utils::parallelism::set_parallelism(false);
        let rows = [TextRow {
            text: "Find an integer.\nAnswer: 15".into(),
        }];
        let a = fit(&rows, 512).unwrap();
        let b = fit(&rows, 512).unwrap();
        assert_eq!(a.to_string(false).unwrap(), b.to_string(false).unwrap());
        for (_, text) in PROBES {
            let encoded = a.encode(*text, false).unwrap();
            assert_eq!(a.decode(encoded.get_ids(), false).unwrap(), *text);
        }
    }
}
