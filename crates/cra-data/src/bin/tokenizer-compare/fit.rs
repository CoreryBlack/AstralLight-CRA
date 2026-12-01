use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::{PreTokenizerWrapper, byte_level::ByteLevel};
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{AddedToken, Tokenizer, TokenizerImpl};

use super::input::Row;

pub(super) type ByteBpe = TokenizerImpl<
    BPE,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

pub(super) const TARGET_SIZES: [usize; 3] = [4096, 8192, 16384];
pub(super) const CONTEXT_TOKENS: usize = 1024;
pub(super) const SPECIAL_TOKENS: [&str; 3] = ["<|bos|>", "<|eos|>", "<|pad|>"];

pub(super) fn fit(rows: &[Row], target_vocab: usize) -> tokenizers::Result<ByteBpe> {
    let mut tokenizer = ByteBpe::new(BPE::default());
    let byte_level = ByteLevel::new(false, false, true);
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.with_decoder(Some(byte_level));
    let mut trainer = BpeTrainer::builder()
        .vocab_size(target_vocab)
        .initial_alphabet(ByteLevel::alphabet().into_iter().collect())
        .special_tokens(
            SPECIAL_TOKENS
                .iter()
                .map(|token| AddedToken::from(*token, true))
                .collect(),
        )
        .show_progress(false)
        .build();
    tokenizer.train(&mut trainer, rows.iter().map(|row| row.text.as_str()))?;
    Ok(tokenizer)
}

pub(super) fn lossless_probes(tokenizer: &Tokenizer) -> tokenizers::Result<Vec<serde_json::Value>> {
    let long_digits = "0123456789".repeat(64);
    let probes = [
        (
            "long_integer",
            "0123456789012345678901234567890123456789".to_owned(),
        ),
        ("very_long_digits", long_digits),
        (
            "numbers_and_signs",
            "-7.125 + 03/11 = -7.125 + 3/11\n-1e-6".to_owned(),
        ),
        (
            "latex",
            r"\forall\,\epsilon>0,\ \exists N\in\mathbb{N}:\ \left|\frac{1}{n}-0\right|<\epsilon"
                .to_owned(),
        ),
        (
            "math_unicode",
            "∀ ε > 0: xₙ → 0, −x ≠ x; ℝ, ∫, ∑, ≤, ≥, 𝛼".to_owned(),
        ),
        (
            "english_terms",
            "Uniform continuity, matrix rank, conditional probability, counterexample.".to_owned(),
        ),
        ("literal_whitespace", "  x  \t=\n\n  y  \r\n".to_owned()),
    ];
    let mut report = Vec::with_capacity(probes.len());
    for (name, source) in probes {
        let encoded = tokenizer.encode(source.as_str(), false)?;
        let decoded = tokenizer.decode(encoded.get_ids(), false)?;
        if decoded != source {
            return Err(format!("lossless probe roundtrip failed: {name}").into());
        }
        report.push(serde_json::json!({
            "name": name,
            "utf8_bytes": source.len(),
            "tokens": encoded.len(),
            "pieces": encoded.get_tokens(),
            "roundtrip_exact": true,
        }));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_fit_is_reproducible_and_lossless_on_math_and_whitespace() {
        tokenizers::utils::parallelism::set_parallelism(false);
        let rows = [
            Row {
                id: "fit-1".into(),
                family: "book-a".into(),
                text: "Find an integer.\nAnswer: 15".into(),
            },
            Row {
                id: "fit-2".into(),
                family: "book-a".into(),
                text: r"\forall x\in\mathbb{R}, x^2\geq 0 — 01234567890123456789".into(),
            },
        ];
        let first = fit(&rows, 512).unwrap();
        let second = fit(&rows, 512).unwrap();
        let first = first.to_string(false).unwrap();
        let second = second.to_string(false).unwrap();
        assert_eq!(first, second);
        let published = Tokenizer::from_bytes(first.as_bytes()).unwrap();
        let probes = lossless_probes(&published).unwrap();
        assert_eq!(probes.len(), 7);
        for row in &rows {
            let encoded = published.encode(row.text.as_str(), false).unwrap();
            assert_eq!(
                published.decode(encoded.get_ids(), false).unwrap(),
                row.text
            );
        }
    }
}
