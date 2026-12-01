use serde::Serialize;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use super::input::Row;

#[derive(Debug, Serialize)]
pub(super) struct SplitMetrics {
    pub rows: usize,
    pub families: usize,
    pub utf8_bytes: usize,
    pub tokens_without_boundaries: usize,
    pub tokens_per_utf8_byte: f64,
    pub utf8_bytes_per_token: f64,
    pub tokens_per_row: TokenQuantiles,
    pub context_tokens: usize,
    pub rows_over_context_with_bos_eos: usize,
    pub rows_requiring_multiple_contexts: usize,
    pub total_context_fragments: usize,
    pub fragments_beyond_first_context: usize,
    pub roundtrip_rows: usize,
    pub ordered_rows_sha256: String,
}

#[derive(Debug, Serialize)]
pub(super) struct TokenQuantiles {
    pub minimum: usize,
    pub median: usize,
    pub p95: usize,
    pub p99: usize,
    pub maximum: usize,
}

pub(super) fn summarize(
    tokenizer: &Tokenizer,
    rows: &[Row],
    families: usize,
    context_tokens: usize,
) -> tokenizers::Result<SplitMetrics> {
    if context_tokens <= 2 {
        return Err("context must reserve two tokens for boundaries".into());
    }
    let payload_capacity = context_tokens - 2;
    let mut token_lengths = Vec::with_capacity(rows.len());
    let mut total_bytes = 0usize;
    let mut total_tokens = 0usize;
    let mut rows_over_context = 0usize;
    let mut rows_requiring_multiple_contexts = 0usize;
    let mut total_context_fragments = 0usize;
    let mut digest = Sha256::new();

    for row in rows {
        let encoding = tokenizer.encode(row.text.as_str(), false)?;
        let decoded = tokenizer.decode(encoding.get_ids(), false)?;
        if decoded != row.text {
            return Err(format!("lossless roundtrip failed for row {}", row.id).into());
        }
        let token_count = encoding.len();
        let bytes = row.text.len();
        let with_boundaries = token_count.saturating_add(2);
        let fragments = token_count.div_ceil(payload_capacity).max(1);
        total_bytes = total_bytes.saturating_add(bytes);
        total_tokens = total_tokens.saturating_add(token_count);
        rows_over_context += usize::from(with_boundaries > context_tokens);
        rows_requiring_multiple_contexts += usize::from(fragments > 1);
        total_context_fragments = total_context_fragments.saturating_add(fragments);
        token_lengths.push(token_count);
        frame(&mut digest, row.id.as_bytes());
        frame(&mut digest, row.family.as_bytes());
        frame(&mut digest, row.text.as_bytes());
    }
    token_lengths.sort_unstable();
    let quantiles = TokenQuantiles {
        minimum: token_lengths[0],
        median: quantile(&token_lengths, 0.50),
        p95: quantile(&token_lengths, 0.95),
        p99: quantile(&token_lengths, 0.99),
        maximum: *token_lengths.last().unwrap(),
    };
    Ok(SplitMetrics {
        rows: rows.len(),
        families,
        utf8_bytes: total_bytes,
        tokens_without_boundaries: total_tokens,
        tokens_per_utf8_byte: total_tokens as f64 / total_bytes as f64,
        utf8_bytes_per_token: total_bytes as f64 / total_tokens as f64,
        tokens_per_row: quantiles,
        context_tokens,
        rows_over_context_with_bos_eos: rows_over_context,
        rows_requiring_multiple_contexts,
        total_context_fragments,
        fragments_beyond_first_context: total_context_fragments - rows.len(),
        roundtrip_rows: rows.len(),
        ordered_rows_sha256: format!("{:x}", digest.finalize()),
    })
}

fn quantile(sorted: &[usize], probability: f64) -> usize {
    let rank = ((sorted.len() as f64 * probability).ceil() as usize).saturating_sub(1);
    sorted[rank.min(sorted.len() - 1)]
}

fn frame(digest: &mut Sha256, bytes: &[u8]) {
    digest.update((bytes.len() as u64).to_le_bytes());
    digest.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_use_nearest_rank_and_handle_single_rows() {
        assert_eq!(quantile(&[1, 2, 3, 4], 0.50), 2);
        assert_eq!(quantile(&[1, 2, 3, 4], 0.95), 4);
        assert_eq!(quantile(&[7], 0.99), 7);
    }
}
