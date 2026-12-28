use serde::Serialize;
use std::collections::BTreeMap;
use std::io;

#[derive(Debug, Serialize)]
pub struct Ledger {
    pub documents: u64,
    pub unique_payload_tokens: u64,
    pub unique_corpus_tokens: u64,
    pub supervised_prediction_tokens: u64,
    pub nonpadding_input_tokens: u64,
    pub continuation_context_replayed_tokens: u64,
    pub packing_rows: u64,
    pub allocated_positions: u64,
    pub padding_positions: u64,
    pub packing_efficiency: f64,
    pub documents_over_context: u64,
    pub truncated_documents: u64,
    pub complete_optimizer_steps: u64,
    pub final_partial_optimizer_step_rows: u64,
    pub exposure_by_family: BTreeMap<String, Exposure>,
}

#[derive(Debug, Default, Serialize)]
pub struct Exposure {
    documents: u64,
    unique_corpus_tokens: u64,
    supervised_prediction_tokens: u64,
}

pub fn account<'a>(
    documents: impl IntoIterator<Item = (&'a str, u64)>,
    context: u64,
    rows_per_step: u64,
) -> io::Result<Ledger> {
    if context < 2 || rows_per_step == 0 {
        return Err(io::Error::other("invalid packing geometry"));
    }
    let mut exposure_by_family: BTreeMap<String, Exposure> = BTreeMap::new();
    let (mut n, mut corpus, mut targets, mut input, mut replays, mut rows, mut over) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let mut cursor = 0u64;
    for (family, length) in documents {
        if family.is_empty() || !(3..=16_777_216).contains(&length) || n >= 500_000 {
            return Err(io::Error::other(
                "invalid family or bounded encoded inventory",
            ));
        }
        n += 1;
        corpus += length;
        targets += length - 1;
        over += u64::from(length > context);
        let exposure = exposure_by_family.entry(family.to_string()).or_default();
        exposure.documents += 1;
        exposure.unique_corpus_tokens += length;
        exposure.supervised_prediction_tokens += length - 1;
        let mut remain = length;
        while remain > 0 {
            if context - cursor < 2 {
                rows += 1;
                cursor = 0;
            }
            let take = remain.min(context - cursor);
            cursor += take;
            input += take;
            remain -= take;
            if remain > 0 {
                remain += 1;
                replays += 1;
            }
        }
    }
    let rows = rows + u64::from(cursor > 0);
    if rows == 0 {
        return Err(io::Error::other("empty inventory"));
    }
    let positions = rows
        .checked_mul(context)
        .ok_or_else(|| io::Error::other("packing position overflow"))?;
    if input != corpus + replays {
        return Err(io::Error::other("packing lost token accounting"));
    }
    Ok(Ledger {
        documents: n,
        unique_payload_tokens: corpus - 2 * n,
        unique_corpus_tokens: corpus,
        supervised_prediction_tokens: targets,
        nonpadding_input_tokens: input,
        continuation_context_replayed_tokens: replays,
        packing_rows: rows,
        allocated_positions: positions,
        padding_positions: positions - input,
        packing_efficiency: input as f64 / positions as f64,
        documents_over_context: over,
        truncated_documents: 0,
        complete_optimizer_steps: rows / rows_per_step,
        final_partial_optimizer_step_rows: rows % rows_per_step,
        exposure_by_family,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cra_models::{PackedStream, Packing};

    #[test]
    fn counts_document_edges_and_continuations_without_padding() {
        let ledger = account([("a", 3), ("b", 10), ("a", 6)], 6, 2).unwrap();
        assert_eq!(
            (
                ledger.unique_corpus_tokens,
                ledger.supervised_prediction_tokens
            ),
            (19, 16)
        );
        assert_eq!(ledger.nonpadding_input_tokens, 19 + 3);
        assert_eq!(ledger.packing_rows, 4);
        assert_eq!(ledger.padding_positions, 2);
        assert_eq!(
            ledger.exposure_by_family["a"].supervised_prediction_tokens,
            7
        );
    }

    #[test]
    fn single_document_agrees_with_existing_cpu_packer() {
        let docs = [vec![1usize; 23]];
        let mut stream = PackedStream::new(
            &docs,
            Packing {
                context: 6,
                rows_per_batch: 2,
                vocab: 3,
            },
            42,
        )
        .unwrap();
        let ledger = account([("a", 23)], 6, 2).unwrap();
        let (mut rows, mut nonpadding, mut supervised) = (0, 0, 0);
        while let Some(batch) = stream.next_batch() {
            rows += batch.len() as u64;
            for row in batch {
                nonpadding += row.iter().flatten().count() as u64;
                supervised += row
                    .windows(2)
                    .filter(|w| w.iter().all(Option::is_some))
                    .count() as u64;
            }
        }
        assert_eq!(
            (rows, nonpadding, supervised),
            (
                ledger.packing_rows,
                ledger.nonpadding_input_tokens,
                ledger.supervised_prediction_tokens
            )
        );
    }

    #[test]
    fn rejects_empty_and_invalid_lengths() {
        assert!(account([], 1024, 32).is_err());
        assert!(account([("a", 2)], 1024, 32).is_err());
        assert!(account([("a", 3)], 1, 32).is_err());
    }
}
