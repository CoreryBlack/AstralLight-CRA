#![cfg(feature = "tokenizer-smoke")]
#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use cra_models::{CausalTargets, PackedStream, Packing, StreamCheckpoint};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

const TRAIN: &str = "experiments/evaluations/synthetic-smoke-v1/train.text.jsonl";
const TRAIN_SHA: &str = "391af0a674d404061c3a1588a861a528b204c265ce0a4531cd00958803a0bf23";
const TOKENIZER: &str = "experiments/verification/tokenizer-smoke-v1/byte-bpe-4096.json";
const TOKENIZER_SHA: &str = "76241212a94c73e77c801f61597cdb4894c854db3191a047e297720590592fa9";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextRow {
    text: String,
}

fn fixture(path: &str, sha: &str) -> Vec<u8> {
    let bytes = fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path),
    )
    .unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), sha, "{path}");
    bytes
}

#[test]
fn frozen_smoke_training_shard_replays_after_byte_bpe_and_packing() {
    let train = fixture(TRAIN, TRAIN_SHA);
    let tokenizer = Tokenizer::from_bytes(fixture(TOKENIZER, TOKENIZER_SHA)).unwrap();
    // The artifact filename is a requested target, not its actual vocabulary.
    let vocab = tokenizer.get_vocab_size(true);
    assert_eq!(vocab, 1035);
    let [bos, eos, pad] =
        ["<|bos|>", "<|eos|>", "<|pad|>"].map(|name| tokenizer.token_to_id(name).unwrap());
    let docs: Vec<Vec<usize>> = std::str::from_utf8(&train)
        .unwrap()
        .lines()
        .map(|line| {
            let row: TextRow = serde_json::from_str(line).unwrap();
            let encoding = tokenizer.encode(row.text.as_str(), false).unwrap();
            let ids = encoding.get_ids();
            assert_eq!(tokenizer.decode(ids, false).unwrap(), row.text);
            assert!(ids.iter().all(|id| ![bos, eos, pad].contains(id)));
            [bos]
                .into_iter()
                .chain(ids.iter().copied())
                .chain([eos])
                .map(|id| id as usize)
                .collect()
        })
        .collect();
    assert_eq!(docs.len(), 1_896);
    assert_eq!(docs.iter().map(|doc| doc.len() - 2).sum::<usize>(), 28_336);

    let packing = Packing {
        context: 1024,
        rows_per_batch: 8,
        vocab,
    };
    let mut stream = PackedStream::new(&docs, packing, 42).unwrap();
    let first = stream.next_batch().unwrap();
    let saved: StreamCheckpoint =
        serde_json::from_slice(&serde_json::to_vec(&stream.checkpoint()).unwrap()).unwrap();
    let mut replay = PackedStream::new(&docs, packing, 42).unwrap();
    replay.restore(&saved).unwrap();
    let mut digest = Sha256::new();
    let mut batches = 0;
    let mut padding = 0;
    let mut supervised = 0;
    let mut bos_count = 0;
    let mut eos_count = 0;
    for batch in std::iter::once(first).chain(std::iter::from_fn(|| stream.next_batch())) {
        if batches > 0 {
            assert_eq!(replay.next_batch().unwrap(), batch);
        }
        batches += 1;
        digest.update((batch.len() as u64).to_le_bytes());
        let refs = batch.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let targets = CausalTargets::new(&refs, vocab).unwrap();
        for (row, labels) in batch.iter().zip(targets.labels()) {
            assert_eq!(row.len(), packing.context);
            for (&input, &label) in row.iter().zip(labels) {
                if let Some(input) = input {
                    assert_ne!(input.token, pad as usize);
                    bos_count += usize::from(input.token == bos as usize);
                    eos_count += usize::from(input.token == eos as usize);
                    if input.token == eos as usize {
                        assert_eq!(label, None);
                    }
                    assert_ne!(label, Some(bos as usize));
                    supervised += usize::from(label.is_some());
                    digest.update([1]);
                    digest.update((input.token as u64).to_le_bytes());
                    digest.update(input.segment.to_le_bytes());
                    digest.update(label.map_or(u64::MAX, |id| id as u64).to_le_bytes());
                } else {
                    assert_eq!(label, None);
                    padding += 1;
                    digest.update([0]);
                }
            }
        }
    }
    assert!(batches > 1);
    assert_eq!((bos_count, eos_count), (1_896, 1_896));
    assert_eq!(supervised, 30_232);
    assert!(replay.next_batch().is_none());
    assert_eq!(replay.checkpoint(), stream.checkpoint());
    println!(
        "smoke_only docs={} vocab={vocab} batches={batches} supervised={supervised} padding={padding} packed_labels_sha256={:x}",
        docs.len(),
        digest.finalize()
    );
}
