use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{Input, ModelError};

#[derive(Clone, Copy, Debug)]
pub struct Packing {
    pub context: usize,
    pub rows_per_batch: usize,
    pub vocab: usize,
}

/// A local sampler cursor, not a training checkpoint. The digest detects
/// corruption; it is not an authentication mechanism for untrusted cursors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamCheckpoint {
    input_sha256: [u8; 32],
    document: usize,
    offset: usize,
    cursor_sha256: [u8; 32],
}

/// A deterministic single pass over already-tokenized documents. This does not
/// select corpus sources, tokenize text, insert special tokens, or repeat epochs.
pub struct PackedStream<'a> {
    documents: &'a [Vec<usize>],
    order: Vec<usize>,
    packing: Packing,
    input_sha256: [u8; 32],
    document: usize,
    offset: usize,
}

impl<'a> PackedStream<'a> {
    pub fn new(
        documents: &'a [Vec<usize>],
        packing: Packing,
        seed: u64,
    ) -> Result<Self, ModelError> {
        if !(2..=1024).contains(&packing.context)
            || !(1..=1024).contains(&packing.rows_per_batch)
            || !(2..=32768).contains(&packing.vocab)
        {
            return Err(ModelError::Invalid("packing configuration"));
        }
        if documents.is_empty()
            || documents
                .iter()
                .any(|doc| doc.len() < 2 || doc.iter().any(|&token| token >= packing.vocab))
        {
            return Err(ModelError::Invalid("tokenized documents"));
        }
        let mut hash = Sha256::new();
        hash.update(b"cra-packed-single-pass-v1\0");
        hash.update(seed.to_le_bytes());
        for size in [
            packing.context,
            packing.rows_per_batch,
            packing.vocab,
            documents.len(),
        ] {
            update_size(&mut hash, size);
        }
        for doc in documents {
            update_size(&mut hash, doc.len());
            for &token in doc {
                update_size(&mut hash, token);
            }
        }
        let mut order: Vec<_> = (0..documents.len()).collect();
        let mut state = seed;
        for end in (1..order.len()).rev() {
            let bound = (end + 1) as u64;
            let threshold = bound.wrapping_neg() % bound;
            let index = loop {
                let value = next_random(&mut state);
                if value >= threshold {
                    break (value % bound) as usize;
                }
            };
            order.swap(end, index);
        }
        Ok(Self {
            documents,
            order,
            packing,
            input_sha256: hash.finalize().into(),
            document: 0,
            offset: 0,
        })
    }

    pub fn checkpoint(&self) -> StreamCheckpoint {
        StreamCheckpoint {
            input_sha256: self.input_sha256,
            document: self.document,
            offset: self.offset,
            cursor_sha256: cursor_hash(self.input_sha256, self.document, self.offset),
        }
    }

    pub fn restore(&mut self, checkpoint: &StreamCheckpoint) -> Result<(), ModelError> {
        let valid_position = match self.order.get(checkpoint.document) {
            Some(&index) => checkpoint.offset < self.documents[index].len() - 1,
            None => checkpoint.document == self.order.len() && checkpoint.offset == 0,
        };
        if checkpoint.input_sha256 != self.input_sha256
            || checkpoint.cursor_sha256
                != cursor_hash(self.input_sha256, checkpoint.document, checkpoint.offset)
            || !valid_position
        {
            return Err(ModelError::Invalid("packed stream checkpoint"));
        }
        self.document = checkpoint.document;
        self.offset = checkpoint.offset;
        Ok(())
    }

    pub fn next_batch(&mut self) -> Option<Vec<Vec<Option<Input>>>> {
        if self.document == self.order.len() {
            return None;
        }
        let mut batch = Vec::with_capacity(self.packing.rows_per_batch);
        while batch.len() < self.packing.rows_per_batch && self.document < self.order.len() {
            batch.push(self.next_row());
        }
        Some(batch)
    }

    fn next_row(&mut self) -> Vec<Option<Input>> {
        let context = self.packing.context;
        let mut row = Vec::with_capacity(context);
        let mut segment = 0;
        while context - row.len() >= 2 && self.document < self.order.len() {
            let doc = &self.documents[self.order[self.document]];
            let end = self.offset + (doc.len() - self.offset).min(context - row.len());
            row.extend(
                doc[self.offset..end]
                    .iter()
                    .map(|&token| Some(Input { token, segment })),
            );
            if end == doc.len() {
                self.document += 1;
                self.offset = 0;
                segment += 1;
            } else {
                // Replay one token as the next context's first input. This
                // keeps each original next-token edge exactly once in the loss.
                self.offset = end - 1;
                break;
            }
        }
        row.resize(context, None);
        row
    }
}

fn update_size(hash: &mut Sha256, value: usize) {
    hash.update((value as u64).to_le_bytes());
}

fn cursor_hash(input: [u8; 32], document: usize, offset: usize) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"cra-packed-cursor-v1\0");
    hash.update(input);
    update_size(&mut hash, document);
    update_size(&mut hash, offset);
    hash.finalize().into()
}

fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
