//! Sparse ordered-rank BPE transducer for long-document streaming.
//!
//! A token that is not a rule's left operand cannot be consumed by that rank.
//! The reference transducer retains it until another token arrives; this
//! implementation forwards it immediately while preserving token order. Only
//! ranks holding a potentially mergeable token remain in the pending set.
//! Active v1–v4 cursors continue through the legacy stream until their document
//! ends; v5 stores this transducer's pending tokens and continuation stack.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum BpeStreamMode {
    LegacyV4,
    SparseV1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct BpeWorkItem {
    pub(super) rank: usize,
    pub(super) token: u32,
}

#[derive(Debug, Clone)]
pub(super) struct SparseTransducer {
    left_ranks: HashMap<u32, Vec<usize>>,
    pending: Vec<Option<u32>>,
    active_ranks: BTreeSet<usize>,
    work_stack: Vec<BpeWorkItem>,
    #[cfg(test)]
    rank_events: u64,
}

impl SparseTransducer {
    pub(super) fn new(merges: &[(u32, u32)]) -> Self {
        let mut left_ranks = HashMap::<u32, Vec<usize>>::new();
        for (rank, &(left, _)) in merges.iter().enumerate() {
            left_ranks.entry(left).or_default().push(rank);
        }
        Self {
            left_ranks,
            pending: vec![None; merges.len()],
            active_ranks: BTreeSet::new(),
            work_stack: Vec::with_capacity(8),
            #[cfg(test)]
            rank_events: 0,
        }
    }

    pub(super) fn from_state(
        merges: &[(u32, u32)],
        pending: Vec<Option<u32>>,
        work_stack: Vec<BpeWorkItem>,
    ) -> Self {
        assert_eq!(pending.len(), merges.len());
        let mut transducer = Self::new(merges);
        transducer.pending = pending;
        transducer.active_ranks = transducer
            .pending
            .iter()
            .enumerate()
            .filter_map(|(rank, token)| token.map(|_| rank))
            .collect();
        transducer.work_stack = work_stack;
        transducer
    }

    pub(super) fn pending_tokens(&self) -> &[Option<u32>] {
        &self.pending
    }

    pub(super) fn work_stack(&self) -> &[BpeWorkItem] {
        &self.work_stack
    }

    pub(super) fn work_is_empty(&self) -> bool {
        self.work_stack.is_empty()
    }

    pub(super) fn start_feed(&mut self, token: u32) {
        debug_assert!(self.work_stack.is_empty());
        self.work_stack.push(BpeWorkItem { rank: 0, token });
    }

    /// Start flushing one rank. The caller advances its serialized flush rank
    /// before saving a cursor, so every continuation item is strictly beyond
    /// the rank that has just been removed.
    pub(super) fn start_flush(&mut self, rank: usize) -> bool {
        debug_assert!(self.work_stack.is_empty());
        let Some(token) = self.take_pending(rank) else {
            return false;
        };
        self.work_stack.push(BpeWorkItem {
            rank: rank + 1,
            token,
        });
        true
    }

    fn set_pending(&mut self, rank: usize, token: u32) {
        debug_assert!(self.pending[rank].is_none());
        self.pending[rank] = Some(token);
        self.active_ranks.insert(rank);
    }

    pub(super) fn take_pending(&mut self, rank: usize) -> Option<u32> {
        let token = self.pending[rank].take();
        if token.is_some() {
            self.active_ranks.remove(&rank);
        }
        token
    }

    fn next_left_rank(&self, token: u32, start: usize) -> Option<usize> {
        let ranks = self.left_ranks.get(&token)?;
        let index = ranks.partition_point(|rank| *rank < start);
        ranks.get(index).copied()
    }

    /// Process events until one final token is produced or the continuation
    /// stack is empty. The returned token is the only output produced by this
    /// call, which lets the caller stop exactly at a training-window edge.
    pub(super) fn step(&mut self, merges: &[(u32, u32)]) -> Option<u32> {
        while let Some(BpeWorkItem { rank: start, token }) = self.work_stack.pop() {
            let mut rank = start;
            let mut token = token;
            loop {
                if rank >= merges.len() {
                    return Some(token);
                }

                let (left, right) = merges[rank];
                if self.pending[rank].is_none() && token != left {
                    // Empty ranks that cannot retain this token are skipped
                    // through the rank indexes. Contiguous active ranks below
                    // use the direct path to avoid a tree lookup per stage.
                    let next_pending = self.active_ranks.range(rank + 1..).next().copied();
                    let next_left = self.next_left_rank(token, rank + 1);
                    let Some(next) = min_option(next_pending, next_left) else {
                        return Some(token);
                    };
                    rank = next;
                    continue;
                }

                #[cfg(test)]
                {
                    self.rank_events = self.rank_events.saturating_add(1);
                }

                match self.pending[rank] {
                    None => {
                        debug_assert_eq!(token, left);
                        self.set_pending(rank, token);
                        break;
                    }
                    Some(previous) if previous == left && token == right => {
                        self.take_pending(rank);
                        token = (256 + rank) as u32;
                        rank += 1;
                    }
                    Some(previous) if token == left => {
                        // The incoming token stays pending; its earlier
                        // neighbor continues through later ranks.
                        self.set_pending_replacing(rank, token);
                        token = previous;
                        rank += 1;
                    }
                    Some(previous) => {
                        self.take_pending(rank);
                        // Preserve order by keeping the later incoming token
                        // below the earlier pending token on the LIFO stack.
                        self.work_stack.push(BpeWorkItem {
                            rank: rank + 1,
                            token,
                        });
                        token = previous;
                        rank += 1;
                    }
                }
            }
        }
        None
    }

    fn set_pending_replacing(&mut self, rank: usize, token: u32) {
        debug_assert!(self.pending[rank].is_some());
        self.pending[rank] = Some(token);
    }
}

fn min_option(left: Option<usize>, right: Option<usize>) -> Option<usize> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (Some(rank), None) | (None, Some(rank)) => Some(rank),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::SparseTransducer;
    use std::time::Instant;

    struct ReferenceTransducer<'a> {
        merges: &'a [(u32, u32)],
        pending: Vec<Option<u32>>,
        rank_events: u64,
    }

    impl<'a> ReferenceTransducer<'a> {
        fn new(merges: &'a [(u32, u32)]) -> Self {
            Self {
                merges,
                pending: vec![None; merges.len()],
                rank_events: 0,
            }
        }

        fn feed_from(&mut self, mut rank: usize, mut token: u32, output: &mut Vec<u32>) {
            while rank < self.merges.len() {
                self.rank_events = self.rank_events.saturating_add(1);
                let (left, right) = self.merges[rank];
                match self.pending[rank].take() {
                    None => {
                        self.pending[rank] = Some(token);
                        return;
                    }
                    Some(previous) if previous == left && token == right => {
                        token = (256 + rank) as u32;
                        rank += 1;
                    }
                    Some(previous) => {
                        self.pending[rank] = Some(token);
                        token = previous;
                        rank += 1;
                    }
                }
            }
            output.push(token);
        }

        fn feed(&mut self, token: u32, output: &mut Vec<u32>) {
            self.feed_from(0, token, output);
        }

        fn finish(&mut self, output: &mut Vec<u32>) {
            for rank in 0..self.merges.len() {
                if let Some(token) = self.pending[rank].take() {
                    self.feed_from(rank + 1, token, output);
                }
            }
        }
    }

    fn sparse_feed(
        sparse: &mut SparseTransducer,
        merges: &[(u32, u32)],
        token: u32,
        output: &mut Vec<u32>,
    ) {
        sparse.start_feed(token);
        while let Some(token) = sparse.step(merges) {
            output.push(token);
        }
    }

    fn sparse_finish(sparse: &mut SparseTransducer, merges: &[(u32, u32)], output: &mut Vec<u32>) {
        for rank in 0..merges.len() {
            if sparse.start_flush(rank) {
                while let Some(token) = sparse.step(merges) {
                    output.push(token);
                }
            }
        }
    }

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn random_merges(state: &mut u64, count: usize) -> Vec<(u32, u32)> {
        (0..count)
            .map(|rank| {
                let prior_vocab = (256 + rank) as u64;
                (
                    (next(state) % prior_vocab) as u32,
                    (next(state) % prior_vocab) as u32,
                )
            })
            .collect()
    }

    fn random_low_alphabet_merges(state: &mut u64, count: usize, alphabet: u32) -> Vec<(u32, u32)> {
        (0..count)
            .map(|rank| {
                let prior_vocab = (256 + rank) as u64;
                let choose_operand = |state: &mut u64| {
                    if next(state) % 3 == 0 {
                        (next(state) % u64::from(alphabet)) as u32
                    } else {
                        let compact_vocab = u64::from(alphabet) + rank as u64;
                        (next(state) % prior_vocab.min(compact_vocab)) as u32
                    }
                };
                (choose_operand(state), choose_operand(state))
            })
            .collect()
    }

    #[test]
    fn sparse_events_match_the_ordered_reference_on_random_tables() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for case in 0..20_000 {
            let merge_count = (next(&mut state) % 64) as usize;
            let merges = random_merges(&mut state, merge_count);
            let input_len = (next(&mut state) % 96) as usize;
            let input: Vec<u8> = (0..input_len).map(|_| next(&mut state) as u8).collect();

            let mut expected = Vec::new();
            let mut reference = ReferenceTransducer::new(&merges);
            for &byte in &input {
                reference.feed(u32::from(byte), &mut expected);
            }
            reference.finish(&mut expected);

            let mut actual = Vec::new();
            let mut sparse = SparseTransducer::new(&merges);
            for &byte in &input {
                sparse_feed(&mut sparse, &merges, u32::from(byte), &mut actual);
            }
            sparse_finish(&mut sparse, &merges, &mut actual);
            assert_eq!(actual, expected, "mismatch in random case {case}");
        }
    }

    #[test]
    fn legacy_pending_prefix_can_switch_to_sparse_events_at_any_cut() {
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        for case in 0..512 {
            let merge_count = (next(&mut state) % 80) as usize;
            let merges = random_merges(&mut state, merge_count);
            let input_len = (next(&mut state) % 80) as usize;
            let input: Vec<u8> = (0..input_len).map(|_| next(&mut state) as u8).collect();

            let mut expected = Vec::new();
            let mut complete = ReferenceTransducer::new(&merges);
            for &byte in &input {
                complete.feed(u32::from(byte), &mut expected);
            }
            complete.finish(&mut expected);

            for cut in 0..=input.len() {
                let mut reference_prefix = ReferenceTransducer::new(&merges);
                let mut actual = Vec::new();
                for &byte in &input[..cut] {
                    reference_prefix.feed(u32::from(byte), &mut actual);
                }
                let mut sparse = SparseTransducer::from_state(
                    &merges,
                    reference_prefix.pending.clone(),
                    Vec::new(),
                );
                for &byte in &input[cut..] {
                    sparse_feed(&mut sparse, &merges, u32::from(byte), &mut actual);
                }
                sparse_finish(&mut sparse, &merges, &mut actual);
                assert_eq!(actual, expected, "case {case}, prefix cut {cut}");
            }
        }
    }

    #[test]
    fn low_alphabet_conflicts_duplicate_rules_and_overlaps_match_reference() {
        let manual_cases = [
            vec![
                (u32::from(b'a'), u32::from(b'a')),
                (u32::from(b'a'), u32::from(b'a')),
                (256, 256),
                (257, 257),
                (258, 258),
            ],
            vec![
                (u32::from(b'a'), u32::from(b'b')),
                (u32::from(b'b'), u32::from(b'a')),
                (u32::from(b'a'), u32::from(b'b')),
                (256, u32::from(b'a')),
                (u32::from(b'b'), 256),
            ],
            vec![
                (u32::from(b'x'), u32::from(b'x')),
                (256, 256),
                (257, 257),
                (258, u32::from(b'x')),
                (u32::from(b'x'), 259),
            ],
        ];
        let inputs: &[&[u8]] = &[
            b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            b"abababababababababababababababab",
            b"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            b"abacabbacacabbabacabbacacabbaba",
        ];
        for merges in &manual_cases {
            for input in inputs {
                assert_sparse_matches_reference(merges, input);
            }
        }

        let mut state = 0xa076_1d64_78bd_642f_u64;
        for _case in 0..2_000 {
            let alphabet = 3 + (next(&mut state) % 3) as u32;
            let merge_count = 1 + (next(&mut state) % 64) as usize;
            let merges = random_low_alphabet_merges(&mut state, merge_count, alphabet);
            let input_len = 64 + (next(&mut state) % 256) as usize;
            let input: Vec<u8> = (0..input_len)
                .map(|_| (next(&mut state) % u64::from(alphabet)) as u8)
                .collect();
            assert_sparse_matches_reference(&merges, &input);
            assert_sparse_matches_reference(&merges, &input[..input.len() / 2]);
            assert_sparse_matches_reference(&merges, &input[input.len() / 2..]);
        }
    }

    #[test]
    fn suspended_source_and_eof_events_roundtrip_in_token_order() {
        let merges = [
            (u32::from(b'a'), u32::from(b'x')),
            (u32::from(b'b'), u32::from(b'x')),
        ];

        let mut expected_source = Vec::new();
        let mut reference_source = ReferenceTransducer::new(&merges);
        for byte in b"ac" {
            reference_source.feed(u32::from(*byte), &mut expected_source);
        }
        reference_source.finish(&mut expected_source);

        let mut actual_source = Vec::new();
        let mut source_sparse = SparseTransducer::new(&merges);
        for byte in b"ac" {
            let before = actual_source.len();
            source_sparse.start_feed(u32::from(*byte));
            while let Some(token) = source_sparse.step(&merges) {
                actual_source.push(token);
                if actual_source.len() == before + 1 && !source_sparse.work_is_empty() {
                    source_sparse = roundtrip_state(&source_sparse, &merges);
                    assert_continuation_invariants(&source_sparse, merges.len(), None);
                }
            }
        }
        assert_eq!(actual_source, expected_source);

        let mut expected = Vec::new();
        let mut reference = ReferenceTransducer::new(&merges);
        for byte in b"aba" {
            reference.feed(u32::from(*byte), &mut expected);
        }

        let mut actual = Vec::new();
        let mut sparse = SparseTransducer::new(&merges);
        for byte in b"aba" {
            sparse.start_feed(u32::from(*byte));
            while let Some(token) = sparse.step(&merges) {
                actual.push(token);
                sparse = roundtrip_state(&sparse, &merges);
                assert_continuation_invariants(&sparse, merges.len(), None);
            }
        }

        // This prefix leaves canonical left operands at ranks zero and one.
        assert_eq!(
            sparse.pending_tokens(),
            &[Some(u32::from(b'a')), Some(u32::from(b'b'))]
        );
        let mut saw_eof_sibling = false;
        for rank in 0..merges.len() {
            if sparse.start_flush(rank) {
                let flush_rank = rank + 1;
                while !sparse.work_is_empty() {
                    if let Some(token) = sparse.step(&merges) {
                        actual.push(token);
                        saw_eof_sibling |= !sparse.work_is_empty();
                        sparse = roundtrip_state(&sparse, &merges);
                        assert_continuation_invariants(&sparse, merges.len(), Some(flush_rank));
                    }
                }
            }
        }
        reference.finish(&mut expected);
        assert!(saw_eof_sibling);
        assert_eq!(actual, expected);
    }

    #[test]
    fn randomized_suspended_stacks_roundtrip_at_every_output() {
        let mut state = 0x5c91_2e3f_0405_6789_u64;
        for case in 0..500 {
            let merge_count = (next(&mut state) % 32) as usize;
            let merges = random_low_alphabet_merges(&mut state, merge_count, 4);
            let length = (next(&mut state) % 64) as usize;
            let input: Vec<u32> = (0..length).map(|_| (next(&mut state) % 4) as u32).collect();
            let mut reference = ReferenceTransducer::new(&merges);
            let mut expected = Vec::new();
            for &token in &input {
                reference.feed(token, &mut expected);
            }
            reference.finish(&mut expected);

            let mut sparse = SparseTransducer::new(&merges);
            let mut actual = Vec::new();
            for token in input {
                sparse.start_feed(token);
                while let Some(token) = sparse.step(&merges) {
                    actual.push(token);
                    assert_continuation_invariants(&sparse, merge_count, None);
                    sparse = roundtrip_state(&sparse, &merges);
                }
            }
            for rank in 0..merge_count {
                if sparse.start_flush(rank) {
                    while let Some(token) = sparse.step(&merges) {
                        actual.push(token);
                        assert_continuation_invariants(&sparse, merge_count, Some(rank + 1));
                        sparse = roundtrip_state(&sparse, &merges);
                    }
                }
            }
            assert_eq!(actual, expected, "randomized suspended case {case}");
        }
    }

    fn roundtrip_state(state: &SparseTransducer, merges: &[(u32, u32)]) -> SparseTransducer {
        let bytes =
            serde_json::to_vec(&(state.pending_tokens().to_vec(), state.work_stack().to_vec()))
                .expect("serialize sparse BPE continuation");
        let (pending, work): (Vec<Option<u32>>, Vec<super::super::bpe_sparse::BpeWorkItem>) =
            serde_json::from_slice(&bytes).expect("deserialize sparse BPE continuation");
        SparseTransducer::from_state(merges, pending, work)
    }

    fn assert_continuation_invariants(
        state: &SparseTransducer,
        merge_count: usize,
        flush_rank: Option<usize>,
    ) {
        let pending = state
            .pending_tokens()
            .iter()
            .filter(|item| item.is_some())
            .count();
        assert!(pending + state.work_stack().len() <= merge_count + 1);
        assert!(
            state
                .work_stack()
                .windows(2)
                .all(|pair| pair[0].rank < pair[1].rank)
        );
        assert!(state.work_stack().iter().all(|item| {
            item.rank > 0 && item.rank <= merge_count && item.token < (256 + item.rank) as u32
        }));
        if let Some(flush_rank) = flush_rank {
            assert!(
                state
                    .work_stack()
                    .iter()
                    .all(|item| item.rank >= flush_rank)
            );
        }
    }

    fn assert_sparse_matches_reference(merges: &[(u32, u32)], input: &[u8]) {
        let mut expected = Vec::new();
        let mut reference = ReferenceTransducer::new(merges);
        for &byte in input {
            reference.feed(u32::from(byte), &mut expected);
        }
        reference.finish(&mut expected);

        let mut actual = Vec::new();
        let mut sparse = SparseTransducer::new(merges);
        for &byte in input {
            sparse_feed(&mut sparse, merges, u32::from(byte), &mut actual);
        }
        sparse_finish(&mut sparse, merges, &mut actual);
        assert_eq!(actual, expected, "input {input:?}");
    }

    #[test]
    #[ignore = "manual stream-only benchmark: 32K vocabulary and 32K-byte samples"]
    fn stream_only_32k_vocabulary_benchmark() {
        let phrase =
            b"The quick brown fox jumps over 13 lazy dogs; language models read mixed ASCII text. ";
        let mixed_input: Vec<u8> = phrase.iter().copied().cycle().take(32 * 1024).collect();
        for merge_count in [8_192, 16_384, 32_768 - 256] {
            let mixed_merges = mixed_ascii_merges(merge_count);
            benchmark_case(
                &format!("mixed-ascii-{merge_count}"),
                &mixed_merges,
                &mixed_input,
            );
        }

        let merge_count = 32_768 - 256;
        let mut unmatched_merges = Vec::with_capacity(merge_count);
        unmatched_merges.push((u32::from(b'a'), u32::from(b'b')));
        for rank in 1..merge_count {
            unmatched_merges.push(((256 + rank - 1) as u32, u32::from(b'a')));
        }
        benchmark_case(
            "unmatched-byte-32768",
            &unmatched_merges,
            &vec![b'z'; 32 * 1024],
        );

        let dense_merges = vec![(u32::from(b'a'), u32::from(b'b')); merge_count];
        // Keep the dense worst-case bounded: this creates about 131K rank
        // visits per implementation while showing that sparse indexing can
        // lose when every rank remains active.
        let dense_input = vec![b'a'; 512];
        benchmark_case("dense-overlap", &dense_merges, &dense_input);
    }

    fn mixed_ascii_merges(merge_count: usize) -> Vec<(u32, u32)> {
        (0..merge_count)
            .map(|rank| {
                if rank < 128 || rank % 5 == 0 {
                    let left = 32 + ((rank * 17) % 95) as u32;
                    let right = 32 + ((rank * 43 + 7) % 95) as u32;
                    (left, right)
                } else {
                    ((256 + rank - 1) as u32, 32 + ((rank * 29 + 3) % 95) as u32)
                }
            })
            .collect()
    }

    fn benchmark_case(name: &str, merges: &[(u32, u32)], input: &[u8]) {
        let start = Instant::now();
        let mut reference_output = Vec::new();
        let mut reference = ReferenceTransducer::new(merges);
        for &byte in input {
            reference.feed(u32::from(byte), &mut reference_output);
        }
        reference.finish(&mut reference_output);
        let reference_elapsed = start.elapsed();
        let reference_events = reference.rank_events;

        let start = Instant::now();
        let mut sparse_output = Vec::new();
        let mut sparse = SparseTransducer::new(merges);
        for &byte in input {
            sparse_feed(&mut sparse, merges, u32::from(byte), &mut sparse_output);
        }
        sparse_finish(&mut sparse, merges, &mut sparse_output);
        let sparse_elapsed = start.elapsed();

        assert_eq!(sparse_output, reference_output);
        println!(
            "stream-only case={name} vocab={} document_bytes={} reference={:?} stages={} sparse={:?} stages={} output_tokens={}",
            256 + merges.len(),
            input.len(),
            reference_elapsed,
            reference_events,
            sparse_elapsed,
            sparse.rank_events,
            sparse_output.len()
        );
    }
}
