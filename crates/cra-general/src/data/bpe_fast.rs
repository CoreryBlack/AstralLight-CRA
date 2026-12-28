//! Incremental byte-pair encoding.
//!
//! The checkpoint format stores an ordered list of `(left, right)` merges.
//! Encoding applies those rules in order and scans each intermediate sequence
//! from left to right. A linked sequence plus a rank-ordered heap performs the
//! same work without rebuilding and rescanning the whole sequence per merge.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const NONE: u32 = u32::MAX;
const REMOVED: u32 = u32::MAX - 1;
pub(super) const MAX_FAST_BPE_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy)]
struct Node {
    token: u32,
    previous: u32,
    next: u32,
}

/// Encodes bytes with the serialized merge order preserved exactly.
pub(super) fn encode(bytes: &[u8], merges: &[(u32, u32)]) -> Vec<i64> {
    if bytes.len() < 2 || merges.is_empty() {
        return bytes.iter().map(|byte| i64::from(*byte)).collect();
    }

    // The linked nodes and rank heap use several times more workspace than
    // the original scan. Bound that overhead for a single unusually long
    // document; larger documents retain the old O(bytes * merges) path.
    if bytes.len() > MAX_FAST_BPE_BYTES {
        return encode_sequential(bytes, merges);
    }

    encode_linked(bytes, merges)
}

fn encode_linked(bytes: &[u8], merges: &[(u32, u32)]) -> Vec<i64> {
    // A pair can occur more than once in a deserialized merge table. Retain
    // every rank so a newly formed occurrence uses the next still-unapplied
    // rule, matching the original ordered pass semantics.
    let mut ranks_by_pair = HashMap::<(u32, u32), Vec<usize>>::new();
    for (rank, &pair) in merges.iter().enumerate() {
        ranks_by_pair.entry(pair).or_default().push(rank);
    }

    let mut nodes = Vec::with_capacity(bytes.len());
    for (index, &byte) in bytes.iter().enumerate() {
        nodes.push(Node {
            token: u32::from(byte),
            previous: if index == 0 { NONE } else { (index - 1) as u32 },
            next: if index + 1 == bytes.len() {
                NONE
            } else {
                (index + 1) as u32
            },
        });
    }

    // Heap order is (merge rank, original left position). That is the same
    // order as the old outer merge loop and its left-to-right sequence scan.
    // The packed pair key lets stale candidates be rejected after a neighbor
    // changes without copying a larger node snapshot into every heap entry.
    let mut candidates = BinaryHeap::<Reverse<(usize, u32, u32, u64)>>::new();
    for index in 0..bytes.len() - 1 {
        enqueue(index as u32, 0, &nodes, &ranks_by_pair, &mut candidates);
    }

    while let Some(Reverse((rank, left, right, pair_key))) = candidates.pop() {
        let left_node = nodes[left as usize];
        let right_node = nodes[right as usize];
        if left_node.next != right
            || right_node.previous != left
            || left_node.next == REMOVED
            || right_node.next == REMOVED
            || pack_pair(left_node.token, right_node.token) != pair_key
        {
            continue;
        }

        let next = right_node.next;
        nodes[left as usize].token = (256 + rank) as u32;
        nodes[left as usize].next = next;
        if next != NONE {
            nodes[next as usize].previous = left;
        }
        nodes[right as usize].previous = REMOVED;
        nodes[right as usize].next = REMOVED;

        // A merge at rank r cannot create another occurrence for rank r in
        // the original single left-to-right pass: the changed positions have
        // already been visited. New neighbors therefore start at rank r + 1.
        let next_rank = rank.saturating_add(1);
        if left_node.previous != NONE {
            enqueue(
                left_node.previous,
                next_rank,
                &nodes,
                &ranks_by_pair,
                &mut candidates,
            );
        }
        enqueue(left, next_rank, &nodes, &ranks_by_pair, &mut candidates);
    }

    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0u32;
    loop {
        let node = nodes[index as usize];
        output.push(i64::from(node.token));
        if node.next == NONE {
            break;
        }
        debug_assert_ne!(node.next, REMOVED);
        index = node.next;
    }
    output
}

#[cfg(test)]
pub(super) fn encode_full_linked_for_test(bytes: &[u8], merges: &[(u32, u32)]) -> Vec<i64> {
    encode_linked(bytes, merges)
}

fn enqueue(
    left: u32,
    min_rank: usize,
    nodes: &[Node],
    ranks_by_pair: &HashMap<(u32, u32), Vec<usize>>,
    candidates: &mut BinaryHeap<Reverse<(usize, u32, u32, u64)>>,
) {
    let left_node = nodes[left as usize];
    if left_node.next == NONE || left_node.next == REMOVED {
        return;
    }
    let right = left_node.next;
    let right_node = nodes[right as usize];
    let Some(ranks) = ranks_by_pair.get(&(left_node.token, right_node.token)) else {
        return;
    };
    let rank_index = ranks.partition_point(|rank| *rank < min_rank);
    let Some(&rank) = ranks.get(rank_index) else {
        return;
    };
    candidates.push(Reverse((
        rank,
        left,
        right,
        pack_pair(left_node.token, right_node.token),
    )));
}

fn pack_pair(left: u32, right: u32) -> u64 {
    (u64::from(left) << 32) | u64::from(right)
}

fn encode_sequential(bytes: &[u8], merges: &[(u32, u32)]) -> Vec<i64> {
    let mut ids: Vec<u32> = bytes.iter().map(|byte| u32::from(*byte)).collect();
    for (rank, &(left, right)) in merges.iter().enumerate() {
        let merged_id = (256 + rank) as u32;
        let mut merged = Vec::with_capacity(ids.len());
        let mut position = 0usize;
        while position < ids.len() {
            if position + 1 < ids.len() && (ids[position], ids[position + 1]) == (left, right) {
                merged.push(merged_id);
                position += 2;
            } else {
                merged.push(ids[position]);
                position += 1;
            }
        }
        ids = merged;
    }
    ids.into_iter().map(i64::from).collect()
}

#[cfg(test)]
mod tests {
    use super::{MAX_FAST_BPE_BYTES, encode, encode_sequential};
    use std::collections::HashMap;

    #[test]
    fn merge_rank_order_and_leftmost_overlap_match_ordered_passes() {
        let cases: &[(&[u8], &[(u32, u32)])] = &[
            (b"aaaaa", &[(b'a' as u32, b'a' as u32)]),
            (
                b"abababab",
                &[
                    (b'a' as u32, b'b' as u32),
                    (b'a' as u32, b'a' as u32),
                    (256, 256),
                    (257, 256),
                ],
            ),
            (
                b"abcabcabc",
                &[
                    (b'a' as u32, b'b' as u32),
                    (b'b' as u32, b'c' as u32),
                    (256, b'c' as u32),
                    (b'a' as u32, 257),
                ],
            ),
            // Duplicate rules can become useful again after another merge
            // changes the neighboring tokens.
            (
                b"ababa",
                &[
                    (b'a' as u32, b'b' as u32),
                    (b'b' as u32, b'a' as u32),
                    (b'a' as u32, b'b' as u32),
                ],
            ),
        ];
        for &(bytes, merges) in cases {
            assert_eq!(encode(bytes, merges), encode_sequential(bytes, merges));
        }
    }

    #[test]
    fn randomized_merge_tables_match_ordered_passes() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..160 {
            let merge_count = (next(&mut state) % 48) as usize;
            let mut merges = Vec::with_capacity(merge_count);
            for rank in 0..merge_count {
                let prior_vocab = 256 + rank;
                let left = (next(&mut state) % prior_vocab as u64) as u32;
                let right = (next(&mut state) % prior_vocab as u64) as u32;
                merges.push((left, right));
            }
            for _ in 0..12 {
                let len = (next(&mut state) % 97) as usize;
                let bytes: Vec<u8> = (0..len).map(|_| next(&mut state) as u8).collect();
                assert_eq!(
                    encode(&bytes, &merges),
                    encode_sequential(&bytes, &merges),
                    "differential mismatch for {len} bytes and {merge_count} merges"
                );
            }
        }
    }

    #[test]
    fn low_entropy_random_inputs_match_when_merges_fire_frequently() {
        let mut state = 0xd1b5_4a32_d192_ed03_u64;
        let mut total_merged_tokens = 0usize;
        for _ in 0..64 {
            let alphabet = 2 + (next(&mut state) % 4) as u8;
            let sample: Vec<u32> = (0..384)
                .map(|_| u32::from(b'a' + (next(&mut state) % u64::from(alphabet)) as u8))
                .collect();
            let merges = fit_reference_merges(sample, 40);
            assert!(merges.len() >= 8, "low-entropy corpus should fit merges");

            for _ in 0..8 {
                let len = 32 + (next(&mut state) % 225) as usize;
                let bytes: Vec<u8> = (0..len)
                    .map(|_| b'a' + (next(&mut state) % u64::from(alphabet)) as u8)
                    .collect();
                let actual = encode(&bytes, &merges);
                assert_eq!(actual, encode_sequential(&bytes, &merges));
                total_merged_tokens += actual.iter().filter(|&&id| id >= 256).count();
            }
        }
        assert!(
            total_merged_tokens > 10_000,
            "merges must be exercised heavily"
        );
    }

    #[test]
    fn nested_merges_and_long_overlaps_match_ordered_passes() {
        let nested = [
            (b'a' as u32, b'b' as u32),
            (256, 256),
            (257, b'a' as u32),
            (258, b'b' as u32),
            (259, 259),
        ];
        let nested_input = b"abababababababababababababababab";
        assert_eq!(
            encode(nested_input, &nested),
            encode_sequential(nested_input, &nested)
        );

        let overlap_merges = [(b'x' as u32, b'x' as u32), (256, 256), (257, 257)];
        let overlap_input = vec![b'x'; 16_385];
        assert_eq!(
            encode(&overlap_input, &overlap_merges),
            encode_sequential(&overlap_input, &overlap_merges)
        );
    }

    #[test]
    fn documents_above_the_workspace_limit_keep_the_ordered_fallback() {
        let merges = [(b'x' as u32, b'x' as u32), (256, 256)];
        let input = vec![b'x'; MAX_FAST_BPE_BYTES + 1];
        assert_eq!(encode(&input, &merges), encode_sequential(&input, &merges));
    }

    #[test]
    fn malformed_forward_and_repeated_ranks_still_follow_serialized_order() {
        let merges = [
            (257, b'x' as u32),
            (b'a' as u32, b'b' as u32),
            (256, b'a' as u32),
            (b'a' as u32, b'b' as u32),
        ];
        for bytes in [b"ababa".as_slice(), b"xababx", b"aaaaa"] {
            assert_eq!(encode(bytes, &merges), encode_sequential(bytes, &merges));
        }
    }

    #[test]
    fn later_merge_can_change_a_prefix_farther_than_max_token_expansion() {
        // Every merge creates a token with a two-byte expansion. A later
        // rank can nevertheless change an earlier rank's pairing: adding
        // `b` disables `xa`, which allows `yx` to form.
        let merges = [
            (b'a' as u32, b'b' as u32),
            (b'x' as u32, b'a' as u32),
            (b'y' as u32, b'x' as u32),
        ];
        assert_eq!(encode(b"yxa", &merges), vec![b'y' as i64, 257]);
        assert_eq!(encode(b"yxab", &merges), vec![258, 256]);
        assert_eq!(encode(b"yxa", &merges), encode_sequential(b"yxa", &merges));
        assert_eq!(
            encode(b"yxab", &merges),
            encode_sequential(b"yxab", &merges)
        );
    }

    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn fit_reference_merges(mut document: Vec<u32>, limit: usize) -> Vec<(u32, u32)> {
        let mut merges = Vec::with_capacity(limit);
        for _ in 0..limit {
            let mut counts = HashMap::<(u32, u32), u32>::new();
            for pair in document.windows(2) {
                *counts.entry((pair[0], pair[1])).or_default() += 1;
            }
            let best = counts.into_iter().filter(|(_, count)| *count >= 2).fold(
                None,
                |best, candidate| match best {
                    None => Some(candidate),
                    Some((best_pair, best_count))
                        if candidate.1 > best_count
                            || candidate.1 == best_count && candidate.0 < best_pair =>
                    {
                        Some(candidate)
                    }
                    Some(best) => Some(best),
                },
            );
            let Some((pair, _)) = best else {
                break;
            };
            let merged_id = (256 + merges.len()) as u32;
            let mut merged = Vec::with_capacity(document.len());
            let mut index = 0;
            while index < document.len() {
                if index + 1 < document.len() && (document[index], document[index + 1]) == pair {
                    merged.push(merged_id);
                    index += 2;
                } else {
                    merged.push(document[index]);
                    index += 1;
                }
            }
            document = merged;
            merges.push(pair);
        }
        merges
    }
}
