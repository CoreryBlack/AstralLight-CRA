//! Incremental pair counting for byte-pair tokenizer fitting.
//!
//! This produces the same ordered merges as repeated complete pair scans.
//! Each document is an independent linked sequence and pair positions are
//! ordered so overlapping occurrences are replaced from left to right.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

type Pair = (u32, u32);
type Positions = HashMap<Pair, BTreeSet<usize>>;
type Frequencies = BinaryHeap<(usize, Reverse<Pair>)>;

#[derive(Clone, Copy)]
struct Node {
    token: u32,
    previous: Option<usize>,
    next: Option<usize>,
    alive: bool,
}

fn add_edge(nodes: &[Node], left: usize, positions: &mut Positions, heap: &mut Frequencies) {
    let Some(right) = nodes[left].next else {
        return;
    };
    let pair = (nodes[left].token, nodes[right].token);
    let set = positions.entry(pair).or_default();
    let inserted = set.insert(left);
    debug_assert!(inserted);
    heap.push((set.len(), Reverse(pair)));
}

fn remove_edge(nodes: &[Node], left: usize, positions: &mut Positions, heap: &mut Frequencies) {
    let Some(right) = nodes[left].next else {
        return;
    };
    let pair = (nodes[left].token, nodes[right].token);
    let set = positions
        .get_mut(&pair)
        .expect("linked edge must be indexed");
    let removed = set.remove(&left);
    debug_assert!(removed);
    let count = set.len();
    if count == 0 {
        positions.remove(&pair);
    } else {
        heap.push((count, Reverse(pair)));
    }
}

/// Fits at most `requested_merges` rules over independent byte documents.
pub(super) fn fit(documents: &[Vec<u32>], requested_merges: usize) -> Vec<Pair> {
    if requested_merges == 0 {
        return Vec::new();
    }
    let total = documents.iter().map(Vec::len).sum();
    let mut nodes = Vec::with_capacity(total);
    for document in documents {
        let start = nodes.len();
        for (index, &token) in document.iter().enumerate() {
            nodes.push(Node {
                token,
                previous: (index > 0).then(|| start + index - 1),
                next: (index + 1 < document.len()).then(|| start + index + 1),
                alive: true,
            });
        }
    }
    let mut positions = Positions::new();
    let mut heap = Frequencies::new();
    for left in 0..nodes.len() {
        if let Some(right) = nodes[left].next {
            positions
                .entry((nodes[left].token, nodes[right].token))
                .or_default()
                .insert(left);
        }
    }
    heap.extend(
        positions
            .iter()
            .map(|(&pair, set)| (set.len(), Reverse(pair))),
    );
    let mut merges = Vec::with_capacity(requested_merges);
    while merges.len() < requested_merges {
        let pair = loop {
            let Some((count, Reverse(pair))) = heap.pop() else {
                return merges;
            };
            if positions.get(&pair).is_some_and(|set| set.len() == count) {
                if count < 2 {
                    return merges;
                }
                break pair;
            }
        };
        let candidates: Vec<_> = positions[&pair].iter().copied().collect();
        let merged_id = (256 + merges.len()) as u32;
        for left in candidates {
            if !nodes[left].alive {
                continue;
            }
            let Some(right) = nodes[left].next else {
                continue;
            };
            if (nodes[left].token, nodes[right].token) != pair {
                continue;
            }
            let previous = nodes[left].previous;
            let next = nodes[right].next;
            if let Some(previous) = previous {
                remove_edge(&nodes, previous, &mut positions, &mut heap);
            }
            remove_edge(&nodes, left, &mut positions, &mut heap);
            if next.is_some() {
                remove_edge(&nodes, right, &mut positions, &mut heap);
            }
            nodes[left].token = merged_id;
            nodes[left].next = next;
            nodes[right].alive = false;
            if let Some(next) = next {
                nodes[next].previous = Some(left);
            }
            if let Some(previous) = previous {
                add_edge(&nodes, previous, &mut positions, &mut heap);
            }
            if next.is_some() {
                add_edge(&nodes, left, &mut positions, &mut heap);
            }
        }
        merges.push(pair);
    }
    merges
}

#[cfg(test)]
mod tests {
    use super::fit;
    use std::collections::HashMap;

    fn reference(mut documents: Vec<Vec<u32>>, requested: usize) -> Vec<(u32, u32)> {
        let mut merges = Vec::new();
        for _ in 0..requested {
            let mut counts = HashMap::<(u32, u32), usize>::new();
            for doc in &documents {
                for pair in doc.windows(2) {
                    *counts.entry((pair[0], pair[1])).or_default() += 1;
                }
            }
            let Some((pair, _)) = counts
                .into_iter()
                .filter(|(_, n)| *n >= 2)
                .max_by_key(|(pair, n)| (*n, std::cmp::Reverse(*pair)))
            else {
                break;
            };
            let id = 256 + merges.len() as u32;
            for doc in &mut documents {
                let mut result = Vec::new();
                let mut index = 0;
                while index < doc.len() {
                    if index + 1 < doc.len() && (doc[index], doc[index + 1]) == pair {
                        result.push(id);
                        index += 2;
                    } else {
                        result.push(doc[index]);
                        index += 1;
                    }
                }
                *doc = result;
            }
            merges.push(pair);
        }
        merges
    }

    #[test]
    fn incremental_fitting_matches_full_scan_including_overlaps_and_ties() {
        let mut state = 0x1f2e3d4c5b6a7988_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 32
        };
        for _ in 0..3000 {
            let docs = (0..(1 + next() % 5))
                .map(|_| {
                    (0..(next() % 45))
                        .map(|_| (next() % 5) as u32)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let count = (next() % 40) as usize;
            assert_eq!(
                fit(&docs, count),
                reference(docs.clone(), count),
                "{docs:?}"
            );
        }
        assert_eq!(
            fit(
                &[b"aaaaaaaaaaaa".iter().map(|&x| u32::from(x)).collect()],
                20
            ),
            reference(
                vec![b"aaaaaaaaaaaa".iter().map(|&x| u32::from(x)).collect()],
                20
            )
        );
    }

    #[test]
    #[ignore = "measures the bounded 1 MiB sample / 32K vocabulary BPE fit cost"]
    fn profile_one_mib_english_sample_at_32k_vocabulary() {
        use std::time::Instant;

        const SAMPLE_BYTES: usize = 1024 * 1024;
        const REQUESTED_MERGES: usize = 32_768 - 256;
        let source = include_bytes!("../../README.md");
        let mut documents = Vec::new();
        let mut remaining = SAMPLE_BYTES;
        while remaining > 0 {
            let amount = remaining.min(source.len());
            documents.push(
                source[..amount]
                    .iter()
                    .map(|&byte| u32::from(byte))
                    .collect(),
            );
            remaining -= amount;
        }
        let started = Instant::now();
        let merges = fit(&documents, REQUESTED_MERGES);
        eprintln!(
            "sample_bytes={SAMPLE_BYTES} requested_vocab=32768 merges={} elapsed={:?}",
            merges.len(),
            started.elapsed()
        );
        assert!(merges.len() <= REQUESTED_MERGES);
    }

    #[test]
    #[ignore = "measures workspace for a high-entropy bounded BPE sample"]
    fn profile_one_mib_high_entropy_sample_at_32k_vocabulary() {
        use std::time::Instant;

        const SAMPLE_BYTES: usize = 1024 * 1024;
        const REQUESTED_MERGES: usize = 32_768 - 256;
        let mut state = 0x7a5b_3c1d_9e8f_6042_u64;
        let bytes: Vec<u32> = (0..SAMPLE_BYTES)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((state >> 32) & 0xff) as u32
            })
            .collect();
        let documents = vec![bytes];
        let started = Instant::now();
        let merges = fit(&documents, REQUESTED_MERGES);
        eprintln!(
            "sample_bytes={SAMPLE_BYTES} distribution=lcg-byte request_vocab=32768 merges={} elapsed={:?}",
            merges.len(),
            started.elapsed()
        );
        assert!(merges.len() <= REQUESTED_MERGES);
    }
}
