use std::collections::BTreeSet;
use std::io;

use serde::Serialize;
use sha2::{Digest, Sha256};

pub struct Source<'a> {
    id: &'a str,
    weight: u32,
    max_passes: u32,
    tokenized_sha256: [u8; 32],
    lengths: Vec<u32>,
}

impl<'a> Source<'a> {
    pub fn new(
        id: &'a str,
        weight: u32,
        max_passes: u32,
        tokenized_sha256: [u8; 32],
        lengths: Vec<u32>,
    ) -> Self {
        Self {
            id,
            weight,
            max_passes,
            tokenized_sha256,
            lengths,
        }
    }
}

struct State<'a> {
    source: &'a Source<'a>,
    order: Vec<usize>,
    cursor: usize,
    pass: u32,
    consumed: u64,
    unique_targets: u64,
    unique_encoded_inventory: u64,
}

pub struct Plan<'a> {
    seed: u64,
    sources: Vec<State<'a>>,
    completed_docs: Sha256,
    active: Option<Active>,
    total: u64,
}

struct Active {
    source: usize,
    doc: usize,
    offset: u32,
    targets: u32,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct Report {
    requested_targets: u64,
    covered_targets: u64,
    shortfall_targets: u64,
    prefix_plan_sha256: String,
    sources: Vec<SourceReport>,
}

#[derive(Debug, Serialize, PartialEq, Eq)]
struct SourceReport {
    id: String,
    declared_weight: u32,
    allowed_passes: u32,
    encoded_inventory_tokens: u64,
    covered_unique_target_tokens: u64,
    covered_target_tokens: u64,
    covered_repeated_target_tokens: u64,
    full_traversals: u32,
    full_retraversals: u32,
    mix_numerator: u64,
    mix_denominator: u64,
}

impl<'a> Plan<'a> {
    pub fn new(input: &'a [Source<'a>], seed: u64) -> io::Result<Self> {
        if input.is_empty() {
            return Err(io::Error::other("no sources"));
        }
        let mut sources = input.iter().collect::<Vec<_>>();
        sources.sort_unstable_by_key(|source| source.id);
        let mut ids = BTreeSet::new();
        let mut digests = BTreeSet::new();
        let mut hasher = Sha256::new();
        hasher.update(b"cra-scaling-schedule-v1\0");
        hasher.update(seed.to_le_bytes());
        hash_size(&mut hasher, sources.len());
        let sources = sources
            .into_iter()
            .map(|source| {
                if source.id.is_empty()
                    || !ids.insert(source.id)
                    || !digests.insert(source.tokenized_sha256)
                    || source.tokenized_sha256 == [0; 32]
                    || source.weight == 0
                    || !(1..=16).contains(&source.max_passes)
                    || source.lengths.is_empty()
                    || source.lengths.iter().any(|&n| n < 2)
                {
                    return Err(io::Error::other(
                        "invalid source inventory or duplicate id/digest",
                    ));
                }
                hash_size(&mut hasher, source.id.len());
                hasher.update(source.id.as_bytes());
                hasher.update(source.weight.to_le_bytes());
                hasher.update(source.max_passes.to_le_bytes());
                hasher.update(source.tokenized_sha256);
                hash_size(&mut hasher, source.lengths.len());
                let mut unique_encoded_inventory = 0u64;
                for length in &source.lengths {
                    hasher.update(length.to_le_bytes());
                    unique_encoded_inventory = unique_encoded_inventory
                        .checked_add(u64::from(*length))
                        .ok_or_else(|| io::Error::other("encoded inventory overflow"))?;
                }
                Ok(State {
                    source,
                    order: permutation(seed, source, 0),
                    cursor: 0,
                    pass: 0,
                    consumed: 0,
                    unique_targets: 0,
                    unique_encoded_inventory,
                })
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            seed,
            sources,
            completed_docs: hasher,
            active: None,
            total: 0,
        })
    }

    pub fn checkpoints(&mut self, limits: &[u64]) -> io::Result<Vec<Report>> {
        if limits
            .first()
            .is_none_or(|&first| first == 0 || first <= self.total)
            || limits.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(io::Error::other(
                "checkpoints must be strictly increasing and positive",
            ));
        }
        limits.iter().map(|&limit| self.advance(limit)).collect()
    }

    fn advance(&mut self, limit: u64) -> io::Result<Report> {
        while self.total < limit {
            if self.active.is_none() {
                let Some(index) = self.next_source() else {
                    break;
                };
                let state = &mut self.sources[index];
                if state.cursor == state.order.len() {
                    state.order = permutation(self.seed, state.source, state.pass);
                    state.cursor = 0;
                }
                let doc = state.order[state.cursor];
                self.active = Some(Active {
                    source: index,
                    doc,
                    offset: 0,
                    targets: state.source.lengths[doc] - 1,
                });
            }
            let active = self.active.as_mut().unwrap();
            let n = u64::from(active.targets - active.offset).min(limit - self.total) as u32;
            active.offset += n;
            self.total += u64::from(n);
            let state = &mut self.sources[active.source];
            state.consumed += u64::from(n);
            if state.pass == 0 {
                state.unique_targets += u64::from(n);
            }
            if active.offset == active.targets {
                hash_doc(&mut self.completed_docs, active, state.pass, b'F');
                state.cursor += 1;
                if state.cursor == state.order.len() {
                    state.pass += 1;
                }
                self.active = None;
            }
        }
        let mut digest = self.completed_docs.clone();
        if let Some(active) = &self.active {
            hash_doc(&mut digest, active, self.sources[active.source].pass, b'P');
        }
        Ok(Report {
            requested_targets: limit,
            covered_targets: self.total,
            shortfall_targets: limit - self.total,
            prefix_plan_sha256: format!("{:x}", digest.finalize()),
            sources: self
                .sources
                .iter()
                .map(|s| SourceReport {
                    id: s.source.id.to_string(),
                    declared_weight: s.source.weight,
                    allowed_passes: s.source.max_passes,
                    encoded_inventory_tokens: s.unique_encoded_inventory,
                    covered_unique_target_tokens: s.unique_targets,
                    covered_target_tokens: s.consumed,
                    covered_repeated_target_tokens: s.consumed - s.unique_targets,
                    full_traversals: s.pass,
                    full_retraversals: s.pass.saturating_sub(1),
                    mix_numerator: s.consumed,
                    mix_denominator: self.total,
                })
                .collect(),
        })
    }

    fn next_source(&self) -> Option<usize> {
        // Exhaust unique material globally before any replay; each later traversal
        // round also completes before advancing to the next round.
        let round = self
            .sources
            .iter()
            .filter(|s| s.pass < s.source.max_passes)
            .map(|s| s.pass)
            .min()?;
        self.sources
            .iter()
            .enumerate()
            .filter(|(_, s)| s.pass == round && s.pass < s.source.max_passes)
            .min_by(|(_, a), (_, b)| {
                let left = u128::from(a.consumed) * u128::from(b.source.weight);
                let right = u128::from(b.consumed) * u128::from(a.source.weight);
                left.cmp(&right).then_with(|| a.source.id.cmp(b.source.id))
            })
            .map(|(index, _)| index)
    }
}

fn hash_doc(hash: &mut Sha256, active: &Active, pass: u32, tag: u8) {
    hash.update([tag]);
    hash_size(hash, active.source);
    hash_size(hash, active.doc);
    hash.update(pass.to_le_bytes());
    hash.update(active.offset.to_le_bytes());
}

fn hash_size(hash: &mut Sha256, value: usize) {
    hash.update((value as u64).to_le_bytes());
}

fn permutation(seed: u64, source: &Source<'_>, pass: u32) -> Vec<usize> {
    let mut hasher = Sha256::new();
    hasher.update(b"cra-scaling-source-shuffle-v1\0");
    hasher.update(seed.to_le_bytes());
    hasher.update(pass.to_le_bytes());
    hasher.update(source.id.as_bytes());
    let hashed = hasher.finalize();
    let mut state = u64::from_le_bytes(hashed[..8].try_into().unwrap());
    let mut order = (0..source.lengths.len()).collect::<Vec<_>>();
    for end in (1..order.len()).rev() {
        let bound = (end + 1) as u64;
        let threshold = bound.wrapping_neg() % bound;
        let index = loop {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            if z >= threshold {
                break (z % bound) as usize;
            }
        };
        order.swap(end, index);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sources(passes: [u32; 2]) -> [Source<'static>; 2] {
        [
            Source::new("z", 3, passes[0], [1; 32], vec![4, 5, 8]),
            Source::new("a", 2, passes[1], [2; 32], vec![7, 5]),
        ]
    }

    #[test]
    fn intermediate_markers_do_not_change_the_stream() {
        let sources = sources([1, 1]);
        let checkpoints = [1, 2, 3, 4, 6, 7, 9, 15, 21, 24, 25, 100];
        let reports = Plan::new(&sources, 42)
            .unwrap()
            .checkpoints(&checkpoints)
            .unwrap();
        for (index, &target) in checkpoints.iter().enumerate() {
            let single = Plan::new(&sources, 42)
                .unwrap()
                .checkpoints(&[target])
                .unwrap();
            assert_eq!(reports[index], single[0]);
        }
        let mut input_reversed = sources;
        input_reversed.reverse();
        assert_eq!(
            reports,
            Plan::new(&input_reversed, 42)
                .unwrap()
                .checkpoints(&checkpoints)
                .unwrap()
        );
    }

    #[test]
    fn one_pass_reports_shortfall_instead_of_repeating() {
        let sources = sources([1, 1]);
        let reports = Plan::new(&sources, 42)
            .unwrap()
            .checkpoints(&[24, 40, 50])
            .unwrap();
        assert_eq!(reports[0].covered_targets, 24);
        assert_eq!(reports[1].shortfall_targets, 16);
        assert_eq!(reports[1].prefix_plan_sha256, reports[2].prefix_plan_sha256);
        assert!(
            reports[1]
                .sources
                .iter()
                .all(|s| s.full_traversals == 1 && s.covered_repeated_target_tokens == 0)
        );
    }

    #[test]
    fn synthetic_replay_cannot_start_before_unique_material_is_exhausted() {
        let sources = sources([2, 1]);
        let reports = Plan::new(&sources, 43)
            .unwrap()
            .checkpoints(&[24, 25, 50])
            .unwrap();
        assert!(
            reports[0]
                .sources
                .iter()
                .all(|s| s.full_traversals == 1 && s.covered_repeated_target_tokens == 0)
        );
        assert_eq!(
            reports[1]
                .sources
                .iter()
                .map(|s| s.covered_repeated_target_tokens)
                .sum::<u64>(),
            1
        );
        assert_eq!(
            reports[2]
                .sources
                .iter()
                .map(|s| s.full_retraversals)
                .sum::<u32>(),
            1
        );
        // Unique corpus: (3 + 4 + 7) + (6 + 4); only the first source can repeat its 14 edges.
        assert_eq!(reports[2].shortfall_targets, 50 - (24 + 14));
    }

    #[test]
    fn schedule_id_binds_sources_weights_and_seed() {
        let mut sources = sources([1, 1]);
        let run = |sources: &[Source<'_>], seed| {
            Plan::new(sources, seed)
                .unwrap()
                .checkpoints(&[7])
                .unwrap()
                .remove(0)
                .prefix_plan_sha256
        };
        assert_ne!(run(&sources, 42), run(&sources, 43));
        let original = run(&sources, 42);
        sources[0].weight += 1;
        assert_ne!(run(&sources, 42), original);
        sources[1].tokenized_sha256 = sources[0].tokenized_sha256;
        assert!(Plan::new(&sources, 42).is_err());
    }
}
