//! Incremental HNSW with nearest or diversified link selection. One node per
//! experience, including repeated routes. No identity filtering by vector.
use super::{Map, SplitMix64};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
const M: usize = 8;
const BUILD: usize = 40;
const EF: usize = 96;
pub(super) const K: usize = 64;
type Hit = (i64, usize);

// Eight concatenated one-hot activations. Every memory has the same squared
// norm, so ordering by negative inner product gives the Euclidean ordering.
#[derive(Clone, Default)]
pub(super) struct Cue(pub [[i64; 8]; 8]);
impl Cue {
    pub fn add(&mut self, x: Map, w: i64) {
        for (row, j) in self.0.iter_mut().zip(x) {
            row[j as usize] += w;
        }
    }
    fn dist(&self, x: Map) -> i64 {
        let mut s = 0;
        for (row, j) in self.0.iter().zip(x) {
            s -= row[j as usize];
        }
        s
    }
    fn from(x: Map) -> Self {
        let mut q = Self::default();
        q.add(x, 1);
        q
    }
}
struct Node {
    key: Map,
    levels: Vec<Vec<usize>>,
}
pub(super) struct Index {
    nodes: Vec<Node>,
    root: usize,
    rng: SplitMix64,
    stamps: Vec<u64>,
    epoch: u64,
    pub work: usize,
    pub diverse: bool,
    pub temporal: bool,
    pub shuffled: bool,
    chain: Vec<[usize; 2]>,
    chain_rng: SplitMix64,
    tail: usize,
}
impl Index {
    pub fn new(seed: u64) -> Self {
        Self {
            nodes: vec![],
            root: 0,
            rng: SplitMix64::new(seed),
            stamps: vec![],
            epoch: 0,
            work: 0,
            diverse: false,
            temporal: false,
            shuffled: false,
            chain: vec![],
            chain_rng: SplitMix64::new(seed ^ 0x912645),
            tail: 0,
        }
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    fn measure(&mut self, q: &Cue, i: usize) -> Hit {
        self.work += 1;
        (q.dist(self.nodes[i].key), i)
    }
    fn greedy(&mut self, q: &Cue, start: usize, level: usize) -> usize {
        let mut at = self.measure(q, start);
        loop {
            let old = at.1;
            for p in 0..self.nodes[old].levels[level].len() {
                let j = self.nodes[old].levels[level][p];
                at = at.min(self.measure(q, j));
            }
            if at.1 == old {
                return old;
            }
        }
    }
    fn layer(
        &mut self,
        q: &Cue,
        start: usize,
        level: usize,
        ef: usize,
        visible: usize,
    ) -> Vec<Hit> {
        self.epoch += 1;
        self.stamps[start] = self.epoch;
        let first = self.measure(q, start);
        let mut open = BinaryHeap::from([Reverse(first)]);
        let mut best = BinaryHeap::from([first]);
        while let Some(Reverse(h)) = open.pop() {
            if best.len() == ef && h > *best.peek().unwrap() {
                break;
            }
            // Optional two chronological edges at level zero. During
            // insertion the newest node must not be visible to its own search.
            let links = self.nodes[h.1].levels[level].len();
            let extra = usize::from(self.temporal && level == 0) * 2;
            for p in 0..links + extra {
                let j = if p < links {
                    self.nodes[h.1].levels[level][p]
                } else if self.shuffled {
                    let v = self.chain[h.1][p - links];
                    if v >= visible {
                        continue;
                    }
                    v
                } else if p == links {
                    h.1.saturating_sub(1)
                } else if h.1 + 1 < visible {
                    h.1 + 1
                } else {
                    continue;
                };
                if self.stamps[j] == self.epoch {
                    continue;
                }
                self.stamps[j] = self.epoch;
                let candidate = self.measure(q, j);
                if best.len() < ef || candidate < *best.peek().unwrap() {
                    open.push(Reverse(candidate));
                    best.push(candidate);
                    if best.len() > ef {
                        best.pop();
                    }
                }
            }
        }
        best.into_sorted_vec()
    }
    // HNSW neighbor selection. Prefer angular coverage, then fill spare
    // capacity from the skipped list. This changes edges, never membership.
    fn select(&mut self, candidates: &[Hit], cap: usize) -> Vec<usize> {
        if !self.diverse || candidates.len() <= cap {
            return candidates.iter().take(cap).map(|&(_, i)| i).collect();
        }
        let mut selected = Vec::with_capacity(cap);
        let mut deferred = vec![];
        for &(radius, i) in candidates {
            let other = Cue::from(self.nodes[i].key);
            if selected
                .iter()
                .any(|&j| self.measure(&other, j).0 <= radius)
            {
                deferred.push(i);
            } else {
                selected.push(i);
                if selected.len() == cap {
                    return selected;
                }
            }
        }
        selected.extend(deferred.into_iter().take(cap - selected.len()));
        selected
    }
    fn link(&mut self, from: usize, to: usize, level: usize) {
        let cap = if level == 0 { 2 * M } else { M };
        let links = &mut self.nodes[from].levels[level];
        links.push(to);
        if links.len() <= cap {
            return;
        }
        let q = Cue::from(self.nodes[from].key);
        if self.diverse {
            let mut ranked: Vec<_> = (0..=cap)
                .map(|k| {
                    let j = self.nodes[from].levels[level][k];
                    self.measure(&q, j)
                })
                .collect();
            ranked.sort_unstable();
            self.nodes[from].levels[level] = self.select(&ranked, cap);
            return;
        }
        let mut worst = (i64::MIN, 0);
        let mut drop = 0;
        for p in 0..=cap {
            let j = self.nodes[from].levels[level][p];
            let h = self.measure(&q, j);
            if h > worst {
                worst = h;
                drop = p;
            }
        }
        self.nodes[from].levels[level].swap_remove(drop);
    }
    pub fn add(&mut self, key: Map) {
        let mut level = 0;
        while self.rng.next_u64() % M as u64 == 0 && level < 16 {
            level += 1;
        }
        let i = self.nodes.len();
        self.nodes.push(Node {
            key,
            levels: vec![vec![]; level + 1],
        });
        self.stamps.push(0);
        if i == 0 {
            self.chain.push([usize::MAX; 2]);
            return;
        }
        let top = self.nodes[self.root].levels.len() - 1;
        let q = Cue::from(key);
        let mut at = self.root;
        for l in (level + 1..=top).rev() {
            at = self.greedy(&q, at, l);
        }
        for l in (0..=top.min(level)).rev() {
            let neighbors = self.layer(&q, at, l, BUILD, i);
            at = neighbors[0].1;
            for j in self.select(&neighbors, M) {
                self.link(i, j, l);
                self.link(j, i, l);
            }
        }
        // Random-order control: one chain through all existing entries,
        // same n-1 undirected edges and same level draw stream as the temporal arm.
        if self.shuffled {
            let right = (self.chain_rng.next_u64() % (i + 1) as u64) as usize;
            let left = if right == i {
                self.tail
            } else {
                self.chain[right][0]
            };
            self.chain
                .push([left, if right == i { usize::MAX } else { right }]);
            if left != usize::MAX {
                self.chain[left][1] = i;
            }
            if right == i {
                self.tail = i;
            } else {
                self.chain[right][0] = i;
            }
        }
        if level > top {
            self.root = i;
        }
    }
    pub fn search(&mut self, q: &Cue) -> Vec<usize> {
        if self.len() == 0 {
            return vec![];
        }
        let mut at = self.root;
        for level in (1..self.nodes[self.root].levels.len()).rev() {
            at = self.greedy(q, at, level);
        }
        self.layer(q, at, 0, EF, self.len())
            .into_iter()
            .take(K)
            .map(|(_, i)| i)
            .collect()
    }
    pub fn exact(&self, q: &Cue) -> Vec<usize> {
        let mut pool: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (q.dist(n.key), i))
            .collect();
        if pool.len() > K {
            pool.select_nth_unstable(K);
            pool.truncate(K);
        }
        pool.sort_unstable();
        pool.into_iter().map(|(_, i)| i).collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn empty_and_small_exhaustive() {
        let mut ix = Index::new(7);
        assert!(ix.search(&Cue::default()).is_empty());
        for i in 0..12 {
            ix.add(std::array::from_fn(|j| ((i + j) % 8) as u8));
        }
        let query = Cue::from(super::super::ID);
        assert_eq!(ix.len(), 12);
        assert_eq!(ix.search(&query), ix.exact(&query));
    }
    #[test]
    fn hierarchical_graph_respects_levels_and_degree() {
        let mut ix = Index::new(19);
        let mut r = SplitMix64::new(9);
        for _ in 0..400 {
            ix.add(std::array::from_fn(|_| (r.next_u64() % 8) as u8));
        }
        assert!(ix.nodes[ix.root].levels.len() > 1);
        for (i, n) in ix.nodes.iter().enumerate() {
            for (l, list) in n.levels.iter().enumerate() {
                assert!(list.len() <= if l == 0 { 2 * M } else { M });
                assert!(list.iter().all(|&j| j != i && ix.nodes[j].levels.len() > l));
            }
        }
        let q = Cue::from(ix.nodes[111].key);
        let a = ix.search(&q);
        assert_eq!(a[0], 111);
        assert_eq!(a.len(), K);
        assert_eq!(a, ix.search(&q));
    }
}
#[cfg(test)]
mod chronological {
    use super::*;
    #[test]
    fn temporal_edges_keep_repeated_experiences_addressable() {
        let mut ix = Index::new(2);
        ix.temporal = true;
        ix.diverse = true;
        for i in 0..300 {
            ix.add(std::array::from_fn(|j| ((j + i / 80) % 8) as u8));
        }
        assert_eq!(ix.len(), 300);
        for (i, item) in ix.nodes.iter().enumerate() {
            assert!(item.levels.iter().all(|x| !x.contains(&i)));
        }
        let q = Cue::from(ix.nodes[118].key);
        assert_eq!(ix.search(&q).len(), K);
    }
}
#[cfg(test)]
mod shuffled_chain {
    use super::*;
    #[test]
    fn random_links_form_one_bidirectional_chain() {
        let mut ix = Index::new(3);
        ix.temporal = true;
        ix.shuffled = true;
        ix.diverse = true;
        for i in 0..160 {
            ix.add(std::array::from_fn(|j| ((i + j) % 8) as u8));
        }
        let mut count = 0;
        let mut next = usize::MAX;
        let mut j = ix.tail;
        while j != usize::MAX {
            assert_eq!(ix.chain[j][1], next);
            next = j;
            j = ix.chain[j][0];
            count += 1;
            assert!(count <= ix.len());
        }
        assert_eq!(count, ix.len());
    }
}
