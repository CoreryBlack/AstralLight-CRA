//! A derived index of observed, varying port activations. Only positions in
//! the immutable population are indexed. No motor values enter the metric.
use super::{geometry::distance, memory::Population};
use crate::rng::SplitMix64;
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

const M: usize = 6;
const BUILD: usize = 32;
const EF: usize = 16;
pub(super) const K: usize = 6;

#[derive(Debug, Clone, Copy)]
pub(super) struct Port {
    pub unit: usize,
    row: usize,
    role: usize,
}

impl Port {
    fn key(self, p: &Population) -> &[f64] {
        p.units[self.unit].rows[self.row].part(self.role)
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Hit(f64, usize);
impl Eq for Hit {}
impl Ord for Hit {
    fn cmp(&self, b: &Self) -> Ordering {
        self.0.total_cmp(&b.0).then(self.1.cmp(&b.1))
    }
}
impl PartialOrd for Hit {
    fn partial_cmp(&self, b: &Self) -> Option<Ordering> {
        Some(self.cmp(b))
    }
}

#[derive(Debug)]
struct Node {
    port: Port,
    layers: Vec<Vec<usize>>,
}

#[derive(Debug, Default)]
pub(super) struct Index {
    nodes: Vec<Node>,
    entry: usize,
}

impl Index {
    pub fn build(p: &Population) -> Self {
        let mut index = Self::default();
        let mut rng = SplitMix64::new(0x434f_474e);
        for (unit, u) in p.units.iter().enumerate() {
            // A single live input plus remembered constants can initiate a wave.
            let mut live = u
                .read
                .ports
                .iter()
                .enumerate()
                .filter(|(_, s)| s.rank() > 0);
            let Some((i, _)) = live.next() else { continue };
            if live.next().is_some() {
                continue;
            }
            for row in 0..u.rows.len() {
                let mut level = 0;
                while level < 8 && rng.next_u64() % M as u64 == 0 {
                    level += 1
                }
                index.insert(
                    p,
                    Port {
                        unit,
                        row,
                        role: u.read.roles[i],
                    },
                    level,
                );
            }
        }
        index
    }

    fn layer(
        &self,
        p: &Population,
        q: &[f64],
        at: usize,
        level: usize,
        ef: usize,
        work: &mut usize,
    ) -> Vec<Hit> {
        let mut seen = vec![false; self.nodes.len()];
        let mut measure = |i: usize| {
            *work += 1;
            Hit(distance(q, self.nodes[i].port.key(p)), i)
        };
        seen[at] = true;
        let first = measure(at);
        let mut open = BinaryHeap::from([Reverse(first)]);
        let mut nearest = BinaryHeap::from([first]);
        while let Some(Reverse(h)) = open.pop() {
            if nearest.len() == ef && h > *nearest.peek().unwrap() {
                break;
            }
            for &i in &self.nodes[h.1].layers[level] {
                if std::mem::replace(&mut seen[i], true) {
                    continue;
                }
                let v = measure(i);
                if nearest.len() < ef || v < *nearest.peek().unwrap() {
                    open.push(Reverse(v));
                    nearest.push(v);
                    if nearest.len() > ef {
                        nearest.pop();
                    }
                }
            }
        }
        nearest.into_sorted_vec()
    }

    fn insert(&mut self, p: &Population, port: Port, level: usize) {
        let id = self.nodes.len();
        self.nodes.push(Node {
            port,
            layers: vec![vec![]; level + 1],
        });
        if id == 0 {
            return;
        }
        let mut at = self.entry;
        let height = self.nodes[at].layers.len() - 1;
        let q = port.key(p);
        for l in (0..=height).rev() {
            let hits = self.layer(p, q, at, l, if l > level { 1 } else { BUILD }, &mut 0);
            at = hits[0].1;
            if l > level {
                continue;
            }
            for Hit(_, j) in hits.into_iter().take(M) {
                self.nodes[id].layers[l].push(j);
                let mut links = std::mem::take(&mut self.nodes[j].layers[l]);
                links.push(id);
                let cap = if l == 0 { M * 2 } else { M };
                if links.len() > cap {
                    let key = self.nodes[j].port.key(p);
                    links.sort_by_key(|&k| Hit(distance(key, self.nodes[k].port.key(p)), k));
                    links.truncate(cap);
                }
                self.nodes[j].layers[l] = links;
            }
        }
        if level > height {
            self.entry = id
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn search(&self, p: &Population, q: &[f64], work: &mut usize) -> Vec<Port> {
        if self.nodes.is_empty() {
            return vec![];
        }
        let mut at = self.entry;
        for l in (1..self.nodes[at].layers.len()).rev() {
            at = self.layer(p, q, at, l, 1, work)[0].1;
        }
        self.layer(p, q, at, 0, EF, work)
            .into_iter()
            .take(K)
            .map(|h| self.nodes[h.1].port)
            .collect()
    }

    pub fn exact(&self, p: &Population, q: &[f64]) -> Vec<Port> {
        let mut all = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, n)| Hit(distance(q, n.port.key(p)), i))
            .collect::<Vec<_>>();
        all.sort_unstable();
        all.into_iter()
            .take(K)
            .map(|h| self.nodes[h.1].port)
            .collect()
    }

    pub fn random(&self, seed: u64) -> Vec<Port> {
        let mut rng = SplitMix64::new(seed);
        let mut all = (0..self.len()).collect::<Vec<_>>();
        for i in 0..K.min(all.len()) {
            let j = i + rng.next_u64() as usize % (all.len() - i);
            all.swap(i, j);
        }
        all.into_iter()
            .take(K)
            .map(|i| self.nodes[i].port)
            .collect()
    }
}
