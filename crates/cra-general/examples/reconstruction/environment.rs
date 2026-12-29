//! Ground truth is private to evaluation: no predicates, role IDs, boolean
//! labels or counterfactual predictions enter either feedback API.
use super::*;
use serde::Serialize;
const SWAP: P = [0, 4, 2, 3, 1, 5];
pub(super) fn permutations(seed: u64) -> Vec<P> {
    fn generate(mut p: P, i: usize, r: &mut Vec<P>) {
        if i == p.len() {
            r.push(p);
            return;
        }
        for j in i..p.len() {
            p.swap(i, j);
            generate(p, i + 1, r);
            p.swap(i, j);
        }
    }
    let mut all = vec![];
    generate(ID, 0, &mut all);
    all.retain(|p| *p != ID && *p != SWAP);
    let mut rng = SplitMix64::new(seed ^ 0x4e6f_7761);
    for i in (1..all.len()).rev() {
        all.swap(i, rng.next_u64() as usize % (i + 1));
    }
    all.push(SWAP);
    assert_eq!(all.len(), 719);
    all
}

#[derive(Serialize)]
pub(super) struct Env {
    name: &'static str,
    mapping: P,
    // Membership of each arrangement of role pairs. Arbitrary
    // outcomes are sampled independently of the CRA and of its probes.
    allowed: u8,
}
impl Env {
    pub fn prior() -> [Self; 3] {
        [("constant", 255), ("one", 85), ("interaction", 153)].map(|(name, allowed)| Self {
            name,
            mapping: [1, 4, 2, 5, 0, 3],
            allowed,
        })
    }
    pub fn novel(seed: u64) -> [Self; 2] {
        let mut rng = SplitMix64::new(seed ^ 0x9162_953b);
        let mut mapping = ID;
        for i in (1..6).rev() {
            mapping.swap(i, rng.next_u64() as usize % (i + 1))
        }
        for pair in mapping.chunks_mut(2) {
            pair.sort();
        }
        [
            Self {
                name: "relabeled",
                mapping,
                allowed: 153,
            },
            Self {
                name: "unseen",
                mapping,
                allowed: (rng.next_u64() as u8) | 1,
            },
        ]
    }
    pub fn shared(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x1a64_7c29);
        let mut roles = ID;
        for i in (1..6).rev() {
            roles.swap(i, rng.next_u64() as usize % (i + 1));
        }
        let [a, b, c, d, ..] = roles;
        let mut mapping = [a, b, a, c, a, d];
        for pair in mapping.chunks_mut(2) {
            pair.sort();
        }
        Self {
            name: "shared",
            mapping,
            allowed: rng.next_u64() as u8 | 1,
        }
    }
    pub fn applies(&self, p: P) -> bool {
        let mut pos = ID;
        for (i, r) in p.into_iter().enumerate() {
            pos[r] = i;
        }
        let mut key = 0;
        for (k, pair) in self.mapping.chunks(2).enumerate() {
            key |= usize::from(pos[pair[0]] > pos[pair[1]]) << k;
        }
        self.allowed & (1 << key) != 0
    }
    pub fn answer(&self, w: &World, p: P, (x, v): (f64, f64)) -> world::X {
        if self.applies(p) {
            w.goal(x, v, 1.)
        } else {
            w.original(x)
        }
    }
    // Independent exhaustive localization, not inferred from the rule's syntax.
    pub fn dependencies(&self, layouts: &[P]) -> BTreeSet<Relation> {
        let mut result = BTreeSet::new();
        for &p in layouts {
            for i in 0..5 {
                let mut other = p;
                other.swap(i, i + 1);
                if self.applies(p) != self.applies(other) {
                    result.insert(Relation(p[i].min(p[i + 1]), p[i].max(p[i + 1])));
                }
            }
        }
        result
    }
}
