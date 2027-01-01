//! Local neighbourhood of one existing learned circuit. No operators, labels,
//! or domain-specific scores appear in this module.
use super::super::network::{Act, Link};
use super::*;
use crate::rng::SplitMix64;

pub const LIMIT: usize = 232;
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Edit {
    Source,
    Connection,
    Activation,
    Tie,
    Width,
    Interaction,
}

fn neighbours(current: Shape) -> Vec<(Edit, Shape)> {
    let mut list = Vec::new();
    let mut add = |kind, s: Shape| {
        let u = s.canonical();
        if u != current
            && u.memory
            && u.first == current.first
            && u.depth == current.depth
            && u.count_scalars() <= LIMIT
            && !list.iter().any(|&(_, v)| v == u)
        {
            list.push((kind, u));
        }
    };
    for port in 0..2 {
        for input in 1..8 {
            let mut q = current;
            q.inputs[port] = input;
            let delta = input ^ current.inputs[port];
            if delta.count_ones() == 1
                || (delta.count_ones() == 2
                    && input.count_ones() == current.inputs[port].count_ones())
            {
                add(Edit::Source, q);
            }
        }
        for a in [Act::Pass, Act::Rect, Act::Squash, Act::Soft] {
            let mut q = current;
            q.activation[port] = a;
            add(Edit::Activation, q);
        }
        for width in [2, 4, 6] {
            let mut q = current;
            q.width[port] = width;
            add(Edit::Width, q);
        }
    }
    for link in [Link::Both, Link::Class, Link::Hidden, Link::None] {
        let mut q = current;
        q.link = link;
        add(Edit::Connection, q);
    }
    let mut q = current;
    q.shared = !q.shared;
    add(Edit::Tie, q);
    list
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Proposal {
    pub old: Shape,
    pub next: Shape,
    pub operation: Edit,
    pub options: usize,
    pub address: usize,
    pub inherited: usize,
    pub coin: bool,
    pub flip: bool,
}
impl Proposal {
    pub fn draw(old: Shape, seed: u64, round: usize) -> Self {
        let list = neighbours(old);
        let mut rng =
            SplitMix64::new(seed ^ 0x4f172033be25 ^ ((round as u64 + 1).wrapping_mul(0x8856ce71)));
        let address = (rng.next_u64() as usize) % list.len();
        let (operation, next) = list[address];
        Self {
            old,
            next,
            operation,
            options: list.len(),
            address,
            inherited: 0,
            coin: rng.next_u64() & 1 == 0,
            flip: rng.next_u64() & 1 == 0,
        }
    }
    // Mirrored stress test. Given the same unordered pair, the two starting
    // conditions differ only in which topology is initially active.
    pub fn opponent(old: Shape, seed: u64, round: usize, pair: (Shape, Shape, Edit)) -> Self {
        let mut proposal = Self::draw(old, seed, round);
        assert!(old == pair.0 || old == pair.1);
        proposal.next = if old == pair.0 { pair.1 } else { pair.0 };
        proposal.address = 0;
        proposal.options = 1;
        proposal.operation = pair.2;
        proposal
    }
    pub fn interaction(old: Shape, seed: u64, round: usize, observations: &[Query]) -> Self {
        // Draw the same two neutral controls as an ordinary edit, without
        // constructing a list of topologies that will never be tested.
        let mut c =
            SplitMix64::new(seed ^ 0x4f172033be25 ^ ((round as u64 + 1).wrapping_mul(0x8856ce71)));
        let _ = c.next_u64();
        let mut rng = SplitMix64::new(seed ^ ((round + 29) as u64).wrapping_mul(0x53cc72f32de01f));
        Self {
            old,
            next: old,
            operation: Edit::Interaction,
            address: observations[rng.next_u64() as usize % observations.len()].context as usize,
            options: observations
                .iter()
                .map(|q| q.context)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            coin: c.next_u64() & 1 == 0,
            flip: c.next_u64() & 1 == 0,
            inherited: 0,
        }
    }
    pub fn transfer(
        &mut self,
        g: &Graph,
        first: &[f64],
        second: &[f64],
    ) -> (Graph, Vec<f64>, Vec<f64>) {
        assert_eq!(g.spec, self.old);
        if self.operation == Edit::Interaction {
            let mut out = g.clone();
            out.flip_interaction(self.address);
            self.inherited = out.params.len();
            return (out, first.to_vec(), second.to_vec());
        }
        let (next, a, b, n) = g.reshape(self.next, first, second);
        self.inherited = n;
        assert!(next.params.len() <= LIMIT);
        (next, a, b)
    }
    pub fn install(&mut self, m: &mut Plastic) {
        let (next, a, b) = self.transfer(m.graph.as_ref().unwrap(), &m.first, &m.second);
        m.graph = Some(next);
        m.first = a;
        m.second = b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_and_one_step() {
        let s = super::super::super::policy::Arm::Locked.anchor().unwrap();
        let mut g = Graph::new(s, 0);
        for i in 0..50 {
            let opts = neighbours(g.spec);
            assert!(!opts.is_empty());
            for (_, v) in opts {
                assert_ne!(g.spec, v);
                let n = Graph::new(v, 1);
                assert!(n.params.len() <= LIMIT);
                assert_eq!(v.count_scalars(), n.params.len());
            }
            let p = Proposal::draw(g.spec, 19, i);
            g = Graph::new(p.next, i as u64);
        }
    }
}
