//! The edit distribution receives no scorer, alphabet decoder or world identity.
//! A local proposal can add/drop delayed edges, bypass or expose hidden paths,
//! change a neuron's nonlinearity, capacity or objective. The vocabulary of
//! edits and the comparisons on real observations remain explicit priors.
use super::{Evidence, network::*};
use crate::rng::SplitMix64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arm {
    A,
    B,
    C,
    D,
    E,
    F,
    Static,
    Locked,
    Lottery,
    Raw,
    OnlyCe,
    Passive,
    Fixed,
    NoState,
    NoArchive,
    NoPolicy,
    Inherited,
    Transfer,
}
impl Arm {
    pub fn search(self) -> bool {
        !matches!(
            self,
            Self::A | Self::B | Self::Static | Self::Locked | Self::Raw | Self::Transfer
        )
    }
    pub fn keep(self) -> bool {
        matches!(
            self,
            Self::D
                | Self::E
                | Self::Lottery
                | Self::Inherited
                | Self::Passive
                | Self::Fixed
                | Self::OnlyCe
                | Self::NoPolicy
                | Self::NoState
        )
    }
    pub fn learn(self) -> bool {
        matches!(
            self,
            Self::E
                | Self::Lottery
                | Self::Inherited
                | Self::Passive
                | Self::Fixed
                | Self::OnlyCe
                | Self::NoState
                | Self::NoArchive
        )
    }
    pub fn anchor(self) -> Option<Shape> {
        if self == Self::A {
            return None;
        }
        let mut spec = Shape::fixed(!self.search() && self != Self::Raw);
        spec.continuous = self == Self::Raw;
        if self == Self::Static {
            spec.rule = [Objective::Cohesion; 2];
        }
        if matches!(self, Self::Locked | Self::Inherited) {
            // Selected once on Phase 02B seed 1991849. No weights cross the split.
            spec = Shape {
                memory: true,
                continuous: false,
                first: 1,
                link: Link::Both,
                inputs: [5, 7],
                activation: [Act::Pass; 2],
                depth: [1; 2],
                width: [2, 6],
                rule: [Objective::Cohesion, Objective::Category],
                shared: true,
            };
        }
        Some(spec.canonical())
    }
}
const D: usize = 14;
const CH: usize = 4;
const NONLINEAR: [Act; 4] = [Act::Pass, Act::Squash, Act::Soft, Act::Rect];
const READ: [Objective; 2] = [Objective::Cohesion, Objective::Category];
const SIZES: [u8; 3] = [2, 4, 6];
const ROUTES: [Link; 4] = [Link::None, Link::Class, Link::Hidden, Link::Both];

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Policy {
    pub scores: [[f64; CH]; D],
    pub updates: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Archive {
    pub units: Vec<Unit>,
    pub policy: Policy,
}
impl Archive {
    pub fn remember(&mut self, unit: Unit) {
        self.units.retain(|u| u != &unit);
        self.units.insert(0, unit);
        self.units.truncate(2);
    }
    pub fn scalars(&self) -> usize {
        D * CH + self.units.iter().map(|u| u.kernel.len()).sum::<usize>()
    }
}
fn slot<T: PartialEq>(opts: &[T], value: T) -> usize {
    opts.iter().position(|x| *x == value).unwrap()
}
impl Policy {
    fn sample(&self, r: &mut SplitMix64, k: usize, n: usize, offset: f64) -> usize {
        let values = &self.scores[k][..n];
        let w = |i: usize| (values[i] + if i == 1 { offset } else { 0. }).exp();
        let u = r.unit();
        let sum = (0..n).map(w).sum::<f64>();
        let mut t = 0.;
        for i in 0..n {
            t += 0.1 / n as f64 + 0.9 * w(i) / sum;
            if u < t {
                return i;
            }
        }
        n - 1
    }
    fn draft(&self, r: &mut SplitMix64, arm: Arm, e: &Evidence) -> Shape {
        // How often are colliding observations distinguished by a delayed channel?
        // This is a proposal prior; only prospective tests accept or reject an edit.
        let gain = if e.conflicts == 0 {
            0.
        } else {
            1. - (e.incomplete.iter().sum::<usize>() as f64 / e.conflicts as f64).min(1.)
        };
        let bias = if arm == Arm::F { 0. } else { 5. * (gain - 0.5) };
        let mut new = Shape::fixed(self.sample(r, 0, 2, bias) == 1 && arm != Arm::NoState);
        new.first = self.sample(r, 1, 2, 0.) as u8;
        new.link = ROUTES[self.sample(r, 2, 4, 0.)];
        new.shared = self.sample(r, 3, 2, 0.) == 1;
        for j in 0..2 {
            let b = 4 + 5 * j;
            new.activation[j] = NONLINEAR[self.sample(r, b, 4, 0.)];
            new.width[j] = SIZES[self.sample(r, b + 1, 3, 0.)];
            new.depth[j] = 1 + self.sample(r, b + 2, 2, 0.) as u8;
            new.rule[j] = if arm == Arm::OnlyCe {
                Objective::Category
            } else {
                READ[self.sample(r, b + 3, 2, 0.)]
            };
            let drop = self.sample(r, b + 4, 4, 0.);
            if r.unit() < 0.2 {
                if drop < 3 {
                    new.inputs[j] &= !(1 << drop);
                } else if j != new.first as usize && new.link.hidden() {
                    new.inputs[j] = 0;
                }
            }
        }
        new
    }
    pub fn propose(&self, r: &mut SplitMix64, arm: Arm, data: &Evidence) -> Shape {
        self.draft(r, arm, data).canonical()
    }
    pub fn cross(&self, r: &mut SplitMix64, parent: Shape, arm: Arm, data: &Evidence) -> Shape {
        // Cross raw proposals before pruning dormant ports.
        let mut child = self.draft(r, arm, data);
        if r.unit() < 0.75 {
            child.memory = parent.memory;
        }
        if r.unit() < 0.70 {
            child.first = parent.first;
        }
        if r.unit() < 0.65 {
            child.link = parent.link;
        }
        if r.unit() < 0.5 {
            child.shared = parent.shared;
        }
        for i in 0..parent.ports() {
            if r.unit() < 0.55 {
                child.activation[i] = parent.activation[i];
            }
            if r.unit() < 0.55 {
                child.width[i] = parent.width[i];
            }
            if r.unit() < 0.55 {
                child.depth[i] = parent.depth[i];
            }
            if r.unit() < 0.65 {
                child.rule[i] = parent.rule[i];
            }
            if r.unit() < 0.55 {
                child.inputs[i] = parent.inputs[i];
            }
        }
        child.canonical()
    }
    // Empirical advantage over the same cohort on the same new observations.
    // No credit is assigned for never executed factors.
    pub fn reinforce(&mut self, trial: &[(Shape, f64)]) {
        if trial.is_empty() {
            return;
        }
        let mean = trial.iter().map(|r| r.1).sum::<f64>() / trial.len() as f64;
        for &(s, actual) in trial {
            let d = (actual - mean) * 1.6;
            let mut learn =
                |k: usize, v: usize| self.scores[k][v] = (self.scores[k][v] + d).clamp(-3., 3.);
            learn(0, s.memory as usize);
            if s.memory {
                learn(2, slot(&ROUTES, s.link));
                if s.link != Link::None {
                    learn(1, s.first as usize);
                }
                if s.link.class() {
                    learn(3, s.shared as usize);
                }
            }
            for j in 0..s.ports() {
                let b = 4 + 5 * j;
                learn(b, slot(&NONLINEAR, s.activation[j]));
                learn(b + 1, slot(&SIZES, s.width[j]));
                if s.activation[j] != Act::Pass {
                    learn(b + 2, (s.depth[j] - 1) as usize);
                }
                learn(b + 3, slot(&READ, s.rule[j]));
                let drop = (if s.memory { 7 } else { 3 }) ^ s.inputs[j];
                if drop != 0 {
                    learn(
                        b + 4,
                        if drop.count_ones() == 1 {
                            drop.trailing_zeros() as usize
                        } else {
                            3
                        },
                    );
                }
            }
        }
        self.updates += 1;
    }
}

impl Policy {
    /// Cover alternative supervision and inter-node visibility with both
    /// causal orders. Which endpoint, if either, is upstream is never fixed.
    pub fn diverse(&self, r: &mut SplitMix64, arm: Arm, e: &Evidence) -> Vec<Shape> {
        let mut set = Vec::new();
        for source in [false, true] {
            for a in READ {
                for b in READ {
                    let mut g = self.propose(r, arm, e);
                    if g.memory {
                        if arm != Arm::OnlyCe {
                            g.rule = [a, b];
                        }
                        g.link = match (source, g.link.hidden()) {
                            (true, true) => Link::Both,
                            (true, false) => Link::Class,
                            (false, true) => Link::Hidden,
                            (false, false) => Link::None,
                        };
                        g = g.canonical();
                    }
                    set.push(g);
                    let alt = if g.memory && g.link != Link::None {
                        let mut h = g;
                        h.first ^= 1;
                        h.canonical()
                    } else {
                        self.propose(r, arm, e)
                    };
                    set.push(alt);
                }
            }
        }
        for j in (1..set.len()).rev() {
            let i = r.next_u64() as usize % (j + 1);
            set.swap(i, j);
        }
        set
    }
}
