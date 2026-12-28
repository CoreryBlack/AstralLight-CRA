//! The generator is private to the examiner. The learner receives only an
//! opaque symbol, public observations and one terminal bit of feedback.
use crate::discovery::{Oracle, public, strategy::Environment};
use anyhow::{Result, ensure};
use cra_general::rng::{SplitMix64, fnv1a64};
use sha2::{Digest, Sha256};
use std::array;

type Roots = [[u8; 3]; 4];
type Maps = [[[u8; 4]; 3]; 16];
const IDENTITY: [u8; 4] = [0, 1, 2, 3];

#[derive(Clone)]
pub(super) struct World {
    symbol: u8,
    table: [u8; 64],
    budget: usize,
    seen: u64,
    sealed: bool,
}

fn roots(seed: u64, turned: bool) -> Roots {
    let name = if turned {
        "cra-v5/turn-roots"
    } else {
        "cra-v5/roots"
    };
    let mut rng = SplitMix64::new(seed ^ fnv1a64(name));
    array::from_fn(|_| array::from_fn(|_| (rng.next_u64() & 3) as u8))
}

fn maps(kind: &str) -> Result<Maps> {
    // Fixed streams selected for coverage of every possible input digit
    // across positions. No task seed or learner result enters this choice.
    let name = match kind {
        "loom" | "trap" => "cra-v5/maps/loom",
        "turn" => "cra-v5/maps/turn-6",
        "drift" => "cra-v5/maps/drift-0",
        "veil" => "cra-v5/maps/veil",
        "plain" => return Ok([[IDENTITY; 3]; 16]),
        _ => anyhow::bail!("unknown representation world"),
    };
    let mut rng = SplitMix64::new(fnv1a64(name));
    Ok(array::from_fn(|_| {
        array::from_fn(|_| {
            let mut p = IDENTITY;
            for i in (1..4).rev() {
                p.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            p
        })
    }))
}

impl World {
    pub(super) fn new(kind: &str, seed: u64, budget: usize) -> Result<Self> {
        let symbol = SplitMix64::new(seed ^ fnv1a64("cra-v5/symbol")).next_u64() as u8;
        let mut table = if kind == "noise" {
            let mut rng = SplitMix64::new(seed ^ fnv1a64("cra-v5/noise"));
            array::from_fn(|_| (rng.next_u64() & 63) as u8)
        } else {
            let turned = kind == "turn";
            let root = roots(
                if kind == "veil" {
                    seed ^ fnv1a64("veil")
                } else {
                    seed
                },
                turned,
            );
            let perm = maps(kind)?;
            array::from_fn(|x| {
                // Input 16*a + 4*b + c. Turn rotates the context from c
                // to a and the position from (a,b) to (b,c).
                let (pos, ctx) = if turned {
                    (x % 16, x / 16)
                } else {
                    (x / 4, x % 4)
                };
                (0..3).fold(0u8, |acc, i| {
                    let label = perm[pos][i][root[ctx][i] as usize];
                    // One of the three readings collapses two pairs. Which
                    // channel loses information depends on the position.
                    4 * acc
                        + if kind == "veil" && i == pos % 3 {
                            label / 2
                        } else {
                            label
                        }
                })
            })
        };
        if kind == "trap" {
            table[0] ^= 1;
        }
        Ok(Self {
            symbol,
            table,
            budget,
            seen: 0,
            sealed: false,
        })
    }
}

impl Oracle for World {
    fn symbols(&self) -> Vec<u8> {
        vec![self.symbol]
    }

    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        ensure!(op == self.symbol, "unknown symbol");
        ensure!(public(x), "unavailable input");
        ensure!(!self.sealed, "symbol already submitted");
        let bit = 1u64 << x;
        ensure!(self.seen & bit == 0, "repeated question");
        ensure!(
            (self.seen.count_ones() as usize) < self.budget,
            "question budget exhausted"
        );
        self.seen |= bit;
        Ok(self.table[x as usize])
    }

    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool> {
        ensure!(op == self.symbol, "unknown symbol");
        ensure!(!self.sealed, "one submission per symbol");
        self.sealed = true;
        Ok(prediction == &self.table)
    }
}

impl Environment for World {
    fn components(&self) -> Vec<String> {
        vec![self.identity()]
    }
    fn counts(&self) -> (usize, usize) {
        (self.seen.count_ones() as usize, usize::from(self.sealed))
    }
    fn identity(&self) -> String {
        format!("{:x}", Sha256::digest(self.table))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn fixed_maps_are_diverse_and_bijective() -> Result<()> {
        let mut systems = BTreeSet::new();
        for kind in ["loom", "turn", "drift"] {
            let m = maps(kind)?;
            assert!(systems.insert(m));
            for axis in 0..3 {
                let mut set = BTreeSet::new();
                for pos in &m {
                    let mut perm = pos[axis];
                    set.insert(perm);
                    perm.sort_unstable();
                    assert_eq!(perm, IDENTITY);
                }
                assert!(set.len() >= 8);
                for v in 0..4 {
                    assert_eq!(set.iter().map(|p| p[v]).collect::<BTreeSet<_>>().len(), 4);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn roots_can_be_recovered_by_the_examiner_in_every_position() -> Result<()> {
        for kind in ["loom", "turn", "drift", "plain"] {
            let m = maps(kind)?;
            for seed in 0..8 {
                let world = World::new(kind, seed, 48)?;
                let root = roots(seed, kind == "turn");
                for (x, &answer) in world.table.iter().enumerate() {
                    let (a, b, c) = (x / 16, x / 4 % 4, x % 4);
                    let (pos, ctx) = if kind == "turn" {
                        (4 * b + c, a)
                    } else {
                        (4 * a + b, c)
                    };
                    for (i, digit) in [answer / 16, answer / 4 % 4, answer % 4]
                        .into_iter()
                        .enumerate()
                    {
                        let recovered = m[pos][i].iter().position(|&v| v == digit);
                        assert_eq!(recovered, Some(root[ctx][i] as usize));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_tables_and_public_controls_are_distinct_except_for_traps() -> Result<()> {
        let mut complete = BTreeSet::new();
        let mut visible = BTreeSet::new();
        for seed in 0..160 {
            let loom = World::new("loom", seed, 48)?;
            for kind in ["loom", "turn", "drift", "plain", "noise", "trap", "veil"] {
                let mut world = World::new(kind, seed, 48)?;
                assert_eq!(world.symbols(), loom.symbols());
                assert!(complete.insert(world.identity()));
                let mut answers = Vec::new();
                for x in 0..64 {
                    if public(x) {
                        let value = world.ask(world.symbol, x)?;
                        if kind == "trap" {
                            assert_eq!(value, loom.table[x as usize])
                        }
                        answers.push(value);
                    } else {
                        assert!(world.ask(world.symbol, x).is_err());
                    }
                }
                assert_eq!(world.counts(), (48, 0));
                assert_eq!(visible.insert(answers), kind != "trap");
                let claim = if kind == "trap" {
                    assert_ne!(world.table[0], loom.table[0]);
                    assert_eq!(&world.table[1..], &loom.table[1..]);
                    loom.table
                } else {
                    world.table
                };
                assert_eq!(world.certify(world.symbol, &claim)?, kind != "trap");
                assert!(world.certify(world.symbol, &claim).is_err());
                assert_eq!(world.counts(), (48, 1));
            }
        }
        assert_eq!(complete.len(), 160 * 7);
        assert_eq!(visible.len(), 160 * 6);
        Ok(())
    }

    #[test]
    fn budget_and_one_shot_checks_hold_on_failed_calls() -> Result<()> {
        assert!(World::new("unknown", 0, 1).is_err());
        let mut world = World::new("loom", 0, 2)?;
        let mut copy = world.clone();
        let op = world.symbol;
        assert!(world.ask(op ^ 1, 1).is_err());
        assert!(world.ask(op, 64).is_err());
        assert!(world.certify(op ^ 1, &[0; 64]).is_err());
        assert_eq!(world.counts(), (0, 0));
        world.ask(op, 1)?;
        assert!(world.ask(op, 1).is_err());
        world.ask(op, 2)?;
        assert!(world.ask(op, 3).is_err());
        assert_eq!(world.counts(), (2, 0));
        assert_eq!(copy.counts(), (0, 0));
        let mut wrong = copy.table;
        wrong[0] ^= 1;
        assert!(!copy.certify(op, &wrong)?);
        assert!(copy.ask(op, 1).is_err());
        assert!(copy.certify(op, &wrong).is_err());
        Ok(())
    }
}
