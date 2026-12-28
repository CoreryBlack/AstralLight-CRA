//! One-symbol arithmetic examiners. Different support overlap changes how
//! many unresolved cells can be reached by a single question. The generator
//! and all hidden labels stay on the examiner's side of the Oracle interface.
use crate::discovery::{Oracle, public, strategy::Environment};
use anyhow::{Result, ensure};
use cra_general::rng::{SplitMix64, fnv1a64};
use sha2::{Digest, Sha256};
use std::array;

#[derive(Clone)]
pub(super) struct World {
    symbol: u8,
    table: [u8; 64],
    budget: usize,
    asked: u64,
    sealed: bool,
}

fn shuffle<const N: usize>(rng: &mut SplitMix64, mut values: [usize; N]) -> [usize; N] {
    for i in (1..N).rev() {
        values.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    values
}

impl World {
    pub(super) fn new(kind: &str, seed: u64, budget: usize) -> Result<Self> {
        ensure!(
            matches!(kind, "weave" | "skew" | "trap"),
            "unknown operation world"
        );
        let family = if kind == "trap" { "weave" } else { kind };
        let mut rng = SplitMix64::new(seed ^ fnv1a64(family));
        let symbol = rng.next_u64() as u8;
        let inputs = shuffle(&mut rng, [0, 1, 2]);
        let outputs = shuffle(&mut rng, [0, 1, 2]);
        let [p, q, r, s, t, u] = array::from_fn(|_| shuffle(&mut rng, [0, 1, 2, 3]));
        let subtract = rng.next_u64() & 1 != 0;
        let mut table = array::from_fn(|x| {
            let raw = [x / 16, x / 4 % 4, x % 4];
            let [i, j, k] = inputs.map(|axis| raw[axis]);
            let (a, b, c) = (p[i], q[j], r[k]);
            // In skew, low and high are the result and carry/borrow of
            // the same operation. In weave, high acts on a different pair.
            let (l, h) = if family == "skew" { (a, b) } else { (b, c) };
            let (low, high, other) = if subtract {
                ((a + 4 - b) % 4, usize::from(l < h), (c + a) % 4)
            } else {
                ((a + b) % 4, (l + h) / 4, (c + 4 - a) % 4)
            };
            let result = [s[low], t[high], u[other]];
            let [hi, middle, lo] = outputs.map(|axis| result[axis]);
            (hi * 16 + middle * 4 + lo) as u8
        });
        if kind == "trap" {
            table[0] ^= 1;
        }
        Ok(Self {
            symbol,
            table,
            budget,
            asked: 0,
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
        ensure!(self.asked & bit == 0, "repeated question");
        ensure!(
            (self.asked.count_ones() as usize) < self.budget,
            "question budget exhausted"
        );
        self.asked |= bit;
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
        // V3 hashes each 64-byte table and the sorted concatenation. In a
        // one-symbol world the component and full-world hashes coincide.
        vec![self.identity()]
    }

    fn counts(&self) -> (usize, usize) {
        (self.asked.count_ones() as usize, usize::from(self.sealed))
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
    fn calculate_supports_from_the_actual_tables() -> Result<()> {
        let mut hashes = BTreeSet::new();
        for (family, pairs) in [("weave", 3), ("skew", 2)] {
            for seed in 0..32 {
                let task = World::new(family, seed, 48)?;
                let mut supports = BTreeSet::new();
                for column in [16, 4, 1] {
                    let digit = |x: usize| task.table[x] / column % 4;
                    let support: Vec<_> = [16, 4, 1]
                        .into_iter()
                        .filter(|&stride| {
                            (0..64).any(|x| digit(x) != digit(x - (x / stride % 4) * stride))
                        })
                        .collect();
                    assert_eq!(support.len(), 2);
                    supports.insert(support);
                }
                assert_eq!(supports.len(), pairs);
                assert!(hashes.insert(task.identity()));
                let mut renamed = task.clone();
                renamed.symbol ^= 1;
                assert_eq!(renamed.components(), task.components());
                assert_eq!(task.components(), [task.identity()]);
            }
        }
        assert_eq!(hashes.len(), 64);
        Ok(())
    }

    #[test]
    fn only_one_private_label_differs_and_rejection_is_terminal() -> Result<()> {
        let mut task = World::new("weave", 17, 48)?;
        let mut trap = World::new("trap", 17, 48)?;
        let op = task.symbol;
        assert_eq!(task.symbols(), trap.symbols());
        assert_ne!(task.identity(), trap.identity());
        assert_eq!(&task.table[1..], &trap.table[1..]);
        for x in 0..64 {
            if public(x) {
                assert_eq!(task.ask(op, x)?, trap.ask(op, x)?);
            } else {
                assert!(task.ask(op, x).is_err());
                assert!(trap.ask(op, x).is_err());
            }
        }
        let claim = task.table;
        assert!(task.certify(op, &claim)?);
        assert!(!trap.certify(op, &claim)?);
        assert!(trap.certify(op, &claim).is_err());
        assert_eq!(task.counts(), (48, 1));
        assert_eq!(trap.counts(), (48, 1));
        Ok(())
    }

    #[test]
    fn illegal_questions_are_not_charged_and_clones_are_isolated() -> Result<()> {
        assert!(World::new("unknown", 7, 1).is_err());
        let mut task = World::new("skew", 7, 2)?;
        let op = task.symbol;
        let mut copy = task.clone();
        assert!(task.ask(op ^ 1, 1).is_err());
        assert!(task.ask(op, 64).is_err());
        assert!(task.certify(op ^ 1, &[0; 64]).is_err());
        assert_eq!(task.counts(), (0, 0));
        task.ask(op, 1)?;
        assert!(task.ask(op, 1).is_err());
        task.ask(op, 2)?;
        assert!(task.ask(op, 3).is_err());
        assert_eq!(task.counts(), (2, 0));
        assert_eq!(copy.counts(), (0, 0));
        assert!(!copy.certify(op, &[0; 64])?);
        assert!(copy.ask(op, 3).is_err());
        assert!(copy.certify(op, &[0; 64]).is_err());
        let mut zero = World::new("skew", 7, 0)?;
        assert!(zero.ask(op, 1).is_err());
        Ok(())
    }
}
