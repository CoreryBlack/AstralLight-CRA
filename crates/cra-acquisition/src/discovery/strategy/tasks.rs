//! Independent finite worlds for testing inquiry strategies. Only the
//! experiment harness handles identities. Learners receive an Oracle.
use crate::discovery::{Oracle, public};
use anyhow::{Context, Result, ensure};
use cra_general::rng::{SplitMix64, fnv1a64};
use sha2::{Digest, Sha256};
use std::{array, collections::BTreeMap};

#[derive(Clone)]
struct Symbol {
    table: [u8; 64],
    seen: u64,
    sealed: bool,
}

#[derive(Clone)]
pub(crate) struct Task {
    symbols: BTreeMap<u8, Symbol>,
    budget: usize,
    asked: usize,
}

fn shuffled<T, const N: usize>(rng: &mut SplitMix64, mut values: [T; N]) -> [T; N] {
    for i in (1..N).rev() {
        values.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    values
}

// Balanced many-to-one maps. Exclude degenerate maps that ignore a variable.
fn interaction(rng: &mut SplitMix64) -> [u8; 16] {
    loop {
        let values = shuffled(rng, array::from_fn(|i| (i % 4) as u8));
        let same_rows = (4..16).all(|i| values[i] == values[i % 4]);
        let constant_rows = (0..16).all(|i| values[i] == values[i / 4 * 4]);
        if !same_rows && !constant_rows {
            return values;
        }
    }
}

impl Task {
    pub(crate) fn new(family: &str, seed: u64, budget: usize) -> Result<Self> {
        let size = match family {
            "mixed" | "exception" => 4,
            "shift" => 3,
            "single" => 1,
            _ => anyhow::bail!("unknown strategy task"),
        };
        let base = if family == "exception" {
            "mixed"
        } else {
            family
        };
        let mut rng = SplitMix64::new(seed ^ fnv1a64(base));
        // Label order is unrelated to the order in which roles are built.
        let labels = shuffled(&mut rng, array::from_fn::<_, 256, _>(|i| i as u8));
        let mut symbols = BTreeMap::<u8, Symbol>::new();
        for label in labels {
            if symbols.keys().any(|id| id.abs_diff(label) <= 1) {
                continue;
            }
            let role = symbols.len();
            let input = shuffled(&mut rng, [0, 1, 2]);
            let output = shuffled(&mut rng, [0, 1, 2]);
            let [p, q, r] = array::from_fn(|_| shuffled(&mut rng, [0, 1, 2, 3]));
            let [f, g, h] = array::from_fn(|_| interaction(&mut rng));
            let k = (rng.next_u64() % 4) as u8;
            let mut table = array::from_fn(|x| {
                let digits = [x / 16, x / 4 % 4, x % 4];
                let [a, b, c] = input.map(|i| digits[i]);
                let pair = 4 * a + b;
                let result = match (base, role) {
                    // Two simple operations, one pair, then three different
                    // pairs competing for a shared question budget.
                    ("mixed", 0) => [p[a], q[b], r[a]],
                    ("mixed", 1) => [p[a], k, q[c]],
                    ("mixed", 2) => [f[pair], q[b], r[c]],
                    ("mixed", _) => [f[pair], g[4 * b + c], h[4 * c + a]],
                    ("shift", 0) => [p[a], q[b], r[c]],
                    ("shift", 1) => [if p[a] < 2 { q[b] } else { r[b] }, (p[a] + q[b]) % 4, r[c]],
                    ("shift", _) => {
                        // A latent two-valued predicate changes how the
                        // third coordinate is used. No predicate is named.
                        let group = u8::from(p[a] / 2 == q[b] / 2);
                        [(r[c] + group) % 4, f[pair], k]
                    }
                    ("single", _) => [f[pair], g[pair], r[c]],
                    _ => unreachable!(),
                };
                let [hi, mid, lo] = output.map(|i| result[i]);
                hi * 16 + mid * 4 + lo
            });
            if family == "exception" && role == 0 {
                // Exactly one discrepancy outside the public domain.
                table[0] ^= 1;
            }
            symbols.insert(
                label,
                Symbol {
                    table,
                    seen: 0,
                    sealed: false,
                },
            );
            if symbols.len() == size {
                break;
            }
        }
        Ok(Self {
            symbols,
            budget,
            asked: 0,
        })
    }

    /// Each 64-byte function table has fixed width. The concatenation
    /// preserves multiplicity, ignoring symbol names and order.
    pub(super) fn identity(&self) -> String {
        let mut tables: Vec<_> = self.symbols.values().map(|s| &s.table).collect();
        tables.sort_unstable();
        let mut digest = Sha256::new();
        for table in tables {
            digest.update(table)
        }
        format!("{:x}", digest.finalize())
    }

    pub(super) fn components(&self) -> Vec<String> {
        let mut hashes: Vec<_> = self
            .symbols
            .values()
            .map(|symbol| format!("{:x}", Sha256::digest(symbol.table)))
            .collect();
        hashes.sort_unstable();
        hashes
    }

    pub(super) fn counts(&self) -> (usize, usize) {
        (
            self.asked,
            self.symbols.values().filter(|s| s.sealed).count(),
        )
    }
}

impl Oracle for Task {
    fn symbols(&self) -> Vec<u8> {
        self.symbols.keys().copied().collect()
    }

    fn ask(&mut self, op: u8, x: u8) -> Result<u8> {
        let symbol = self.symbols.get_mut(&op).context("unknown symbol")?;
        ensure!(public(x), "unavailable input");
        ensure!(!symbol.sealed, "symbol already submitted");
        let bit = 1u64 << x;
        ensure!(symbol.seen & bit == 0, "repeated question");
        ensure!(self.asked < self.budget, "question budget exhausted");
        self.asked += 1;
        symbol.seen |= bit;
        Ok(symbol.table[x as usize])
    }

    fn certify(&mut self, op: u8, prediction: &[u8; 64]) -> Result<bool> {
        let symbol = self.symbols.get_mut(&op).context("unknown symbol")?;
        ensure!(!symbol.sealed, "one submission per symbol");
        symbol.sealed = true;
        Ok(&symbol.table == prediction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn world_and_component_fingerprints_are_label_invariant_and_disjoint() -> Result<()> {
        let mut worlds = BTreeSet::new();
        let mut components = BTreeSet::new();
        for (family, n) in [("mixed", 4), ("shift", 3), ("single", 1)] {
            for seed in 0..72 {
                let task = Task::new(family, seed, 32)?;
                let labels = task.symbols();
                assert_eq!(labels.len(), n);
                assert!(labels.windows(2).all(|w| w[1] - w[0] > 1));
                let mut renamed = task.clone();
                renamed.symbols = labels
                    .into_iter()
                    .rev()
                    .zip(task.symbols.values().cloned())
                    .collect();
                assert_eq!(task.identity(), renamed.identity());
                assert_eq!(task.components(), renamed.components());
                assert!(worlds.insert(task.identity()));
                for table in task.components() {
                    assert!(
                        components.insert(table),
                        "{family} seed={seed} repeats an operation"
                    );
                }
            }
        }
        assert_eq!(worlds.len(), 72 * 3);
        assert_eq!(components.len(), 72 * (4 + 3 + 1));
        Ok(())
    }

    #[test]
    fn only_accessible_labels_are_shared_with_the_private_exception() -> Result<()> {
        let mut source = Task::new("mixed", 9, 192)?;
        let mut changed = Task::new("exception", 9, 192)?;
        assert_eq!(source.symbols(), changed.symbols());
        assert_ne!(source.identity(), changed.identity());
        let mut failures = 0;
        for op in source.symbols() {
            for x in 0..64 {
                if public(x) {
                    assert_eq!(source.ask(op, x)?, changed.ask(op, x)?);
                } else {
                    assert!(source.ask(op, x).is_err());
                    assert!(changed.ask(op, x).is_err());
                }
            }
            let table = source.symbols[&op].table;
            assert!(source.certify(op, &table)?);
            failures += usize::from(!changed.certify(op, &table)?);
        }
        assert_eq!(failures, 1);
        assert_eq!(changed.counts(), (192, 4));
        Ok(())
    }

    #[test]
    fn budget_and_rejection_are_final() -> Result<()> {
        let mut task = Task::new("shift", 19, 2)?;
        let ops = task.symbols();
        let (a, b, c) = (ops[0], ops[1], ops[2]);
        let before = task.identity();
        assert!(task.ask(a + 1, 1).is_err());
        assert!(task.ask(a, 64).is_err());
        assert!(task.ask(a, 0).is_err());
        task.ask(a, 1)?;
        assert!(task.ask(a, 1).is_err());
        let mut wrong = task.symbols[&a].table;
        wrong[0] ^= 1;
        assert!(!task.certify(a, &wrong)?);
        assert!(task.ask(a, 2).is_err());
        assert!(task.certify(a, &wrong).is_err());
        task.ask(b, 1)?;
        assert!(task.ask(c, 1).is_err());
        assert_eq!(task.counts(), (2, 1));
        assert_eq!(before, task.identity());
        Ok(())
    }
}
