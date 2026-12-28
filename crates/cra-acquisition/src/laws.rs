//! Conjecture construction in learned memory. No calls to the hidden system.
use crate::Archive;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Equation {
    pub left: Vec<u8>,
    pub right: Vec<u8>,
}
#[derive(Debug, PartialEq, Eq, Serialize)]
pub enum Verdict {
    Unknown,
    Equal { checked: usize },
    Counterexample { input: u8, left: u8, right: u8 },
}

impl Archive {
    /// Test universal equality relative to this archive. The empty word
    /// denotes identity. An undecided rule cannot discharge a proof.
    pub fn prove(&self, world: u8, eq: &Equation) -> Result<Verdict> {
        ensure!(
            world < 2
                && [&eq.left, &eq.right]
                    .iter()
                    .all(|w| w.len() <= 8 && w.iter().all(|&x| x < 5)),
            "invalid equation"
        );
        for x in 0..64 {
            let run = |word: &[u8]| {
                if word.is_empty() {
                    Ok(Some(x))
                } else {
                    self.reason(world, x, word)
                }
            };
            let (Some(a), Some(b)) = (run(&eq.left)?, run(&eq.right)?) else {
                return Ok(Verdict::Unknown);
            };
            if a != b {
                return Ok(Verdict::Counterexample {
                    input: x,
                    left: a,
                    right: b,
                });
            }
        }
        Ok(Verdict::Equal { checked: 64 })
    }

    /// Infer simplifications of previously unasked words over the primitives.
    /// A small set of witnesses proposes a conjecture. The proof must survive
    /// a separate pass covering all states. No theorem is cached across revisions.
    pub fn discover(&self, world: u8) -> Result<Discovery> {
        self.bindings(world)?;
        let mut index: BTreeMap<Vec<u8>, Vec<Vec<u8>>> = BTreeMap::new();
        let mut frontier = vec![vec![]];
        let mut result = Discovery::default();
        for depth in 0..=3 {
            let mut next = vec![];
            for word in frontier {
                let mut samples = vec![];
                // Restrict conjecture generation to the three public book
                // inputs. Equal coordinates cannot distinguish permutations.
                const SEEDS: [u8; 3] = [0, 21, 42];
                for x in SEEDS {
                    if word.is_empty() {
                        samples.push(x)
                    } else if let Some(v) = self.reason(world, x, &word)? {
                        samples.push(v)
                    }
                }
                if samples.len() != SEEDS.len() {
                    continue;
                }
                let matches = index.entry(samples).or_default();
                let mut reduced = false;
                for witness in matches.iter() {
                    let eq = Equation {
                        left: word.clone(),
                        right: witness.clone(),
                    };
                    match self.prove(world, &eq)? {
                        Verdict::Equal { .. } => {
                            result.identities.push(eq);
                            reduced = true;
                            break;
                        }
                        Verdict::Counterexample { input, .. } => {
                            result.refutations.push((eq, input))
                        }
                        Verdict::Unknown => anyhow::bail!("missing concept after proposal"),
                    }
                }
                if !reduced {
                    matches.push(word.clone());
                }
                if depth < 3 {
                    for op in 0..3 {
                        let mut more = word.clone();
                        more.push(op);
                        next.push(more);
                    }
                }
            }
            frontier = next;
        }
        Ok(result)
    }
}

#[derive(Serialize, Default, Debug)]
pub struct Discovery {
    pub identities: Vec<Equation>,
    pub refutations: Vec<(Equation, u8)>,
}
