//! Probe two linked ternary events. The environment decides admissibility,
//! and exposes only the requested observation after a proposal is selected.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq, serde::Serialize)]
pub struct Probe(pub u32, pub usize, pub u32, pub usize, pub u32);

#[derive(Debug, serde::Serialize)]
pub struct Trial {
    pub probe: Probe,
    pub predicted: [u32; 2],
    pub discrepancies: [usize; 2],
    pub suspect: usize,
    pub observed: [u32; 2],
    pub recalled: Option<usize>,
    pub accepted: bool,
    pub errors: [usize; 2],
}
impl Unit {
    pub fn investigate(
        &self,
        m: &mut GeneralCraLm,
        archive: &mut Vec<Example>,
        budget: usize,
        admissible: impl Fn(Probe) -> bool,
        mut observe: impl FnMut(Probe, usize) -> u32,
        mut random: Option<&mut crate::rng::SplitMix64>,
    ) -> Result<Vec<Trial>> {
        let symbols: BTreeSet<_> = archive.iter().flat_map(|x| x.ports).collect();
        let kinds: BTreeSet<_> = archive.iter().map(|x| x.kind).collect();
        let mut tried = BTreeSet::new();
        let mut log = vec![];
        let mut keys = vec![];
        for &k in &kinds {
            for i in 0..3 {
                for &a in &symbols {
                    for &b in &symbols {
                        keys.push((k, i, [a, b]));
                    }
                }
            }
        }
        self.samples(m, archive)?;
        for _ in 0..budget {
            let routes = self.routes(m)?;
            let rows: Vec<_> = keys
                .iter()
                .map(|&(k, i, x)| self.prompt(x, routes[k * 3 + i]))
                .collect();
            let mut memo = BTreeMap::new();
            for (ids, p) in keys.chunks(64).zip(rows.chunks(64)) {
                memo.extend(ids.iter().copied().zip(self.predict(m, p)?));
            }
            let mismatch = |k, ports: [u32; 3]| {
                (0..2)
                    .filter(|&i| memo.get(&(k, i, others(ports, i))) != Some(&ports[i]))
                    .count()
            };
            let known = |k, a, b| {
                archive
                    .iter()
                    .any(|x| x.kind == k && x.ports[..2] == [a, b])
            };
            let mut choices = vec![];
            for &k in &kinds {
                for &a in &symbols {
                    for &b in &symbols {
                        let d = memo[&(k, 2, [a, b])];
                        let first = mismatch(k, [a, b, d]);
                        for &l in &kinds {
                            for &c in &symbols {
                                let q = Probe(a, k, b, l, c);
                                if tried.contains(&q) || !admissible(q) {
                                    continue;
                                }
                                let e = memo.get(&(l, 2, [d, c])).copied().unwrap_or(u32::MAX);
                                let second = mismatch(l, [d, c, e]);
                                if known(k, a, b) && known(l, d, c) {
                                    continue;
                                }
                                if random.is_none() && first + second == 0 {
                                    continue;
                                }
                                choices.push((first + second, [first, second], q, [d, e]));
                            }
                        }
                    }
                }
            }
            if choices.is_empty() {
                break;
            }
            let idx = if let Some(r) = random.as_mut() {
                r.next_u64() as usize % choices.len()
            } else {
                choices
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, x)| x.0)
                    .unwrap()
                    .0
            };
            let (_, discrepancies, probe, predicted) = choices[idx];
            let suspect = usize::from(discrepancies[0] == 0);
            tried.insert(probe);
            let Probe(a, k, b, l, c) = probe;
            let end = observe(probe, 1);
            // A verified edge can identify the shared node from either side.
            let prior = archive.iter().enumerate().find_map(|(i, x)| {
                if x.kind == k && x.ports[..2] == [a, b] {
                    Some((i, x.ports[2]))
                } else if x.kind == l && x.ports[1..] == [c, end] {
                    Some((i, x.ports[0]))
                } else {
                    None
                }
            });
            let mid = prior.map(|x| x.1).unwrap_or_else(|| observe(probe, 0));
            let mut data = archive.clone();
            for x in [
                Example {
                    kind: k,
                    ports: [a, b, mid],
                },
                Example {
                    kind: l,
                    ports: [mid, c, end],
                },
            ] {
                if !data.iter().any(|v| v.kind == x.kind && v.ports == x.ports) {
                    data.push(x)
                }
            }
            let mut candidate = m.clone();
            let hist = self.fit(&mut candidate, &data, 3000, 1.)?;
            let errors = [hist[0], *hist.last().unwrap()];
            let accepted = errors[1] == 0;
            if accepted {
                *m = candidate;
                *archive = data;
            }
            log.push(Trial {
                probe,
                predicted,
                discrepancies,
                suspect,
                observed: [mid, end],
                recalled: prior.map(|x| x.0),
                accepted,
                errors,
            });
        }
        Ok(log)
    }
}
