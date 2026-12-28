//! Acquiring a fresh binding with an induced representation. Materialize
//! only the verified latent values and the shared reader, never a 64-row
//! table of per-task predictions.
use super::*;
use std::{array, cmp::Reverse};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    Verified,
    Rejected,
    Conflict,
    Budget,
    NoRepresentation,
}

#[derive(Clone, Debug, Serialize)]
pub struct WriteEvent {
    pub slot: usize,
    pub observed: u8,
    pub allowed: u8,
    pub before_mask: u8,
    pub after_mask: u8,
}
#[derive(Clone, Debug, Serialize)]
pub struct Probe {
    pub x: u8,
    pub before: [Option<u8>; 3],
    pub observed: u8,
    pub proposed: [WriteEvent; 3],
    pub committed: bool,
    pub challenge: bool,
}
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub symbol: u8,
    pub budget: usize,
    pub probes: Vec<Probe>,
    pub status: Status,
    pub initialized: usize,
    pub partial_writes: usize,
    pub nonidentity_writes: usize,
    pub challenges: usize,
    pub submissions: usize,
    pub commitment: Option<String>,
}
impl Report {
    pub(super) fn empty(symbol: u8, budget: usize) -> Self {
        Self {
            symbol,
            budget,
            probes: vec![],
            status: Status::NoRepresentation,
            initialized: 0,
            partial_writes: 0,
            nonidentity_writes: 0,
            challenges: 0,
            submissions: 0,
            commitment: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Concept {
    symbol: u8,
    representation: usize,
    values: Vec<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Intervention {
    None,
    RawWrite,
    ForceSingle,
    InOrder,
}

impl Representation {
    fn predict(&self, values: &[u8], x: u8, reader: Option<&Executor>) -> Result<Option<u8>> {
        let cells = array::from_fn::<_, 3, _>(|i| self.cell(x, i));
        let input = cells.map(|(s, _)| values[s]);
        let rows = cells.map(|(_, ch)| ch.read);
        if let Some(r) = reader {
            return Ok(r.read_rows(input, rows)?.map(pack));
        }
        Ok(Some(pack(array::from_fn(|i| rows[i][input[i] as usize]))))
    }
    fn choose(&self, values: &[u8], asked: &BTreeSet<u8>) -> Option<u8> {
        (0..64)
            .filter(|x| public(*x) && !asked.contains(x))
            .max_by_key(|&x| {
                // Count remaining pairs of states this input separates.
                // Count each pair just once even if multiple readings split it.
                let mut splits = BTreeSet::new();
                for i in 0..3 {
                    let (s, ch) = self.cell(x, i);
                    for a in 0..4 {
                        for b in a + 1..4 {
                            if values[s] & (1 << a) != 0
                                && values[s] & (1 << b) != 0
                                && ch.read[a] != ch.read[b]
                            {
                                splits.insert((s, a, b));
                            }
                        }
                    }
                }
                let novelty = (0..3)
                    .filter(|&i| {
                        asked
                            .iter()
                            .all(|&old| self.cell(old, i).1 != self.cell(x, i).1)
                    })
                    .count();
                (splits.len(), novelty, Reverse(x))
            })
    }

    pub(super) fn execute(
        &self,
        t: &mut impl Oracle,
        budget: usize,
    ) -> Result<(Report, Option<Vec<u8>>)> {
        self.intervene(t, budget, Intervention::None)
    }
    // Experimental counterfactuals only. Never used to publish a binding.
    pub(super) fn intervene(
        &self,
        t: &mut impl Oracle,
        budget: usize,
        arm: Intervention,
    ) -> Result<(Report, Option<Vec<u8>>)> {
        ensure!(
            self.valid() && budget <= 48,
            "invalid representation or budget"
        );
        let symbol = single(t)?;
        let mut report = Report::empty(symbol, budget);
        report.status = Status::Budget;
        let mut values = vec![15u8; self.slots];
        let mut asked = BTreeSet::new();
        let mut claim = None;
        for _ in 0..budget {
            // Commit the entire model before any of the four challenges.
            if claim.is_none() && report.initialized == self.slots {
                ensure!(
                    values.iter().all(|v| v.is_power_of_two()),
                    "unresolved slot"
                );
                let v: Vec<_> = values.iter().map(|v| v.trailing_zeros() as u8).collect();
                let mut table = [0; 64];
                for (x, y) in table.iter_mut().enumerate() {
                    *y = self
                        .predict(&v, x as u8, None)?
                        .context("unknown prediction")?;
                }
                report.commitment = Some(digest(&table.as_slice())?);
                claim = Some((v, table));
            }
            let x = if arm == Intervention::InOrder {
                (0..64).find(|&x| public(x) && !asked.contains(&x))
            } else {
                self.choose(&values, &asked)
            }
            .context("empty public menu")?;
            ensure!(asked.insert(x), "repeated probe");
            let before = array::from_fn(|i| {
                let (s, ch) = self.cell(x, i);
                (0..4)
                    .find(|&label| values[s] & !ch.write[label] == 0)
                    .map(|v| v as u8)
            });
            let y = t.ask(symbol, x)?;
            ensure!(y < 64, "invalid public answer");
            let labels = digits(y);
            let mut next = values.clone();
            let mut consistent = true;
            // Check all proposals against the staged copy, including two
            // outputs that route to the same previously empty variable.
            let proposed = array::from_fn(|i| {
                let (slot, ch) = self.cell(x, i);
                let observed = labels[i];
                let evidence = ch.write[observed as usize];
                let allowed = match arm {
                    Intervention::RawWrite => 1 << observed,
                    Intervention::ForceSingle => {
                        let compatible = evidence & next[slot];
                        compatible & compatible.wrapping_neg()
                    }
                    _ => evidence,
                };
                let before_mask = next[slot];
                let after_mask = before_mask & allowed;
                consistent &= after_mask != 0;
                next[slot] = after_mask;
                WriteEvent {
                    slot,
                    observed,
                    allowed,
                    before_mask,
                    after_mask,
                }
            });
            if let Some((_, table)) = &claim {
                consistent &= table[x as usize] == y;
            }
            if consistent {
                for e in &proposed {
                    if e.after_mask != e.before_mask {
                        if e.after_mask.is_power_of_two() {
                            report.initialized += 1;
                            report.nonidentity_writes +=
                                usize::from(e.after_mask != 1 << e.observed);
                        } else {
                            report.partial_writes += 1;
                        }
                    }
                }
                values = next;
            }
            report.probes.push(Probe {
                x,
                before,
                observed: y,
                proposed,
                committed: consistent,
                challenge: claim.is_some(),
            });
            if !consistent {
                report.status = Status::Conflict;
                break;
            }
            if let Some((v, table)) = &claim {
                report.challenges += 1;
                if report.challenges == CHALLENGES {
                    report.submissions = 1;
                    if t.certify(symbol, table)? {
                        report.status = Status::Verified;
                        return Ok((report, Some(v.clone())));
                    }
                    report.status = Status::Rejected;
                    break;
                }
            }
        }
        Ok((report, None))
    }
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Store {
    representations: Vec<Representation>,
    chapters: Vec<Concept>,
}
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Memory(Store);
const SCHEMA: &str = "cra-represented-concepts-v5";

impl Memory {
    pub fn chapters(&self) -> usize {
        self.0.chapters.len()
    }
    pub fn acquire(
        &mut self,
        t: &mut impl Oracle,
        budget: usize,
        archive: &Archive,
    ) -> Result<Report> {
        ensure!(budget <= 48 && self.chapters() < 64, "bad lesson limits");
        let Some(rep) = archive.active() else {
            return Ok(Report::empty(single(t)?, budget));
        };

        let (report, values) = rep.execute(t, budget)?;
        if let Some(values) = values {
            let representation = self
                .0
                .representations
                .iter()
                .position(|old| old == rep)
                .unwrap_or_else(|| {
                    let id = self.0.representations.len();
                    self.0.representations.push(rep.clone());
                    id
                });
            self.0.chapters.push(Concept {
                representation,
                symbol: report.symbol,
                values,
            });
        }
        Ok(report)
    }
    pub fn infer(&self, chapter: usize, x: u8, reader: Option<&Executor>) -> Result<Option<u8>> {
        ensure!(x < 64, "invalid input");
        let Some(c) = self.0.chapters.get(chapter) else {
            return Ok(None);
        };
        self.0
            .representations
            .get(c.representation)
            .context("missing representation")?
            .predict(&c.values, x, reader)
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(SCHEMA, &self.0)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let s: Store = decode(SCHEMA, bytes)?;
        ensure!(
            s.chapters.len() <= 64
                && s.representations.len() <= s.chapters.len()
                && s.representations.iter().all(Representation::valid),
            "invalid program"
        );
        let mut used = BTreeSet::new();
        for c in &s.chapters {
            let rep = s
                .representations
                .get(c.representation)
                .context("unknown program")?;
            used.insert(c.representation);
            ensure!(
                c.values.len() == rep.slots && c.values.iter().all(|v| *v < 4),
                "invalid stored values"
            );
        }
        ensure!(
            used.len() == s.representations.len(),
            "orphan representation"
        );
        Ok(Self(s))
    }
    pub fn load(path: &Path) -> Result<Self> {
        Self::decode(&load(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        save(path, &self.encode()?)
    }
}
