//! Generic, equality-preserving renaming of atom strings. The model, not the
//! tokenizer, emits the punctuation, argument order, length and next record.
use super::{Example, R, generate};
use cra_general::{
    lm::{GeneralCraLm, working::WorkingMode},
    rng::SplitMix64,
};
use std::collections::{BTreeMap, BTreeSet};

// Punctuation codes match the original character codec. All digit runs,
// including multi-character names, are uninterpreted identifiers.
const MARKS: &[u8] = b"+-*/=";
pub const END: u32 = 15;
const SEP: u32 = 16;
const OTHER: u32 = 17;
const REF: u32 = 18;
pub const V: usize = 30;

#[derive(Clone, Debug)]
pub struct Record {
    pub symbols: Vec<u32>,
    pub names: Vec<String>,
}

impl Record {
    pub fn parse(s: &str) -> R<Self> {
        let mut names = vec![];
        let mut symbols = vec![];
        let mut i = 0;
        while i < s.len() {
            let c = s.as_bytes()[i];
            if c.is_ascii_digit() {
                let start = i;
                while i < s.len() && s.as_bytes()[i].is_ascii_digit() {
                    i += 1;
                }
                let id = &s[start..i];
                let index = names.iter().position(|a| a == id).unwrap_or_else(|| {
                    names.push(id.to_owned());
                    names.len() - 1
                });
                if index >= V - REF as usize {
                    return Err("too many names".into());
                }
                symbols.push(REF + index as u32);
            } else {
                let k = MARKS
                    .iter()
                    .position(|&x| x == c)
                    .ok_or("unsupported punctuation")?;
                symbols.push(10 + k as u32);
                i += 1;
            }
        }
        if names.is_empty() {
            return Err("record without names".into());
        }
        Ok(Self { symbols, names })
    }

    // Bind by identity within this observation only. A name absent from
    // the first observation has no reference and cannot be instantiated.
    pub(super) fn relative(&self, other: &Self) -> Vec<u32> {
        other
            .symbols
            .iter()
            .map(|&s| {
                if s < REF {
                    return s;
                }
                let id = &other.names[(s - REF) as usize];
                self.names
                    .iter()
                    .position(|x| x == id)
                    .map_or(OTHER, |j| REF + j as u32)
            })
            .collect()
    }
    pub fn prefix(&self) -> Vec<u32> {
        let mut prefix = self.symbols.clone();
        prefix.push(SEP);
        prefix
    }
    pub fn render(&self, emitted: &[u32]) -> Option<String> {
        let mut s = String::new();
        for &k in emitted {
            if k >= REF {
                s.push_str(self.names.get((k - REF) as usize)?);
            } else {
                s.push(*MARKS.get(k.checked_sub(10)? as usize)? as char);
            }
        }
        Some(s)
    }
    fn group(&self) -> Vec<String> {
        let mut x = self.names.clone();
        x.sort();
        x
    }
    fn reserved(&self) -> bool {
        use sha2::{Digest, Sha256};
        Sha256::digest(self.group().join("|").as_bytes())[0] % 4 == 0
    }
}

pub fn unpack(s: &str) -> R<Example> {
    let (p, y) = s.split_once('=').ok_or("missing boundary")?;
    if y.is_empty()
        || y.len() > 3
        || !y.bytes().all(|b| b.is_ascii_digit())
        || !p.starts_with(|c: char| c.is_ascii_digit())
        || !p.ends_with(|c: char| c.is_ascii_digit())
    {
        return Err("invalid example".into());
    }
    Record::parse(s)?;
    Ok(Example::new(format!("{p}="), y))
}

pub type Pair = (Vec<u32>, Vec<u32>);
pub struct Experience {
    pub pairs: Vec<Pair>,
    audit: Vec<Record>,
    observed: BTreeMap<String, String>,
    pub correct: usize,
}

impl Experience {
    pub fn collect(model: &GeneralCraLm, history: &[Example]) -> R<Self> {
        let queries = history
            .iter()
            .map(|q| q.prompt.as_str())
            .collect::<Vec<_>>();
        let y = generate(model, &queries, WorkingMode::Learned)?;
        let mut solved = Vec::new();
        let mut observed = BTreeMap::new();
        for (q, prediction) in history.iter().zip(y) {
            if observed
                .insert(q.prompt.clone(), q.answer.clone())
                .is_some()
            {
                return Err("duplicate observation".into());
            }
            if prediction == q.answer {
                solved.push(Record::parse(&format!("{}{prediction}", q.prompt))?);
            }
        }
        let correct = solved.len();
        let (audit, fit): (Vec<_>, Vec<_>) = solved.into_iter().partition(Record::reserved);
        // Jaccard nearest neighbours over identifiers, including all ties.
        // Different record lengths and unseen names are admissible.
        let mut pairs = vec![];
        for (i, x) in fit.iter().enumerate() {
            let (mut num, mut den) = (0, 1);
            let mut neighbours = vec![];
            for (j, y) in fit.iter().enumerate() {
                if i == j {
                    continue;
                }
                let n = x.names.iter().filter(|id| y.names.contains(id)).count();
                let d = x.names.len() + y.names.len() - n;
                if n == 0 || n * den < num * d {
                    continue;
                }
                if n * den > num * d {
                    neighbours.clear();
                    (num, den) = (n, d);
                }
                neighbours.push(y);
            }
            for y in neighbours {
                pairs.push((x.prefix(), x.relative(y)));
            }
        }
        Ok(Self {
            pairs,
            audit,
            observed,
            correct,
        })
    }
    pub fn check(&self, source: &Record, emitted: &[u32]) -> (usize, usize) {
        let mut confirmed = BTreeSet::new();
        let mut conflict = BTreeSet::new();
        for old in &self.audit {
            if old.symbols != source.symbols {
                continue;
            }
            let Some(s) = old.render(emitted) else {
                continue;
            };
            let Ok(e) = unpack(&s) else {
                continue;
            };
            let Some(y) = self.observed.get(&e.prompt) else {
                continue;
            };
            if *y == e.answer {
                confirmed.insert(old.group());
            } else {
                conflict.insert(old.group());
            }
        }
        (confirmed.len(), conflict.len())
    }
    pub fn held(&self) -> usize {
        self.audit.len()
    }
}

// Preserve all frequencies and target lengths, break the link to the source.
pub fn shuffle(pairs: &mut [Pair], r: &mut SplitMix64) {
    let mut by_size = BTreeMap::<(usize, usize), Vec<usize>>::new();
    for (i, (x, y)) in pairs.iter().enumerate() {
        by_size.entry((x.len(), y.len())).or_default().push(i);
    }
    for ids in by_size.values() {
        for i in (1..ids.len()).rev() {
            let j = r.next_u64() as usize % (i + 1);
            let (left, right) = pairs.split_at_mut(ids[i]);
            if i != j {
                std::mem::swap(&mut left[ids[j]].1, &mut right[0].1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_independent_support_and_observed_conflicts_only() {
        let a = Record::parse("2+3=5").unwrap();
        let b = Record::parse("4+5=9").unwrap();
        let refs = a.relative(&Record::parse("3+2=5").unwrap());
        let mut exp = Experience {
            pairs: vec![],
            audit: vec![a.clone(), a.clone(), b],
            observed: BTreeMap::from([("3+2=".into(), "5".into())]),
            correct: 0,
        };
        assert_eq!(exp.check(&a, &refs), (1, 0));
        exp.observed.insert("5+4=".into(), "8".into());
        assert_eq!(exp.check(&a, &refs), (1, 1));
        exp.observed.insert("5+4=".into(), "9".into());
        assert_eq!(exp.check(&a, &refs), (2, 0));
    }
}
