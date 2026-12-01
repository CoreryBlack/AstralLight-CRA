use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use serde::{Deserialize, de::DeserializeOwned};

const LEVELS: [Difficulty; 5] = [
    Difficulty::L1,
    Difficulty::L2,
    Difficulty::L3,
    Difficulty::L4,
    Difficulty::L5,
];

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, PartialOrd, Ord)]
pub(crate) enum Difficulty {
    L1,
    L2,
    L3,
    L4,
    L5,
}

impl Difficulty {
    fn label(self) -> &'static str {
        match self {
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
            Self::L4 => "L4",
            Self::L5 => "L5",
        }
    }

    fn category(self) -> Category {
        match self {
            Self::L1 => Category::Atomic,
            Self::L2 | Self::L3 | Self::L4 => Category::Composition,
            Self::L5 => Category::Correction,
        }
    }
}

#[derive(Clone, Copy, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Category {
    Atomic,
    Composition,
    Correction,
}

#[derive(Clone, Copy, Deserialize, Eq, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "snake_case")]
enum Domain {
    Algebra,
    Sequences,
    Geometry,
    Calculus,
    LinearAlgebra,
    Probability,
    Logic,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Theorem {
    id: String,
    domain: Domain,
    title: String,
    conditions: String,
    statement: String,
    proof: String,
    pitfall: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Problem {
    id: String,
    difficulty: Difficulty,
    family: String,
    category: Category,
    theorems: Vec<String>,
    prompt: String,
    solution: String,
    answer: String,
}

pub(crate) struct Corpus {
    theorems: Vec<Theorem>,
    problems: BTreeMap<Difficulty, Vec<Problem>>,
}

impl Corpus {
    pub(crate) fn load(root: &Path) -> io::Result<Self> {
        let train = root.join("train");
        let theorems = read_rows(&train.join("theorems.jsonl"))?;
        let mut problems = BTreeMap::new();
        for level in LEVELS {
            let path = train
                .join("problems")
                .join(format!("{}.jsonl", level.label()));
            problems.insert(level, read_rows(&path)?);
        }
        let corpus = Self { theorems, problems };
        corpus.validate()?;
        Ok(corpus)
    }

    fn validate(&self) -> io::Result<()> {
        let mut theorem_ids = BTreeSet::new();
        let mut theorem_titles = BTreeSet::new();
        for theorem in &self.theorems {
            check_id(&theorem.id, "TH-", 3)?;
            if !theorem_ids.insert(theorem.id.as_str())
                || !theorem_titles.insert(theorem.title.trim())
            {
                return Err(invalid(&theorem.id, "duplicate theorem ID or title"));
            }
            check_text(
                &theorem.id,
                &[
                    &theorem.title,
                    &theorem.conditions,
                    &theorem.statement,
                    &theorem.proof,
                    &theorem.pitfall,
                ],
            )?;
        }
        let mut referenced = BTreeSet::new();
        let mut problem_ids = BTreeSet::new();
        let mut prompts = BTreeSet::new();
        for (&level, problems) in &self.problems {
            let prefix = format!("P-{}-", level.label());
            for problem in problems {
                check_id(&problem.id, &prefix, 2)?;
                if problem.difficulty != level || problem.category != level.category() {
                    return Err(invalid(
                        &problem.id,
                        "difficulty/category does not match its training shard",
                    ));
                }
                if !problem_ids.insert(problem.id.as_str())
                    || !prompts.insert(problem.prompt.trim())
                {
                    return Err(invalid(&problem.id, "duplicate problem ID or prompt"));
                }
                if !problem.family.split('-').all(|part| {
                    !part.is_empty()
                        && part
                            .bytes()
                            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
                }) {
                    return Err(invalid(&problem.id, "invalid family ID"));
                }
                let unique = problem
                    .theorems
                    .iter()
                    .map(String::as_str)
                    .collect::<BTreeSet<_>>();
                let min = if matches!(level, Difficulty::L2 | Difficulty::L3) {
                    2
                } else {
                    1
                };
                if unique.len() < min
                    || unique.len() != problem.theorems.len()
                    || (level == Difficulty::L1 && unique.len() != 1)
                {
                    return Err(invalid(
                        &problem.id,
                        "invalid number of distinct theorem links",
                    ));
                }
                if let Some(missing) = unique.difference(&theorem_ids).next() {
                    return Err(invalid(&problem.id, format!("unknown theorem: {missing}")));
                }
                referenced.extend(unique);
                check_text(
                    &problem.id,
                    &[&problem.prompt, &problem.solution, &problem.answer],
                )?;
            }
        }
        if let Some(unused) = theorem_ids.difference(&referenced).next() {
            return Err(invalid(unused, "theorem has no linked training problem"));
        }
        Ok(())
    }

    pub(crate) fn report(&self, mut out: impl Write) -> io::Result<()> {
        let domains: BTreeSet<_> = self.theorems.iter().map(|theorem| theorem.domain).collect();
        let families: BTreeSet<_> = self
            .problems
            .values()
            .flatten()
            .map(|p| p.family.as_str())
            .collect();
        writeln!(
            out,
            "Retired archive (not for training or retrieval): {} theorem cards, {} domains, {} problems, {} family IDs",
            self.theorems.len(),
            domains.len(),
            self.problems.values().map(Vec::len).sum::<usize>(),
            families.len()
        )?;
        for (&level, rows) in &self.problems {
            writeln!(out, "{}: {} problems", level.label(), rows.len())?;
        }
        Ok(())
    }
}

fn invalid(context: impl std::fmt::Display, reason: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("{context}: {reason}"))
}

fn read_rows<T: DeserializeOwned>(path: &Path) -> io::Result<Vec<T>> {
    let file = File::open(path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    let rows = BufReader::new(file)
        .lines()
        .enumerate()
        .map(|(i, line)| {
            let context = || format!("{}:{}", path.display(), i + 1);
            let line = line.map_err(|error| invalid(context(), error))?;
            serde_json::from_str(&line).map_err(|error| invalid(context(), error))
        })
        .collect::<io::Result<Vec<T>>>()?;
    if rows.is_empty() {
        return Err(invalid(path.display(), "empty training shard"));
    }
    Ok(rows)
}

fn check_id(id: &str, prefix: &str, digits: usize) -> io::Result<()> {
    if id
        .strip_prefix(prefix)
        .is_some_and(|n| n.len() == digits && n.bytes().all(|b| b.is_ascii_digit()))
    {
        Ok(())
    } else {
        Err(invalid(id, "invalid record ID"))
    }
}

fn check_text(id: &str, fields: &[&str]) -> io::Result<()> {
    if fields.iter().any(|field| field.trim().is_empty() || field.chars().any(|c| c.is_control() || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}'))) {
        Err(invalid(id, "empty text or invisible formatting character"))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests;
