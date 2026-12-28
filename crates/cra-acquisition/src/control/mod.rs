//! Induce control knowledge from numerical feedback, without weight updates.
mod experiment;
mod plan;
use anyhow::{Context, Result, bail, ensure};
pub use experiment::{World, cycle, fixture, revise};
pub use plan::{Action, Execution, Number, Rule};
use plan::{Expression, OPS, hypotheses};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Write, path::Path};

pub trait Teacher {
    fn answer(&mut self, question: &str) -> Result<Number>;
}
pub const EXAMPLES: [&str; 4] = ["2+3*4", "(2+3)*4", "2*3+4", "2*(3+4)"];
fn pool() -> Vec<String> {
    let mut pool = vec![];
    for l in OPS {
        for r in OPS {
            pool.extend([
                format!("23{l}11{r}5"),
                format!("(23{l}11){r}5"),
                format!("23{l}(11{r}5)"),
            ]);
            for t in OPS {
                pool.push(format!("23{l}11{r}5{t}2"))
            }
        }
    }
    pool
}
fn predict(rule: &Rule, q: &str) -> Result<Number> {
    Ok(rule.execute(&Expression::parse(q)?)?.answer)
}
fn choose(rules: &[Rule]) -> Result<Option<String>> {
    let mut best = None;
    let mut score = rules.len() * rules.len();
    for q in pool() {
        let expr = Expression::parse(&q)?;
        let mut groups = BTreeMap::new();
        for r in rules {
            let y = r.execute(&expr)?.answer;
            *groups.entry(y).or_insert(0usize) += 1;
        }
        let loss = groups.values().map(|n| n * n).sum();
        if loss < score {
            best = Some(q);
            score = loss;
        }
    }
    Ok(best)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub question: String,
    pub answer: String,
    pub remaining: usize,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Review {
    pub discovery: Vec<Observation>,
    pub checks: Vec<Observation>,
    pub exhausted: bool,
    pub approved: bool,
}

#[derive(Debug, Serialize)]
pub struct Solution {
    pub expression: String,
    pub candidate_count: usize,
    pub same_dependencies: bool,
    pub representative: Rule,
    pub execution: Execution,
}

fn consensus(rules: &[Rule], q: &str) -> Result<Solution> {
    let e = Expression::parse(q)?;
    let first = rules.first().context("no explanation")?;
    let execution = first.execute(&e)?;
    let mut same_dependencies = true;
    for r in &rules[1..] {
        let other = r.execute(&e)?;
        ensure!(
            other.answer == execution.answer,
            "ambiguous result, need more evidence"
        );
        same_dependencies &= other.plan == execution.plan;
    }
    Ok(Solution {
        expression: q.into(),
        candidate_count: rules.len(),
        same_dependencies,
        representative: *first,
        execution,
    })
}

// Separate review, never used to narrow the candidate set.
const CHECKS: [&str; 8] = [
    "8-3-1",
    "48/6/2",
    "7+4*3",
    "(7+4)*3",
    "8*(9-(2+3))",
    "72/(2*(5+1))",
    "40-6/3+2",
    "18/(7-4)*2",
];

fn discover(t: &mut impl Teacher, budget: usize) -> Result<(Review, Vec<Rule>)> {
    ensure!(budget <= pool().len(), "excessive exploration budget");
    let mut rules = hypotheses();
    let mut discovery = vec![];
    let mut exhausted = false;
    let mut checks = vec![];
    loop {
        if rules.is_empty() {
            break;
        }
        let question = if let Some(q) = EXAMPLES.get(discovery.len()) {
            q.to_string()
        } else if let Some(q) = choose(&rules)? {
            if discovery.len() >= EXAMPLES.len() + budget {
                exhausted = true;
                break;
            }
            q
        } else {
            break;
        };
        let y = t.answer(&question)?;
        let expr = Expression::parse(&question)?;
        rules.retain(|r| r.execute(&expr).is_ok_and(|p| p.answer == y));
        discovery.push(Observation {
            question,
            answer: y.to_string(),
            remaining: rules.len(),
        });
    }
    let mut approved = !exhausted && !rules.is_empty();
    if approved {
        for q in CHECKS {
            let Ok(claim) = consensus(&rules, q) else {
                approved = false;
                break;
            };
            let y = t.answer(q)?;
            checks.push(Observation {
                question: q.into(),
                answer: y.to_string(),
                remaining: rules.len(),
            });
            if y != claim.execution.answer {
                approved = false;
                break;
            }
        }
    }
    Ok((
        Review {
            discovery,
            checks,
            exhausted,
            approved,
        },
        rules,
    ))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Event {
    key: String,
    budget: usize,
    review: Review,
}
#[derive(Default, Debug, Clone)]
pub struct Memory {
    events: Vec<Event>,
    rules: BTreeMap<String, Vec<Rule>>,
}
impl Memory {
    pub fn study(&mut self, key: &str, t: &mut impl Teacher, budget: usize) -> Result<Review> {
        ensure!(
            !key.is_empty() && key.len() <= 64 && self.events.len() < 64,
            "invalid memory limits"
        );
        let (review, rules) = discover(t, budget)?;
        if review.approved {
            self.rules.insert(key.to_owned(), rules);
        }
        self.events.push(Event {
            key: key.to_owned(),
            budget,
            review: review.clone(),
        });
        Ok(review)
    }
    pub fn solve(&self, key: &str, q: &str) -> Result<Solution> {
        consensus(self.rules.get(key).context("no accepted controller")?, q)
    }
    pub fn rollback(&mut self, key: &str) -> Result<()> {
        let i = self
            .events
            .iter()
            .rposition(|e| e.key == key && e.review.approved)
            .context("no accepted controller")?;
        let mut events = self.events.clone();
        events.remove(i);
        *self = Self::replay(events)?;
        Ok(())
    }
    fn replay(events: Vec<Event>) -> Result<Self> {
        let mut out = Self::default();
        for e in events {
            let mut log = e.review.discovery.iter().chain(&e.review.checks);
            let mut replay = Replay(&mut log);
            let actual = out.study(&e.key, &mut replay, e.budget)?;
            ensure!(
                actual == e.review && log.next().is_none(),
                "unreproducible evidence"
            );
        }
        Ok(out)
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        let data = serde_json::to_vec(&self.events)?;
        let hash = format!("{:x}", Sha256::digest(data));
        Ok(serde_json::to_vec(&("cra-control-v6", hash, &self.events))?)
    }
    pub fn decode(data: &[u8]) -> Result<Self> {
        ensure!(data.len() <= 1 << 20, "oversized memory");
        let (schema, hash, events): (String, String, Vec<Event>) = serde_json::from_slice(data)?;
        ensure!(
            schema == "cra-control-v6"
                && hash == format!("{:x}", Sha256::digest(serde_json::to_vec(&events)?)),
            "corrupt memory"
        );
        Self::replay(events)
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(fs::metadata(path)?.len() <= 1 << 20, "oversized memory");
        Self::decode(&fs::read(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        let mut file = fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
}
struct Replay<'a, 'b>(&'a mut dyn Iterator<Item = &'b Observation>);
impl Teacher for Replay<'_, '_> {
    fn answer(&mut self, q: &str) -> Result<Number> {
        let obs = self.0.next().context("missing observation")?;
        ensure!(q == obs.question, "wrong probe");
        let (n, d) = obs.answer.split_once('/').unwrap_or((&obs.answer, "1"));
        Number::ratio(n.parse()?, d.parse()?)
    }
}

#[cfg(test)]
mod tests;

pub mod paths;
