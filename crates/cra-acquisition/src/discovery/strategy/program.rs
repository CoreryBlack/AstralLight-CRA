//! Small, inspectable scheduling and inquiry programs. A clause is a
//! conjunction of one or two comparisons. Earlier clauses break ties first.
//! No instruction can name an operation, input, oracle or proposed answer.
use super::{Experience, digest};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{cmp::Reverse, collections::BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Signal {
    Observations,
    Checks,
    OpenOutputs,
    Holes,
    Rivals,
    LatentSearch,
    Uncertainty,
    Novelty,
    Dissent,
    Contrast,
    Unknown,
    UnseenPairs,
}

const FOCUS: [Signal; 6] = [
    Signal::Observations,
    Signal::Checks,
    Signal::OpenOutputs,
    Signal::Holes,
    Signal::Rivals,
    Signal::LatentSearch,
];
const PROBE: [Signal; 6] = [
    Signal::Uncertainty,
    Signal::Novelty,
    Signal::Dissent,
    Signal::Contrast,
    Signal::Unknown,
    Signal::UnseenPairs,
];
const MAX_RULES: usize = 4;
pub(super) type Signals = [u32; 12];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Test {
    signal: Signal,
    cut: u32,
    at_least: bool,
}
impl Test {
    fn fires(self, x: &Signals) -> bool {
        (x[self.signal as usize] >= self.cut) == self.at_least
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Clause(Vec<Test>);
impl Clause {
    fn fires(&self, x: &Signals) -> bool {
        self.0.iter().all(|t| t.fires(x))
    }
    fn preference(&self, p: &Pair) -> i32 {
        i32::from(self.fires(&p.better)) - i32::from(self.fires(&p.other))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
    focus: Vec<Clause>,
    probe: Vec<Clause>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) scope: Option<Scope>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Scope {
    pub per_symbol: bool,
    pub cut: usize,
    pub at_least: bool,
}
impl Scope {
    pub fn matches(self, n: usize, budget: usize) -> bool {
        let count = if self.per_symbol { budget / n } else { budget };
        (count >= self.cut) == self.at_least
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    pub better: Signals,
    pub other: Signals,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    pub applicable: usize,
    pub favored: usize,
    pub opposed: usize,
    pub episodes: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub method: Method,
    pub focus: Vec<Evidence>,
    pub probe: Vec<Evidence>,
}

impl Method {
    pub fn applies(&self, symbols: usize, budget: usize) -> bool {
        symbols != 0 && self.scope.is_none_or(|s| s.matches(symbols, budget))
    }
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.scope
                .is_none_or(|s| (1..=if s.per_symbol { 48 } else { 768 }).contains(&s.cut)),
            "invalid scope"
        );
        for (program, signals) in [(&self.focus, FOCUS), (&self.probe, PROBE)] {
            ensure!(program.len() <= MAX_RULES, "priority program too long");
            let mut prior = BTreeSet::new();
            for rule in program {
                ensure!(
                    (1..=2).contains(&rule.0.len())
                        && prior.insert(rule)
                        && rule
                            .0
                            .iter()
                            .all(|t| signals.contains(&t.signal) && t.cut > 0)
                        && rule.0.windows(2).all(|w| w[0].signal < w[1].signal),
                    "invalid comparison"
                );
            }
        }
        Ok(())
    }
    pub fn fingerprint(&self) -> Result<String> {
        digest(self)
    }
    pub(super) fn rank(&self, x: &Signals) -> u16 {
        self.focus
            .iter()
            .chain(&self.probe)
            .fold(0, |bits, r| (bits << 1) | u16::from(r.fires(x)))
    }
    pub fn without_probe(&self) -> Self {
        Self {
            scope: self.scope,
            focus: self.focus.clone(),
            probe: vec![],
        }
    }
    pub fn without_focus(&self) -> Self {
        Self {
            scope: self.scope,
            probe: self.probe.clone(),
            focus: vec![],
        }
    }
    pub fn propose(&self, episodes: &[Experience]) -> Result<Proposal> {
        let mut seen = BTreeSet::new();
        let unique: Vec<_> = episodes
            .iter()
            .filter(|e| seen.insert(&e.transcript_sha256))
            .cloned()
            .collect();
        let episodes = &unique;
        self.validate()?;
        ensure!(episodes.len() <= 128, "too many histories");
        let (focus, fe) = induce(episodes, FOCUS, &self.focus, |e| &e.focus);
        let (probe, pe) = induce(episodes, PROBE, &self.probe, |e| &e.probe);
        let method = Self {
            focus,
            probe,
            scope: None,
        };
        method.validate()?;
        Ok(Proposal {
            method,
            focus: fe,
            probe: pe,
        })
    }
    // A deliberately simple human rule for evaluation only. It is never
    // offered to the synthesizer, the repair search or the admission gate.
    pub(super) fn ready_first_control() -> Self {
        Self {
            scope: None,
            focus: vec![Clause(vec![Test {
                signal: Signal::OpenOutputs,
                cut: 1,
                at_least: false,
            }])],
            probe: vec![],
        }
    }
}

struct Example<'a> {
    episode: usize,
    pair: &'a Pair,
    revisits_error: bool,
}

// All cut points come from observed contrasts. Use order statistics to
// bound the search on large logs. There is no catalogue of named methods.
fn vocabulary(pairs: &[Example<'_>], signals: [Signal; 6]) -> Vec<Test> {
    let mut tests = vec![];
    for signal in signals {
        let i = signal as usize;
        let mut cuts = BTreeSet::new();
        for p in pairs {
            let a = p.pair.better[i];
            let b = p.pair.other[i];
            if a != b {
                cuts.insert(a.max(b));
            }
        }
        let step = cuts.len().div_ceil(12).max(1);
        for cut in cuts.into_iter().step_by(step) {
            for at_least in [true, false] {
                tests.push(Test {
                    signal,
                    cut,
                    at_least,
                })
            }
        }
    }
    tests
}

// Revisiting a policy gives one additional vote to an actual reversal of
// the previous ordering. The published counts always count observations once.
fn tally(rule: &Clause, pairs: &[Example<'_>]) -> (i64, Evidence) {
    let (mut favored, mut opposed, mut support, mut margin) = (0, 0, 0u128, 0i64);
    for p in pairs {
        let result = rule.preference(p.pair);
        if result > 0 {
            favored += 1;
            support |= 1u128 << p.episode;
        } else if result < 0 {
            opposed += 1;
        }
        margin += i64::from(result) * (1 + i64::from(p.revisits_error));
    }
    let evidence = Evidence {
        applicable: favored + opposed,
        favored,
        opposed,
        episodes: support.count_ones() as usize,
    };
    (margin - rule.0.len() as i64, evidence)
}

fn induce(
    history: &[Experience],
    signals: [Signal; 6],
    old: &[Clause],
    select: fn(&Experience) -> &[Pair],
) -> (Vec<Clause>, Vec<Evidence>) {
    let mut pairs = Vec::new();
    for (episode, e) in history.iter().enumerate() {
        for pair in select(e) {
            let previous = old.iter().map(|r| r.preference(pair)).find(|&v| v != 0);
            pairs.push(Example {
                episode,
                pair,
                revisits_error: previous == Some(-1),
            });
        }
    }
    let mut rules = vec![];
    let mut proof = vec![];
    for _ in 0..MAX_RULES {
        let tests = vocabulary(&pairs, signals);
        let mut rankings = Vec::new();
        let mut best = None;
        let mut consider = |rule: Clause| {
            let (margin, ev) = tally(&rule, &pairs);
            let key = (
                margin,
                Reverse(ev.opposed),
                ev.episodes,
                Reverse(rule.0.len()),
            );
            if ev.episodes >= 2
                && ev.favored > ev.opposed
                && margin > 0
                && best.as_ref().is_none_or(|(score, _, _)| key > *score)
            {
                best = Some((key, rule, ev));
            }
            margin
        };
        for &t in &tests {
            rankings.push((Reverse(consider(Clause(vec![t]))), t));
        }
        rankings.sort();
        // Refine promising predicates by adding a second condition. This
        // can exclude a set of counterexamples while retaining prior wins.
        for (_, first) in rankings.into_iter().take(6) {
            for &second in &tests {
                if first.signal == second.signal {
                    continue;
                }
                let mut conditions = vec![first, second];
                conditions.sort();
                consider(Clause(conditions));
            }
        }
        let Some((_, rule, ev)) = best else { break };
        pairs.retain(|p| rule.preference(p.pair) == 0);
        rules.push(rule);
        proof.push(ev);
    }
    (rules, proof)
}

impl Proposal {
    // Removing a clause changes the set of ties reaching all later clauses.
    // Recount those witnesses on the recorded observations, not on the gate.
    pub(super) fn recount(&mut self, history: &[Experience]) {
        fn recount_group(
            history: &[Experience],
            clauses: &[Clause],
            select: fn(&Experience) -> &[Pair],
        ) -> Vec<Evidence> {
            let mut seen = BTreeSet::new();
            let mut pairs = Vec::new();
            for (episode, e) in history
                .iter()
                .filter(|e| seen.insert(&e.transcript_sha256))
                .enumerate()
            {
                for pair in select(e) {
                    pairs.push(Example {
                        episode,
                        pair,
                        revisits_error: false,
                    });
                }
            }
            clauses
                .iter()
                .map(|c| {
                    let evidence = tally(c, &pairs).1;
                    pairs.retain(|p| c.preference(p.pair) == 0);
                    evidence
                })
                .collect()
        }
        self.focus = recount_group(history, &self.method.focus, |e| &e.focus);
        self.probe = recount_group(history, &self.method.probe, |e| &e.probe);
    }
    /// Minimal single-clause removals, plus removing a whole interacting
    /// group. Only a program previously derived from experience can be edited.
    pub(super) fn deletions(&self, history: &[Experience]) -> Vec<Proposal> {
        let mut edited = vec![];
        for focus in [true, false] {
            let len = if focus {
                self.method.focus.len()
            } else {
                self.method.probe.len()
            };
            for i in 0..len + usize::from(len > 1) {
                let mut v = self.clone();
                let (rules, ev) = if focus {
                    (&mut v.method.focus, &mut v.focus)
                } else {
                    (&mut v.method.probe, &mut v.probe)
                };
                if i == len {
                    rules.clear();
                    ev.clear();
                } else {
                    rules.remove(i);
                    ev.remove(i);
                }
                v.recount(history);
                edited.push(v);
            }
        }
        edited
    }
}
