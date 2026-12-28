//! Fresh examiners in all arms, no hidden labels in the synthesis path.
//! Discovery, repair and adjudication use separate mathematical functions.
use super::{
    Audit, Book, Counts, Library, Mechanism, Method, Report, Status, Trace, digest,
    repair::Evidence, worlds::World,
};
use crate::discovery::strategy::{Environment, Task};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, io::Write, path::Path};
mod benchmark;
pub use benchmark::fixture;
#[cfg(test)]
mod tests;
type Ids = BTreeSet<u8>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Score {
    verified: Ids,
    rejected: Ids,
    questions: usize,
    submissions: usize,
    views: usize,
    partitions: usize,
    scored: usize,
    truncated: bool,
    operations: Counts,
    report: String,
}
impl Score {
    fn record(r: &Report, a: &Audit) -> Result<Self> {
        let ids = |status| {
            r.decisions
                .iter()
                .filter(|d| d.status == status)
                .map(|d| d.op)
                .collect()
        };
        Ok(Self {
            verified: ids(Status::Verified),
            rejected: ids(Status::Rejected),
            questions: r.probes.len(),
            submissions: r.proof_calls,
            views: r.evaluated_views,
            partitions: r.partition_visits,
            scored: r.scored_questions,
            truncated: r.search_truncated,
            operations: a.counts.clone(),
            report: digest(r)?,
        })
    }
    fn valid(&self, c: &Case) -> bool {
        let s = &self.operations;
        self.verified.is_disjoint(&self.rejected)
            && self.submissions == self.verified.len() + self.rejected.len()
            && self.submissions <= c.components.len()
            && self.questions <= c.budget
            && s.changed <= s.actions
            && s.actions <= self.questions
            && s.plans <= s.actions
            && s.completed <= s.plans
            && s.contradicted <= s.plans - s.completed
            && s.invalidated <= s.plans - s.completed - s.contradicted
            && s.sensed == 2 * self.questions
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    identity: String,
    components: Vec<String>,
    budget: usize,
}
impl Case {
    fn new(t: &impl Environment, budget: usize) -> Result<Self> {
        ensure!(
            t.counts() == (0, 0) && t.symbols().len() == t.components().len(),
            "need fresh examiner"
        );
        Ok(Self {
            identity: t.identity(),
            components: t.components(),
            budget,
        })
    }
    fn claim(&self, used: &mut BTreeSet<String>) -> Result<()> {
        ensure!(
            (1..=16).contains(&self.components.len()) && self.budget <= 48 * self.components.len(),
            "bad operation budget"
        );
        for c in &self.components {
            ensure!(
                !c.is_empty() && used.insert(c.clone()),
                "repeated function in operation panels: {c}"
            );
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Trial {
    case: Case,
    parent: Score,
    original: Score,
    revised: Score,
    completed_on: BTreeSet<usize>,
}
impl Trial {
    fn harm(&self) -> bool {
        !self.parent.verified.is_subset(&self.revised.verified)
            || !self.revised.rejected.is_subset(&self.parent.rejected)
            || self.revised.truncated
            || self.revised.operations.contradicted > 0
            || self.revised.operations.invalidated > 0
            || (self.revised.verified == self.parent.verified
                && self.revised.questions > self.parent.questions)
    }
    fn win(&self) -> bool {
        self.revised.operations.completed > 0
            && self.revised.operations.changed > 0
            && (self.revised.verified.len() > self.parent.verified.len()
                || self.revised.questions < self.parent.questions)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lesson {
    case: Case,
    score: Score,
    trace: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Protocol {
    Mixed,
    Skew,
    Joint,
    JointOnce,
    External,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Round {
    lessons: Vec<Lesson>,
    contexts: Vec<Evidence>,
    revision: Option<Mechanism>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    protocol: Protocol,
    parent: String,
    discovery: Vec<Lesson>,
    proposal: Option<Mechanism>,
    rounds: Vec<Round>,
    revision: Option<Mechanism>,
    confirmation: Vec<Trial>,
    revoked: bool,
}

const REPAIR_LIMIT: usize = 4;
impl Record {
    fn sources(&self) -> impl Iterator<Item = &Lesson> {
        self.discovery
            .iter()
            .chain(self.rounds.first().into_iter().flat_map(|r| &r.lessons))
    }
    fn approved(&self) -> bool {
        let Some(m) = self.revision.as_ref() else {
            return false;
        };
        !m.recipes.is_empty()
            && !self.confirmation.iter().any(Trial::harm)
            && self.confirmation.iter().filter(|t| t.win()).count() >= 2
            && (0..m.recipes.len()).all(|i| {
                self.confirmation
                    .iter()
                    .filter(|t| t.win() && t.completed_on.contains(&i))
                    .count()
                    >= 2
            })
    }
    fn check(&self, mut used: BTreeSet<String>) -> Result<()> {
        ensure!(
            !self.revoked || self.approved(),
            "revocation without approval"
        );
        for lesson in self.sources() {
            lesson.case.claim(&mut used)?;
            ensure!(
                lesson.score.valid(&lesson.case),
                "invalid exploration counts"
            );
        }
        if let Some(m) = &self.proposal {
            m.check()?;
            ensure!(
                m.recipes.iter().all(|r| r.sources <= self.discovery.len()
                    && r.require.is_empty()
                    && r.exclude.is_empty()),
                "unsupported discovery"
            );
        }
        ensure!(
            (1..=REPAIR_LIMIT).contains(&self.rounds.len()),
            "missing or excessive repair rounds"
        );
        let mut current = &self.proposal;
        let mut accumulated = vec![];
        for round in &self.rounds {
            ensure!(
                round
                    .lessons
                    .iter()
                    .map(|l| &l.case)
                    .eq(self.rounds[0].lessons.iter().map(|l| &l.case)),
                "different repair cases"
            );
            let mut contexts = round.contexts.iter();
            for d in &round.lessons {
                ensure!(d.score.valid(&d.case), "bad round score");
                let s = &d.score.operations;
                let mut steps = 0;
                let mut outcomes = [0; 3];
                for _ in 0..s.plans {
                    let e = contexts
                        .next()
                        .ok_or_else(|| anyhow::anyhow!("missing plan"))?;
                    ensure!(
                        self.proposal
                            .as_ref()
                            .is_some_and(|m| e.recipe < m.recipes.len())
                            && (1..=48).contains(&e.executed)
                            && e.patterns.iter().all(|p| *p < 512),
                        "invalid execution"
                    );
                    // Recipe indices in the evidence always refer to the initial
                    // proposal, even when repair has removed a sibling.
                    let key = self.proposal.as_ref().unwrap().recipes[e.recipe].keys;
                    ensure!(
                        current
                            .as_ref()
                            .is_some_and(|m| m.recipes.iter().any(|r| r.keys == key
                                && r.require.is_subset(&e.patterns)
                                && r.exclude.is_disjoint(&e.patterns))),
                        "evidence violates the learned domain"
                    );
                    match e.outcome {
                        super::End::Completed => outcomes[0] += 1,
                        super::End::PredictionFailed => outcomes[1] += 1,
                        super::End::Stale => outcomes[2] += 1,
                        super::End::Interrupted => {}
                    }
                    steps += e.executed;
                }
                ensure!(
                    steps == s.actions && outcomes == [s.completed, s.contradicted, s.invalidated],
                    "missing exploration actions"
                );
            }
            ensure!(contexts.next().is_none(), "unaccounted diagnosis");
            accumulated.extend_from_slice(&round.contexts);
            ensure!(
                self.proposal.as_ref().map(|m| m.repair(&accumulated)) == round.revision,
                "repair cannot be reproduced"
            );
            current = &round.revision;
        }
        ensure!(*current == self.revision, "incorrect final repair");
        if let Some(m) = &self.revision {
            m.check()?
        }
        for t in &self.confirmation {
            t.case.claim(&mut used)?;
            ensure!(
                [&t.parent, &t.original, &t.revised]
                    .into_iter()
                    .all(|s| s.valid(&t.case))
                    && t.parent.operations.plans == 0
                    && t.completed_on.len() <= t.revised.operations.completed
                    && t.completed_on
                        .iter()
                        .all(|&i| self.revision.as_ref().is_some_and(|m| i < m.recipes.len())),
                "invalid confirmation"
            );
        }
        Ok(())
    }
}

/// Immutable evidence and a reversible activation flag. Deserialize only via
/// decode. A checksum is for corruption detection, not source authentication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Archive(Record);
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Storage {
    schema: String,
    digest: String,
    record: Record,
}
const LIMIT: usize = 1 << 20;
const SCHEMA: &str = "cra-math-operations-v4";
impl Archive {
    pub fn parent(&self) -> &str {
        &self.0.parent
    }
    pub fn active(&self) -> Option<&Mechanism> {
        self.0
            .revision
            .as_ref()
            .filter(|_| !self.0.revoked && self.0.approved())
    }
    pub fn revoke(&mut self) -> Result<()> {
        ensure!(self.active().is_some(), "no operation to revoke");
        self.0.revoked = true;
        Ok(())
    }
    pub fn summary(&self) -> Result<Value> {
        Ok(
            json!({"protocol":self.0.protocol,"parent":self.parent(),"proposal":self.0.proposal,"revision":self.0.revision,
            "diagnosis":self.0.rounds.iter().map(|r|json!({
              "questions":r.lessons.iter().map(|l|l.score.questions).sum::<usize>(),
              "contradictions":r.lessons.iter().map(|l|l.score.operations.contradicted).sum::<usize>(),
              "completed":r.lessons.iter().map(|l|l.score.operations.completed).sum::<usize>()})).collect::<Vec<_>>(),
            "approved":self.0.approved(),"revoked":self.0.revoked,"active":self.active(),"sha256":digest(&self.0)?,
            "wins":self.0.confirmation.iter().filter(|t|t.win()).count(),
            "regressions":self.0.confirmation.iter().filter(|t|t.harm()).count(),
            "cases":self.0.confirmation.len(),"optimizer_steps":0}),
        )
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.0.check(BTreeSet::new())?;
        let bytes = serde_json::to_vec(&Storage {
            schema: SCHEMA.into(),
            digest: digest(&self.0)?,
            record: self.0.clone(),
        })?;
        ensure!(bytes.len() <= LIMIT, "operation archive too large");
        Ok(bytes)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= LIMIT, "operation archive too large");
        let s: Storage = serde_json::from_slice(bytes)?;
        ensure!(
            s.schema == SCHEMA && digest(&s.record)? == s.digest,
            "wrong operation archive or corrupt digest"
        );
        s.record.check(BTreeSet::new())?;
        Ok(Self(s.record))
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= LIMIT as u64,
            "operation archive too large"
        );
        Self::decode(&fs::read(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        let mut file = fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
    /// Replay the built-in panels, including discovery and all failed trials.
    pub fn audit(&self, book: &Book) -> Result<()> {
        let mut rebuilt = match self.0.protocol {
            Protocol::Skew => alternate(book)?,
            Protocol::Joint => joint(book)?,
            Protocol::JointOnce => joint_once(book)?,
            Protocol::Mixed => cycle(book)?,
            Protocol::External => anyhow::bail!("replay external panels with develop"),
        };
        if self.0.revoked {
            rebuilt.revoke()?
        }
        ensure!(*self == rebuilt, "operation cycle did not reproduce");
        Ok(())
    }
}

fn observe<T: Environment>(
    task: &T,
    budget: usize,
    method: &Method,
    model: Option<&Mechanism>,
    greedy: bool,
) -> Result<(Score, Audit, Trace)> {
    let mut teacher = task.clone();
    let mut lib = Library::default();
    let (report, audit, trace) = lib.operate(&mut teacher, budget, method, model, greedy)?;
    ensure!(
        teacher.counts() == (report.probes.len(), report.proof_calls)
            && lib.symbols(0)?.len() == trace.verified.len(),
        "inconsistent contact counts"
    );
    Ok((Score::record(&report, &audit)?, audit, trace))
}

/// Each panel can come from an independent implementation of Environment.
/// Only traces from discovery and unlabelled action outcomes from diagnosis
/// enter the two synthesis passes. The final panel may only veto the result.
pub fn develop<D: Environment, R: Environment, C: Environment>(
    book: &Book,
    discovery: &[(D, usize)],
    diagnosis: &[(R, usize)],
    confirmation: &[(C, usize)],
) -> Result<Archive> {
    develop_bounded(book, discovery, diagnosis, confirmation, REPAIR_LIMIT)
}

fn develop_bounded<D: Environment, R: Environment, C: Environment>(
    book: &Book,
    discovery: &[(D, usize)],
    diagnosis: &[(R, usize)],
    confirmation: &[(C, usize)],
    limit: usize,
) -> Result<Archive> {
    let mut history = History::new(book)?;
    for (task, n) in discovery {
        history.record(&mut task.clone(), *n)?;
    }
    history.review_bound(diagnosis, confirmation, limit)
}

/// Collect live V3 lessons without retaining the examiner or replaying old
/// questions. Only evidence about public prediction changes enters infer().
pub struct History<'a> {
    book: &'a Book,
    used: BTreeSet<String>,
    source: Vec<Lesson>,
    traces: Vec<Trace>,
}
impl<'a> History<'a> {
    pub fn new(book: &'a Book) -> Result<Self> {
        book.audit()?;
        Ok(Self {
            book,
            used: book.used_components(),
            source: vec![],
            traces: vec![],
        })
    }
    /// Return the verified concepts to the caller now, even if the operation
    /// review will only run after other lessons have been completed.
    pub fn record(
        &mut self,
        teacher: &mut impl Environment,
        budget: usize,
    ) -> Result<(Library, Report)> {
        let case = Case::new(teacher, budget)?;
        let mut used = self.used.clone();
        case.claim(&mut used)?;
        let mut lib = Library::default();
        let (report, audit, trace) =
            lib.operate(teacher, budget, &self.book.current(), None, false)?;
        ensure!(
            teacher.counts() == (report.probes.len(), report.proof_calls)
                && lib.symbols(0)?.len() == trace.verified.len(),
            "inconsistent contact counts"
        );
        self.source.push(Lesson {
            case,
            score: Score::record(&report, &audit)?,
            trace: digest(&trace)?,
        });
        self.traces.push(trace);
        self.used = used;
        Ok((lib, report))
    }
    pub fn propose(&self) -> Option<Mechanism> {
        Mechanism::infer(&self.traces)
    }
    pub fn review<R: Environment, C: Environment>(
        self,
        diagnosis: &[(R, usize)],
        confirmation: &[(C, usize)],
    ) -> Result<Archive> {
        self.review_bound(diagnosis, confirmation, REPAIR_LIMIT)
    }
    fn review_bound<R: Environment, C: Environment>(
        mut self,
        diagnosis: &[(R, usize)],
        confirmation: &[(C, usize)],
        limit: usize,
    ) -> Result<Archive> {
        let proposal = self.propose();
        let book = self.book;
        let method = book.current();
        let source = self.source;
        let mut claim = |case: Case| -> Result<Case> {
            case.claim(&mut self.used)?;
            Ok(case)
        };
        let repair_cases = diagnosis
            .iter()
            .map(|(t, b)| claim(Case::new(t, *b)?))
            .collect::<Result<Vec<_>>>()?;
        let mut revision = proposal.clone();
        let mut accumulated = vec![];
        let mut rounds = vec![];
        // A blocked action can expose a different recipe on the same state.
        // Re-execute the whole system. Repeated diagnosis is charged each time
        // and never contributes additional independent discovery sources.
        for _ in 0..limit {
            let mut contexts = vec![];
            let mut lessons = vec![];
            for ((task, n), case) in diagnosis.iter().zip(&repair_cases) {
                let (score, a, trace) = observe(task, *n, &method, revision.as_ref(), false)?;
                lessons.push(Lesson {
                    case: case.clone(),
                    score,
                    trace: digest(&trace)?,
                });
                for e in a.attempts {
                    let keys = super::effects::canonical(e.keys);
                    let recipe = proposal
                        .as_ref()
                        .and_then(|m| m.recipes.iter().position(|r| r.keys == keys))
                        .ok_or_else(|| anyhow::anyhow!("unknown effect shape"))?;
                    contexts.push(Evidence {
                        recipe,
                        patterns: e.patterns,
                        executed: e.executed,
                        outcome: e.outcome,
                    });
                }
            }
            accumulated.extend_from_slice(&contexts);
            let next = proposal.as_ref().map(|m| m.repair(&accumulated));
            let unchanged = match (&revision, &next) {
                (Some(a), Some(b)) => a
                    .recipes
                    .iter()
                    .map(|r| (r.keys, &r.require, &r.exclude))
                    .eq(b.recipes.iter().map(|r| (r.keys, &r.require, &r.exclude))),
                _ => true,
            };
            revision = next;
            rounds.push(Round {
                lessons,
                contexts,
                revision: revision.clone(),
            });
            if unchanged {
                break;
            }
        }
        let mut trials = vec![];
        for (task, n) in confirmation {
            let case = claim(Case::new(task, *n)?)?;
            let parent = observe(task, *n, &method, None, false)?.0;
            let original = observe(task, *n, &method, proposal.as_ref(), false)?.0;
            let (revised, a, _) = observe(task, *n, &method, revision.as_ref(), false)?;
            let completed_on = a
                .attempts
                .iter()
                .filter(|e| e.outcome == super::End::Completed)
                .map(|e| e.recipe)
                .collect();
            trials.push(Trial {
                case,
                parent,
                original,
                revised,
                completed_on,
            });
        }
        let r = Record {
            protocol: Protocol::External,
            parent: method.fingerprint()?,
            discovery: source,
            proposal,
            rounds,
            revision,
            confirmation: trials,
            revoked: false,
        };
        r.check(book.used_components())?;
        Ok(Archive(r))
    }
}
fn mixed(seeds: std::ops::Range<u64>) -> Result<Vec<(Task, usize)>> {
    seeds
        .map(|s| Ok((Task::new("mixed", s, 68)?, 68)))
        .collect()
}
pub fn cycle(book: &Book) -> Result<Archive> {
    let mut a = develop(book, &mixed(72..80)?, &mixed(80..88)?, &mixed(88..100)?)?;
    a.0.protocol = Protocol::Mixed;
    Ok(a)
}
pub fn alternate(book: &Book) -> Result<Archive> {
    let mut a = develop(
        book,
        &worlds("skew", 32..40, 48)?,
        &worlds("skew", 40..48, 48)?,
        &worlds("skew", 48..60, 28)?,
    )?;
    a.0.protocol = Protocol::Skew;
    Ok(a)
}
fn interleaved(seeds: std::ops::Range<u64>, budget: usize) -> Result<Vec<(World, usize)>> {
    seeds
        .flat_map(|seed| ["weave", "skew"].map(|kind| (seed, kind)))
        .map(|(seed, kind)| Ok((World::new(kind, seed, budget)?, budget)))
        .collect()
}
pub fn joint_once(book: &Book) -> Result<Archive> {
    let mut a = develop_bounded(
        book,
        &interleaved(64..72, 48)?,
        &interleaved(72..80, 48)?,
        &interleaved(80..92, 28)?,
        1,
    )?;
    a.0.protocol = Protocol::JointOnce;
    Ok(a)
}
pub fn joint(book: &Book) -> Result<Archive> {
    let mut a = develop(
        book,
        &interleaved(64..72, 48)?,
        &interleaved(72..80, 48)?,
        &interleaved(92..104, 28)?,
    )?;
    a.0.protocol = Protocol::Joint;
    Ok(a)
}

pub fn run(
    book: &Book,
    archive: &Archive,
    kind: &str,
    seed: u64,
    budget: usize,
) -> Result<(Library, Value)> {
    let mut lib = Library::default();
    let (report, audit) = match kind {
        "weave" | "skew" | "trap" => {
            ensure!(budget <= 48, "oversized question budget");
            lib.experiment(&mut World::new(kind, seed, budget)?, budget, book, archive)?
        }
        _ => {
            let mut task = Task::new(kind, seed, budget)?;
            ensure!(
                budget <= task.components().len() * 48,
                "oversized question budget"
            );
            lib.experiment(&mut task, budget, book, archive)?
        }
    };
    Ok((
        lib,
        json!({"result":Score::record(&report,&audit)?,"active":archive.active().map(Mechanism::fingerprint).transpose()?,
        "journal":report,"operations":audit,"optimizer_steps":0}),
    ))
}

fn worlds(kind: &str, seeds: std::ops::Range<u64>, budget: usize) -> Result<Vec<(World, usize)>> {
    seeds
        .map(|s| Ok((World::new(kind, s, budget)?, budget)))
        .collect()
}
