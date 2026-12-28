//! Strategy memory is separate from domain knowledge. Replaying the audit
//! trail reconstructs the live version. Rejected proposals never go live.
use super::{Experience, Method, Proposal, digest};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, fs, io::Write, path::Path};

const MAX_BYTES: usize = 1 << 20;
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    pub verified: usize,
    pub rejected: usize,
    pub questions: usize,
    pub submissions: usize,
    pub views: usize,
    pub partitions: usize,
    pub scored: usize,
    pub overrides: usize,
    pub transcript: String,
    pub truncated: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trial {
    pub environment: String,
    pub components: Vec<String>,
    pub budget: usize,
    pub parent: Outcome,
    pub proposed: Outcome,
}

impl Trial {
    fn valid(&self) -> bool {
        let count = self.components.len();
        (1..=16).contains(&count)
            && self.budget <= 48 * count
            && [&self.parent, &self.proposed].into_iter().all(|r| {
                r.questions <= self.budget
                    && r.submissions <= count
                    && r.verified <= count
                    && r.rejected <= count
                    && r.verified + r.rejected == r.submissions
                    && r.overrides <= r.questions
            })
    }
    pub fn regression(&self) -> bool {
        self.proposed.verified < self.parent.verified
            || self.proposed.rejected > self.parent.rejected
            || self.proposed.truncated
    }
}

pub(super) fn approve(trials: &[Trial]) -> bool {
    if trials.len() < 2 || trials.iter().any(Trial::regression) {
        return false;
    }
    let mut wins = 0;
    let mut lossless_savings = 0i64;
    for t in trials {
        wins += usize::from(t.proposed.verified > t.parent.verified);
        lossless_savings += t.parent.questions as i64 - t.proposed.questions as i64;
    }
    wins >= 2
        || (wins == 0
            && lossless_savings > 0
            && trials
                .iter()
                .all(|t| t.proposed.questions <= t.parent.questions))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Review {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub calibration: Vec<Trial>,
    pub new_history: Vec<Experience>,
    pub discovery_components: Vec<String>,
    pub parent: String,
    pub source: String,
    pub episodes: usize,
    pub contrasts: [usize; 2],
    pub experience_sha256: String,
    pub proposal: Proposal,
    pub validation: Vec<Trial>,
    pub accepted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Event {
    Reviewed(Box<Review>),
    Rollback { from: String, to: String },
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct Book {
    events: Vec<Event>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Storage {
    schema: String,
    digest: String,
    events: Vec<Event>,
}

impl Book {
    /// Re-derive every experience-based proposal, including rejected ones.
    /// This verifies derivation from the supplied comparisons, not provenance.
    pub fn audit(&self) -> Result<()> {
        self.check()?;
        let mut history = vec![];
        let mut stack = vec![Method::default()];
        for event in &self.events {
            match event {
                Event::Reviewed(r) => {
                    history.extend_from_slice(&r.new_history);
                    if r.source == "experience" {
                        ensure!(
                            stack.last().unwrap().propose(&history)? == r.proposal,
                            "proposal not reproduced from history"
                        );
                    }
                    if r.accepted {
                        stack.push(r.proposal.method.clone());
                    }
                }
                Event::Rollback { .. } => {
                    stack.pop();
                }
            }
        }
        Ok(())
    }
    pub(crate) fn used_components(&self) -> BTreeSet<String> {
        let mut result = BTreeSet::new();
        for event in &self.events {
            if let Event::Reviewed(r) = event {
                result.extend(r.discovery_components.iter().cloned());
                for trial in r.calibration.iter().chain(&r.validation) {
                    result.extend(trial.components.iter().cloned());
                }
            }
        }
        result
    }
    pub fn cycles(&self) -> usize {
        self.events
            .iter()
            .filter(
                |e| matches!(e,Event::Reviewed(r) if r.source=="experience" || r.source=="scope"),
            )
            .count()
    }
    pub(super) fn experiences(&self) -> Vec<Experience> {
        self.events
            .iter()
            .filter_map(|e| match e {
                Event::Reviewed(r) => Some(r.new_history.as_slice()),
                _ => None,
            })
            .flatten()
            .cloned()
            .collect()
    }
    pub fn reviews(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, Event::Reviewed(_)))
            .count()
    }
    pub fn current(&self) -> Method {
        self.lineage().pop().unwrap_or_default()
    }
    fn lineage(&self) -> Vec<Method> {
        let mut stack = vec![Method::default()];
        for e in &self.events {
            match e {
                Event::Reviewed(r) if r.accepted => stack.push(r.proposal.method.clone()),
                Event::Rollback { .. } => {
                    stack.pop();
                }
                _ => (),
            }
        }
        stack
    }
    pub fn rollback(&mut self) -> Result<()> {
        let mut stack = self.lineage();
        ensure!(stack.len() > 1, "no accepted strategy to roll back");
        let from = stack.pop().unwrap().fingerprint()?;
        let to = stack.last().unwrap().fingerprint()?;
        self.events.push(Event::Rollback { from, to });
        Ok(())
    }
    pub(super) fn review(&mut self, r: Review) -> Result<()> {
        let mut draft = self.clone();
        draft.events.push(Event::Reviewed(Box::new(r)));
        draft.check()?;
        *self = draft;
        Ok(())
    }
    fn check(&self) -> Result<()> {
        ensure!(self.events.len() <= 64, "too many strategy events");
        let mut seen = BTreeSet::new();
        let mut history = vec![];
        let mut failed: Option<&Proposal> = None;
        let mut stack = vec![Method::default().fingerprint()?];
        for event in &self.events {
            match event {
                Event::Reviewed(r) => {
                    r.proposal.method.validate()?;
                    ensure!(
                        r.calibration.is_empty() == (r.source != "scope"),
                        "incorrect scope evidence"
                    );
                    if r.source == "experience" {
                        ensure!(
                            r.new_history.len() >= 2
                                && !r.discovery_components.is_empty()
                                && r.discovery_components.iter().all(|c| seen.insert(c)),
                            "repeated discovery task"
                        );
                        for e in &r.new_history {
                            ensure!(
                                e.method_sha256 == r.parent
                                    && e.decisions <= 768
                                    && e.focus.len() <= e.decisions
                                    && e.probe.len() <= e.decisions
                                    && e.overridden <= e.decisions,
                                "invalid learning history"
                            );
                        }
                        history.extend_from_slice(&r.new_history);
                    } else if r.source == "scope" {
                        let mut unguarded = r.proposal.method.clone();
                        let scope = unguarded.scope.take();
                        ensure!(
                            r.new_history.is_empty()
                                && r.discovery_components.is_empty()
                                && unguarded.fingerprint()? == r.parent
                                && r.calibration
                                    .iter()
                                    .all(|t| t.valid()
                                        && t.components.iter().all(|c| seen.insert(c)))
                                && scope == super::experiment::boundary(&r.calibration)
                                && scope.is_some(),
                            "invalid scope history"
                        );
                    } else {
                        let previous = failed.context("no failed proposal to revise")?;
                        ensure!(
                            r.new_history.is_empty()
                                && r.discovery_components.is_empty()
                                && r.source == previous.method.fingerprint()?
                                && previous.deletions(&history).contains(&r.proposal),
                            "unlinked revision"
                        );
                    }
                    ensure!(
                        history.len() <= 128
                            && r.episodes == history.len()
                            && r.experience_sha256 == digest(&history)?
                            && r.contrasts
                                == std::array::from_fn(|i| history
                                    .iter()
                                    .map(|e| e.comparisons()[i])
                                    .sum::<usize>()),
                        "incorrect history summary"
                    );
                    failed = (!r.accepted && r.source == "experience").then_some(&r.proposal);
                    ensure!(
                        r.parent == *stack.last().unwrap()
                            && r.episodes >= 2
                            && (2..=64).contains(&r.validation.len()),
                        "unbound strategy review"
                    );
                    for t in &r.validation {
                        ensure!(
                            t.valid() && t.components.iter().all(|c| seen.insert(c)),
                            "invalid or reused validation task"
                        );
                    }
                    ensure!(
                        r.accepted == approve(&r.validation),
                        "invalid strategy verdict"
                    );
                    if r.accepted {
                        let next = r.proposal.method.fingerprint()?;
                        ensure!(next != r.parent, "unchanged strategy");
                        stack.push(next);
                    }
                }
                Event::Rollback { from, to } => {
                    failed = None;
                    ensure!(
                        stack.len() > 1
                            && stack.pop().as_ref() == Some(from)
                            && stack.last() == Some(to),
                        "invalid strategy rollback"
                    );
                }
            }
        }
        Ok(())
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.check()?;
        let bytes = serde_json::to_vec(&Storage {
            schema: "cra-inquiry-methods-v3".into(),
            digest: digest(self)?,
            events: self.events.clone(),
        })?;
        ensure!(bytes.len() <= MAX_BYTES, "strategy book too large");
        Ok(bytes)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() <= MAX_BYTES, "strategy book too large");
        let file: Storage = serde_json::from_slice(bytes)?;
        let book = Self {
            events: file.events,
        };
        ensure!(
            file.schema == "cra-inquiry-methods-v3" && file.digest == digest(&book)?,
            "incompatible or damaged strategy file"
        );
        book.check()?;
        Ok(book)
    }
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() <= MAX_BYTES as u64,
            "strategy book too large"
        );
        Self::decode(&fs::read(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.encode()?;
        let mut file = fs::File::create_new(path).context("choose a new strategy file")?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }
}
