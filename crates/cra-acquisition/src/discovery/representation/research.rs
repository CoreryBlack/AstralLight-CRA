//! Closed-loop study of representation failures, with the V4 controller
//! frozen. Exam metadata is kept out of the induction and execution paths.
use super::{worlds::World, *};
use serde_json::{Value, json};
const SCHEMA: &str = "cra-representation-v5";
const V3: &[u8] =
    include_bytes!("../../../../../experiments/verification/cra-math-strategy-v3/methods.json");
const V4: &[u8] =
    include_bytes!("../../../../../experiments/verification/cra-math-operations-v4/joint.json");

struct Parent {
    book: Book,
    operations: operations::Archive,
}
impl Parent {
    fn load() -> Result<Self> {
        let book = Book::decode(V3)?;
        let operations = operations::Archive::decode(V4)?;
        ensure!(
            operations.active().is_some() && operations.parent() == book.current().fingerprint()?,
            "missing V4 parent"
        );
        Ok(Self { book, operations })
    }
    fn observe(&self, t: &mut impl Environment, budget: usize) -> Result<crate::discovery::Report> {
        let (r, _) = Library::default().experiment(t, budget, &self.book, &self.operations)?;
        ensure!(
            t.counts() == (r.probes.len(), r.proof_calls),
            "unaccounted V4 feedback"
        );
        Ok(r)
    }
}
fn component(t: &impl Environment) -> Result<String> {
    single(t)?;
    let ids = t.components();
    ensure!(
        ids.len() == 1 && !ids[0].is_empty() && t.counts() == (0, 0),
        "expected fresh single-function examiner"
    );
    Ok(ids[0].clone())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prior {
    fingerprint: String,
    program: Representation,
    seen: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
enum Evidence {
    OutsideOldSpace(Box<Defect>),
    // A sequence of public readings empties one latent domain.
    IncompatibleWrites {
        slot: usize,
        observations: Vec<(u8, usize)>,
    },
}

fn contradiction(program: &Representation, sheet: &Sheet) -> Option<Evidence> {
    let mut domains = vec![(15u8, vec![]); program.slots];
    for (&x, y) in sheet {
        for (i, v) in y.iter().enumerate() {
            let (slot, ch) = program.cell(x, i);
            let (mask, observations) = &mut domains[slot];
            let next = *mask & ch.write[*v as usize];
            if next != *mask {
                observations.push((x, i));
            }
            *mask = next;
            if next == 0 {
                return Some(Evidence::IncompatibleWrites {
                    slot,
                    observations: observations.clone(),
                });
            }
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Lesson {
    component: String,
    prefix: usize,
    submissions: usize,
    // In chronological order. A defect must be verifiable on the prefix
    // alone, before the diagnostic questions it authorized.
    public_answers: Vec<(u8, u8)>,
    defect: Option<Evidence>,
}
impl Lesson {
    fn sheet(&self, prior: Option<&Prior>) -> Result<Sheet> {
        ensure!(
            self.prefix <= self.public_answers.len()
                && self.public_answers.len() <= 48
                && self.submissions <= 1,
            "invalid costs"
        );
        let mut sheet = Sheet::new();
        for &(x, y) in &self.public_answers {
            ensure!(
                public(x) && y < 64 && sheet.insert(x, digits(y)).is_none(),
                "invalid public observation"
            );
            if sheet.len() == self.prefix
                && let Some(d) = &self.defect
            {
                let valid = match (d, prior) {
                    (Evidence::OutsideOldSpace(w), None) => w.verify(&sheet),
                    (Evidence::IncompatibleWrites { .. }, Some(p)) => {
                        contradiction(&p.program, &sheet).as_ref() == Some(d)
                    }
                    _ => false,
                };
                ensure!(valid, "invalid representation defect");
            }
        }
        if self.defect.is_some() {
            ensure!(
                self.prefix > 0 && self.submissions == 0 && sheet.len() == 48,
                "invalid exploration"
            );
        } else {
            ensure!(self.prefix == sheet.len(), "unjustified extra questions");
        }
        Ok(sheet)
    }
}

pub struct History {
    parent: Parent,
    prior: Option<Prior>,
    lessons: Vec<Lesson>,
    used: BTreeSet<String>,
}
impl History {
    pub fn new() -> Result<Self> {
        Ok(Self {
            parent: Parent::load()?,
            prior: None,
            lessons: vec![],
            used: BTreeSet::new(),
        })
    }
    /// The learner can turn its own previously accepted representation
    /// into the hypothesis under examination. No future verdict is consulted.
    pub fn after(previous: &Archive) -> Result<Self> {
        let mut h = Self::new()?;
        let program = previous.active().context("need an active prior")?.clone();
        if let Some(old) = &previous.0.prior {
            h.used.extend(old.seen.iter().cloned())
        }
        h.used
            .extend(previous.0.source.iter().map(|l| l.component.clone()));
        h.used
            .extend(previous.0.checks.iter().map(|c| c.component.clone()));
        h.prior = Some(Prior {
            fingerprint: digest(&previous.0)?,
            program,
            seen: h.used.clone(),
        });
        Ok(h)
    }
    /// First run the original learner. A certified contradiction, not a
    /// timeout or low confidence, reopens the public question channel.
    pub fn record(&mut self, t: &mut impl Environment) -> Result<bool> {
        let id = component(t)?;
        ensure!(
            self.lessons.len() < 128 && !self.used.contains(&id),
            "repeated or excessive discovery"
        );
        let op = single(t)?;
        let (mut public_answers, submissions): (Vec<_>, usize) = if let Some(old) = &self.prior {
            let (r, _) = old.program.execute(t, 48)?;
            (
                r.probes.iter().map(|p| (p.x, p.observed)).collect(),
                r.submissions,
            )
        } else {
            let r = self.parent.observe(t, 48)?;
            (
                r.probes.iter().map(|p| (p.input, p.output)).collect(),
                r.proof_calls,
            )
        };
        let prefix = public_answers.len();
        let mut sheet = public_answers
            .iter()
            .map(|&(x, y)| (x, digits(y)))
            .collect::<Sheet>();
        let defect = match (submissions, &self.prior) {
            (0, Some(p)) => contradiction(&p.program, &sheet),
            (0, None) => defect::witness(&sheet).map(|w| Evidence::OutsideOldSpace(Box::new(w))),
            _ => None,
        };
        if defect.is_some() {
            // The old space is empty. Collect the remaining public coordinates
            // for cross-episode comparison, without starting a second exam.
            for x in (0..64).filter(|&x| public(x)) {
                if let std::collections::btree_map::Entry::Vacant(e) = sheet.entry(x) {
                    let y = t.ask(op, x)?;
                    ensure!(y < 64, "invalid additional observation");
                    e.insert(digits(y));
                    public_answers.push((x, y));
                }
            }
        }
        ensure!(
            t.counts() == (public_answers.len(), submissions),
            "unaccounted diagnostics"
        );
        let found = defect.is_some();
        let lesson = Lesson {
            component: id.clone(),
            prefix,
            submissions,
            public_answers,
            defect,
        };
        lesson.sheet(self.prior.as_ref())?;
        self.lessons.push(lesson);
        self.used.insert(id);
        Ok(found)
    }
    pub fn propose(&self) -> Option<Representation> {
        derive(&self.lessons, self.prior.as_ref()).ok()?.1
    }
    pub fn review<T: Environment>(mut self, panel: &[(T, usize)]) -> Result<Archive> {
        let (search, proposal) = derive(&self.lessons, self.prior.as_ref())?;
        let mut checks = vec![];
        for (task, budget) in panel {
            let id = component(task)?;
            ensure!(
                *budget <= 48 && checks.len() < 128 && self.used.insert(id.clone()),
                "invalid or reused review task"
            );
            let parent = match &self.prior {
                Some(p) => Cost::from(&trial(task, *budget, Some(&p.program))?.0),
                None => baseline(&self.parent.observe(&mut task.clone(), *budget)?),
            };
            let (r, _) = trial(task, *budget, proposal.as_ref())?;
            checks.push(Check {
                component: id,
                budget: *budget,
                parent,
                observed: Cost::from(&r),
            });
        }
        let record = Record {
            protocol: None,
            prior: self.prior,
            source: self.lessons,
            search,
            proposal,
            checks,
            revoked: false,
        };
        record.validate()?;
        Ok(Archive(record))
    }
}
fn derive(lessons: &[Lesson], prior: Option<&Prior>) -> Result<(Search, Option<Representation>)> {
    let mut observed = BTreeSet::new();
    let mut sheets = vec![];
    for l in lessons {
        let sheet = l.sheet(prior)?;
        if l.defect.is_some() {
            ensure!(
                observed.insert(digest(&sheet)?),
                "duplicate public trajectory"
            );
            sheets.push(sheet);
        }
    }
    Ok(induce::infer(&sheets.iter().collect::<Vec<_>>()))
}

fn trial(
    t: &impl Environment,
    budget: usize,
    rep: Option<&Representation>,
) -> Result<(Report, Option<Vec<u8>>)> {
    let mut teacher = t.clone();
    let out = match rep {
        Some(rep) => rep.execute(&mut teacher, budget)?,
        None => (Report::empty(single(t)?, budget), None),
    };
    ensure!(
        teacher.counts() == (out.0.probes.len(), out.0.submissions),
        "unaccounted representation feedback"
    );
    Ok(out)
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cost {
    questions: usize,
    verified: bool,
    rejected: bool,
    conflict: bool,
    challenges: usize,
    initialized: usize,
    transformed: usize,
    partial: usize,
}
impl From<&Report> for Cost {
    fn from(r: &Report) -> Self {
        Self {
            questions: r.probes.len(),
            verified: r.status == Status::Verified,
            rejected: r.status == Status::Rejected,
            conflict: r.status == Status::Conflict,
            challenges: r.challenges,
            initialized: r.initialized,
            transformed: r.nonidentity_writes,
            partial: r.partial_writes,
        }
    }
}
fn baseline(r: &crate::discovery::Report) -> Cost {
    let d = &r.decisions[0];
    Cost {
        questions: r.probes.len(),
        verified: d.status == crate::discovery::Status::Verified,
        rejected: d.status == crate::discovery::Status::Rejected,
        conflict: false,
        challenges: d.challenges,
        initialized: 0,
        transformed: 0,
        partial: 0,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    component: String,
    budget: usize,
    parent: Cost,
    observed: Cost,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    protocol: Option<String>,
    prior: Option<Prior>,
    source: Vec<Lesson>,
    search: Search,
    proposal: Option<Representation>,
    checks: Vec<Check>,
    revoked: bool,
}
impl Record {
    fn accepted(&self) -> bool {
        let Some(p) = &self.proposal else {
            return false;
        };
        self.checks.iter().all(|c| {
            c.observed.verified
                && c.observed.initialized == p.slots
                && (!c.parent.verified || c.observed.questions <= c.parent.questions)
        }) && self
            .checks
            .iter()
            .filter(|c| !c.parent.verified || c.observed.questions < c.parent.questions)
            .count()
            >= 2
            && self
                .checks
                .iter()
                .filter(|c| c.observed.transformed > 0)
                .count()
                >= 2
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.source.len() <= 128
                && self.checks.len() <= 128
                && (!self.revoked || self.accepted()),
            "bad review"
        );
        let mut used = BTreeSet::new();
        if let Some(p) = &self.prior {
            ensure!(p.program.valid(), "invalid prior program");
            used.extend(p.seen.iter());
        }
        for id in self
            .source
            .iter()
            .map(|l| &l.component)
            .chain(self.checks.iter().map(|c| &c.component))
        {
            ensure!(
                !id.is_empty() && used.insert(id),
                "function reused across stages"
            );
        }
        let (stats, proposal) = derive(&self.source, self.prior.as_ref())?;
        ensure!(
            stats == self.search
                && self.proposal == proposal
                && proposal.as_ref().is_none_or(Representation::valid),
            "cannot reproduce representation"
        );
        for c in &self.checks {
            ensure!(
                c.budget <= 48
                    && [&c.parent, &c.observed].iter().all(|r| {
                        r.questions <= c.budget
                            && r.challenges <= r.questions
                            && r.transformed <= r.initialized
                            && r.initialized <= 3 * (r.questions - r.challenges)
                            && r.partial <= 3 * r.questions - r.initialized
                            && (!r.verified && !r.rejected
                                || r.verified != r.rejected
                                    && !r.conflict
                                    && r.challenges == CHALLENGES)
                    }),
                "invalid review counts"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Archive(Record);
impl Archive {
    pub fn active(&self) -> Option<&Representation> {
        self.0
            .proposal
            .as_ref()
            .filter(|_| !self.0.revoked && self.0.accepted())
    }
    pub fn revoke(&mut self) -> Result<()> {
        ensure!(self.active().is_some(), "no active representation");
        self.0.revoked = true;
        Ok(())
    }
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.0.validate()?;
        encode(SCHEMA, &self.0)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let record: Record = decode(SCHEMA, bytes)?;
        record.validate()?;
        Ok(Self(record))
    }
    pub fn load(path: &Path) -> Result<Self> {
        Self::decode(&load(path)?)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        save(path, &self.encode()?)
    }
    pub fn audit(&self, previous: Option<&Archive>) -> Result<()> {
        let mut rebuilt = build(
            previous,
            self.0
                .protocol
                .as_ref()
                .context("replay external histories with original examiners")?,
        )?;
        if self.0.revoked {
            rebuilt.revoke()?;
        }
        ensure!(*self == rebuilt, "review does not reproduce");
        Ok(())
    }
    /// The public observation pairs behind each empty-space contradiction.
    pub fn defects(&self) -> impl Iterator<Item = &Defect> {
        self.0
            .source
            .iter()
            .filter_map(|lesson| match &lesson.defect {
                Some(Evidence::OutsideOldSpace(d)) => Some(d.as_ref()),
                _ => None,
            })
    }
    pub fn summary(&self) -> Result<Value> {
        let lessons = &self.0.source;
        let checks = &self.0.checks;
        Ok(
            json!({"protocol":self.0.protocol,"previous":self.0.prior.as_ref().map(|p|&p.fingerprint),"digest":digest(&self.0)?,"approved":self.0.accepted(),"revoked":self.0.revoked,
            "active":self.active().is_some(),"optimizer_steps":0,"search":self.0.search,"fields":self.0.proposal.as_ref().map(Representation::fields),
            "distinct_updates":self.0.proposal.as_ref().map(Representation::distinct_updates),
            "empty_space_witnesses":self.defects().count(),
            "write_conflicts":lessons.iter().filter(|l|matches!(l.defect,Some(Evidence::IncompatibleWrites{..}))).count(),
            "review_rejections":checks.iter().filter(|c|c.observed.rejected).count(),
            "lessons":lessons.len(),"prefix_questions":lessons.iter().map(|l|l.prefix).sum::<usize>(),
            "extra_questions":lessons.iter().map(|l|l.public_answers.len()-l.prefix).sum::<usize>(),
            "discovery_submissions":lessons.iter().map(|l|l.submissions).sum::<usize>(),
            "cases":checks.len(),"parent_questions":checks.iter().map(|t|t.parent.questions).sum::<usize>(),
            "parent_verified":checks.iter().filter(|c|c.parent.verified).count(),
            "questions":checks.iter().map(|c|c.observed.questions).sum::<usize>(),"verified":checks.iter().filter(|c|c.observed.verified).count()}),
        )
    }
}

fn tasks(kind: &str, seeds: std::ops::Range<u64>, budget: usize) -> Result<Vec<(World, usize)>> {
    seeds
        .map(|s| Ok((World::new(kind, s, budget)?, budget)))
        .collect()
}
pub fn cycle(kind: &str) -> Result<Archive> {
    build(None, kind)
}
pub fn build(previous: Option<&Archive>, kind: &str) -> Result<Archive> {
    let mut h = match previous {
        Some(p) => History::after(p)?,
        None => History::new()?,
    };
    let first = if previous.is_some() { 80 } else { 0 };
    for (mut t, _) in tasks(kind, first..first + 40, 48)? {
        if h.record(&mut t)? && h.propose().is_some() {
            break;
        }
    }
    let mut a = h.review(&tasks(
        kind,
        first + 40..first + 52,
        if kind == "veil" { 12 } else { 8 },
    )?)?;
    a.0.protocol = Some(kind.to_owned());
    Ok(a)
}

pub fn run(
    archive: &Archive,
    kind: &str,
    seed: u64,
    budget: usize,
    memory: &mut Memory,
) -> Result<Value> {
    let mut t = World::new(kind, seed, budget)?;
    let r = memory.acquire(&mut t, budget, archive)?;
    Ok(json!({"optimizer_steps":0,"journal":r,"chapters":memory.chapters()}))
}

mod benchmark;
pub use benchmark::fixture;

#[cfg(test)]
mod tests;
