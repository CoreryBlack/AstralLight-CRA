//! The harness owns seeds and table fingerprints. Discovery only sees
//! Oracle, and proposal synthesis receives anonymous preference pairs.
use super::{
    Book, Experience, Method, Proposal,
    book::{Outcome, Review, Trial, approve},
    digest,
    tasks::Task,
};
use crate::discovery::{Library, Oracle, Report, Status};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::cmp::Reverse;

/// Each clone must be an independent fresh examiner. Component IDs must
/// identify whole functions, invariant to symbol names. These metadata
/// are for the audit harness and never enter the decision program.
pub trait Environment: Oracle + Clone {
    fn components(&self) -> Vec<String>;
    fn counts(&self) -> (usize, usize);
    fn identity(&self) -> String;
}
impl Environment for Task {
    fn components(&self) -> Vec<String> {
        Task::components(self)
    }
    fn counts(&self) -> (usize, usize) {
        Task::counts(self)
    }
    fn identity(&self) -> String {
        Task::identity(self)
    }
}

fn observe<T: Environment>(
    method: &Method,
    mut task: T,
    budget: usize,
) -> Result<(Library, Report, Experience, Outcome)> {
    let mut lib = Library::default();
    let (log, e) = lib.study(&mut task, budget, method)?;
    ensure!(
        task.counts() == (log.probes.len(), log.proof_calls),
        "unaccounted questions or certificates"
    );
    let out = Outcome {
        verified: lib.symbols(0)?.len(),
        rejected: log
            .decisions
            .iter()
            .filter(|d| d.status == Status::Rejected)
            .count(),
        questions: log.probes.len(),
        submissions: log.proof_calls,
        views: log.evaluated_views,
        partitions: log.partition_visits,
        scored: log.scored_questions,
        overrides: e.overridden,
        transcript: e.transcript_sha256.clone(),
        truncated: log.search_truncated,
    };
    Ok((lib, log, e, out))
}

pub fn apply(book: &Book, family: &str, seed: u64, budget: usize) -> Result<(Library, Value)> {
    let method = book.current();
    let task = Task::new(family, seed, budget)?;
    ensure!(
        budget <= task.components().len() * 48,
        "oversized question budget"
    );
    let (lib, log, e, out) = observe(&method, task, budget)?;
    Ok((
        lib,
        json!({"method":method,"method_sha256":e.method_sha256,"priority_enabled":method.applies(log.decisions.len(),budget),"optimizer_steps":0,
        "comparisons":e.comparisons(),"result":out,"journal":log}),
    ))
}

/// Run a frozen strategy against the original V2 worlds. The only
/// persisted change is the newly verified chapter in concept memory.
pub fn study_prior(
    book: &Book,
    memory: &mut Library,
    kind: &str,
    seed: u64,
    budget: usize,
) -> Result<Value> {
    let mut teacher = crate::discovery::bench::Bench::new(kind, seed, budget)?;
    let n = teacher.symbols().len();
    ensure!(budget <= 48 * n, "oversized question budget");
    let method = book.current();
    let (log, history) = memory.study(&mut teacher, budget, &method)?;
    ensure!(
        teacher.counts() == (log.probes.len(), log.proof_calls),
        "feedback mismatch"
    );
    Ok(
        json!({"journal":log,"method_sha256":method.fingerprint()?,"priority_enabled":method.applies(n,budget),
        "overrides":history.overridden,"optimizer_steps":0,"memory_sha256":memory.fingerprint()?}),
    )
}

#[derive(Default, Serialize, Debug)]
struct Totals {
    tasks: usize,
    available: usize,
    verified: usize,
    rejected: usize,
    submissions: usize,
    questions: usize,
    views: usize,
    partitions: usize,
    scored: usize,
    overrides: usize,
}
impl Totals {
    fn add(&mut self, n: usize, r: &Outcome) {
        self.tasks += 1;
        self.available += n;
        self.verified += r.verified;
        self.rejected += r.rejected;
        self.submissions += r.submissions;
        self.questions += r.questions;
        self.views += r.views;
        self.partitions += r.partitions;
        self.scored += r.scored;
        self.overrides += r.overrides;
    }
}

type Cases = Vec<(Task, usize)>;

fn panel(start: u64, count: u64) -> Result<Cases> {
    let mut tasks = vec![];
    for seed in start..start + count {
        for (family, budget) in [("mixed", 28), ("shift", 30), ("single", 24)] {
            tasks.push((Task::new(family, seed, budget)?, budget));
        }
    }
    Ok(tasks)
}

fn compare<T: Environment>(
    parent: &Method,
    candidate: &Method,
    cases: &[(T, usize)],
) -> Result<Vec<Trial>> {
    cases
        .iter()
        .map(|(task, budget)| {
            let before = observe(parent, task.clone(), *budget)?.3;
            let after = observe(candidate, task.clone(), *budget)?.3;
            Ok(Trial {
                environment: task.identity(),
                components: task.components(),
                budget: *budget,
                parent: before,
                proposed: after,
            })
        })
        .collect()
}

fn summarize(trials: &[Trial]) -> Value {
    let mut before = Totals::default();
    let mut after = Totals::default();
    let mut regressions = 0;
    for t in trials {
        before.add(t.components.len(), &t.parent);
        after.add(t.components.len(), &t.proposed);
        regressions += usize::from(t.regression());
    }
    json!({"before":before,"after":after,"regressions":regressions,"accepted":approve(trials)})
}

fn judge<T: Environment>(
    book: &mut Book,
    source: String,
    history: &[Experience],
    proposal: Proposal,
    cases: &[(T, usize)],
    discovery_components: Vec<String>,
) -> Result<(Value, Vec<Trial>)> {
    let parent = book.current();
    let validation = compare(&parent, &proposal.method, cases)?;
    let accepted = approve(&validation);
    let review = Review {
        calibration: vec![],
        new_history: history[book.experiences().len()..].to_vec(),
        discovery_components,
        source,
        parent: parent.fingerprint()?,
        episodes: history.len(),
        contrasts: std::array::from_fn(|i| history.iter().map(|e| e.comparisons()[i]).sum()),
        experience_sha256: digest(&history)?,
        proposal,
        validation: validation.clone(),
        accepted,
    };
    let record = json!({"origin":review.source,"parent":review.parent,"method_sha256":review.proposal.method.fingerprint()?,
        "proposal":review.proposal,"experience_sha256":review.experience_sha256,
        "comparisons":review.contrasts,"validation":summarize(&validation)});
    book.review(review)?;
    Ok((record, validation))
}

/// Diagnose a rejected method on retired cases only. Disable clauses,
/// retaining the strongest repair. The fresh gate is never queried here.
fn repair<T: Environment>(
    original: &Proposal,
    cases: &[(T, usize)],
    trials: &[Trial],
    history: &[Experience],
) -> Result<(Option<Proposal>, Value)> {
    let mut best = None;
    let mut spent = Totals::default();
    let mut tested = vec![];
    for variant in original.deletions(history) {
        let mut score = Totals::default();
        let mut losses = 0;
        for ((task, budget), old) in cases.iter().zip(trials) {
            let out = observe(&variant.method, task.clone(), *budget)?.3;
            spent.add(old.components.len(), &out);
            score.add(old.components.len(), &out);
            if out.verified < old.parent.verified
                || out.rejected > old.parent.rejected
                || out.truncated
            {
                losses += 1
            }
        }
        let key = (
            Reverse(losses),
            score.verified,
            Reverse(score.rejected),
            Reverse(score.questions),
        );
        tested.push(json!({"sha256":variant.method.fingerprint()?,"regressions":losses,"verified":score.verified,"questions":score.questions}));
        if best.as_ref().is_none_or(|(old, _)| key > *old) {
            best = Some((key, variant));
        }
    }
    Ok((best.map(|(_, v)| v), json!({"edits":tested,"spent":spent})))
}

pub fn cycle(book: &mut Book) -> Result<Value> {
    if book.cycles() == 2 {
        return specialize(book);
    }
    let start = book.cycles() as u64 * 12;
    ensure!(
        start + 12 <= 24,
        "reserved final cases cannot be reused for discovery"
    );
    let mut development = vec![];
    for seed in start..start + 4 {
        for (family, budget) in [("mixed", 112), ("shift", 96), ("single", 48)] {
            development.push((Task::new(family, seed, budget)?, budget));
        }
    }
    let mut value = revise(
        book,
        &development,
        &panel(start + 4, 4)?,
        &panel(start + 8, 4)?,
    )?;
    value["discovery_start"] = json!(start);
    Ok(value)
}

/// Generic version of the discovery / rejection / repair cycle. All
/// comparisons use live rollouts. The third panel is only used to validate
/// the selected edit. Histories and methods are committed together.
pub fn revise<T: Environment>(
    book: &mut Book,
    development: &[(T, usize)],
    first: &[(T, usize)],
    fresh: &[(T, usize)],
) -> Result<Value> {
    let mut seen = book.used_components();
    let mut history = book.experiences();
    ensure!(
        history.len() + development.len() <= 128,
        "too many histories"
    );
    for cases in [development, first, fresh] {
        ensure!(
            (2..=64).contains(&cases.len()),
            "insufficient or oversized panel"
        );
        for (task, limit) in cases {
            let ids = task.components();
            ensure!(
                (1..=16).contains(&ids.len())
                    && ids.len() == task.symbols().len()
                    && task.counts() == (0, 0)
                    && *limit <= 48 * ids.len()
                    && ids.into_iter().all(|id| !id.is_empty() && seen.insert(id)),
                "invalid or overlapping task panels"
            );
        }
    }
    let parent = book.current();
    let mut discovery_components = vec![];
    let mut discovery = Totals::default();
    for (task, budget) in development {
        discovery_components.extend(task.components());
        let (_, _, e, out) = observe(&parent, task.clone(), *budget)?;
        discovery.add(task.symbols().len(), &out);
        history.push(e);
    }
    let candidate = parent.propose(&history)?;
    let mut next = book.clone();
    let (initial, trials) = judge(
        &mut next,
        "experience".into(),
        &history,
        candidate.clone(),
        first,
        discovery_components,
    )?;
    let mut reconstruction = Value::Null;
    let mut edited = Value::Null;
    if !approve(&trials) {
        let (patch, cost) = repair(&candidate, first, &trials, &history)?;
        reconstruction = cost;
        if let Some(p) = patch {
            edited = judge(
                &mut next,
                candidate.method.fingerprint()?,
                &history,
                p,
                fresh,
                vec![],
            )?
            .0;
        }
    }
    let restored = Book::decode(&next.encode()?)?;
    let active = restored.current();
    let result = json!({"discovery":discovery,"initial":initial,
        "diagnosis":reconstruction,"revision":edited,"active":active,"method_sha256":active.fingerprint()?,"optimizer_steps":0});
    *book = restored;
    Ok(result)
}

pub fn fixture() -> Result<Value> {
    let mut book = Book::default();
    let first = cycle(&mut book)?;
    let mut book = Book::decode(&book.encode()?)?;
    let predecessor = book.current();
    let second = cycle(&mut book)?;
    let mut book = Book::decode(&book.encode()?)?;
    let frozen = book.current();
    let mut mirror = book.experiences();
    for e in &mut mirror {
        for p in e.focus.iter_mut().chain(&mut e.probe) {
            std::mem::swap(&mut p.better, &mut p.other);
        }
    }
    let reversed = predecessor.propose(&mirror)?.method;
    let methods = [
        ("v2", Method::default()),
        ("ready_first", Method::ready_first_control()),
        ("previous", predecessor),
        ("frozen", frozen.clone()),
        ("focus_only", frozen.without_probe()),
        ("probe_only", frozen.without_focus()),
        ("reversed_history", reversed),
    ];
    let held = panel(36, 12)?;
    let mut controls = serde_json::Map::new();
    for (name, method) in &methods {
        controls.insert(name.to_string(), measure(method, &held)?);
    }
    let mut stress = serde_json::Map::new();
    for (family, budget) in [("mixed", 72), ("shift", 64), ("exception", 28)] {
        let cases = (36..48)
            .map(|seed| Ok((Task::new(family, seed, budget)?, budget)))
            .collect::<Result<Cases>>()?;
        let mut out = serde_json::Map::new();
        for (name, method) in &methods[..4] {
            out.insert(name.to_string(), measure(method, &cases)?);
        }
        stress.insert(family.into(), json!({"budget":budget,"methods":out}));
    }
    let mut rollback = book.clone();
    rollback.rollback()?;
    let restored = Book::decode(&rollback.encode()?)?.current();
    ensure!(
        restored == methods[2].1 && measure(&restored, &held)? == controls["previous"],
        "failure to restore decisions"
    );
    ensure!(book.current() == frozen, "test modified strategy");
    let third = cycle(&mut book)?;
    let loaded = Book::decode(&book.encode()?)?;
    loaded.audit()?;
    let final_method = loaded.current();
    let mut followup = serde_json::Map::new();
    for (family, budget) in [
        ("mixed", 28),
        ("mixed", 68),
        ("mixed", 72),
        ("mixed", 84),
        ("shift", 30),
        ("shift", 64),
        ("single", 24),
    ] {
        let cases = (60..72)
            .map(|seed| Ok((Task::new(family, seed, budget)?, budget)))
            .collect::<Result<Cases>>()?;
        let mut out = serde_json::Map::new();
        for (name, m) in [
            ("v2", &methods[0].1),
            ("ready_first", &methods[1].1),
            ("before_scope", &frozen),
            ("final", &final_method),
        ] {
            out.insert(name.into(), measure(m, &cases)?);
        }
        followup.insert(format!("{family}_{budget}"), Value::Object(out));
    }
    ensure!(
        loaded.current() == final_method,
        "audit modified scoped method"
    );
    Ok(
        json!({"optimizer_steps":0,"cycles":[first,second,third],"frozen_sha256":frozen.fingerprint()?,
        "final_sha256":final_method.fingerprint()?,"final_panel":{"seeds":"60..=71","cases":followup},
        "rollback_reproduced":true,"holdout":{"seeds":"36..=47","methods":controls},"stress":stress}),
    )
}

fn measure(method: &Method, cases: &Cases) -> Result<Value> {
    let mut totals = Totals::default();
    let mut per_size = std::collections::BTreeMap::<usize, Totals>::new();
    let mut verified = vec![];
    let mut transcripts = vec![];
    for (task, budget) in cases {
        let n = task.components().len();
        let out = observe(method, task.clone(), *budget)?.3;
        totals.add(n, &out);
        per_size.entry(n).or_default().add(n, &out);
        verified.push(out.verified);
        transcripts.push(out.transcript);
    }
    Ok(
        json!({"method_sha256":method.fingerprint()?,"totals":totals,"by_symbol_count":per_size,
        "verified_by_case":verified,"transcripts_sha256":digest(&transcripts)?}),
    )
}

/// A fresh question: under which resource conditions does the method help?
/// Inputs are observed paired outcomes, never a task name or a future answer.
pub(super) fn boundary(trials: &[Trial]) -> Option<super::program::Scope> {
    let mut best = None;
    for (t, per_symbol) in trials.iter().flat_map(|t| [(t, true), (t, false)]) {
        let cut = if per_symbol {
            t.budget / t.components.len()
        } else {
            t.budget
        };
        if cut == 0 {
            continue;
        }
        for at_least in [false, true] {
            let rule = super::program::Scope {
                cut,
                per_symbol,
                at_least,
            };
            let mut enabled = 0usize;
            let mut correct = 0;
            let mut wrong = 0;
            let mut asked = 0;
            for pair in trials {
                let use_method = rule.matches(pair.components.len(), pair.budget);
                enabled += usize::from(use_method);
                let r = if use_method {
                    &pair.proposed
                } else {
                    &pair.parent
                };
                correct += r.verified;
                wrong += r.rejected;
                asked += r.questions;
            }
            if enabled < 2 || enabled + 2 > trials.len() {
                continue;
            }
            let key = (correct, Reverse(wrong), Reverse(asked));
            if best.as_ref().is_none_or(|(v, _)| key > *v) {
                best = Some((key, rule));
            }
        }
    }
    best.map(|(_, s)| s)
}

fn variable_budget(start: u64) -> Result<Cases> {
    let mut out = vec![];
    for (i, ratio) in [6, 10, 14, 18, 22, 26].into_iter().enumerate() {
        for (family, n) in [("mixed", 4), ("shift", 3), ("single", 1)] {
            let b = ratio * n;
            out.push((Task::new(family, start + i as u64, b)?, b));
        }
    }
    Ok(out)
}

fn specialize(book: &mut Book) -> Result<Value> {
    let base = book.current();
    ensure!(
        base != Method::default() && base.scope.is_none(),
        "no unscoped strategy to assess"
    );
    let mut discovery = variable_budget(24)?;
    discovery.extend(variable_budget(30)?);
    let calibration = compare(&Method::default(), &base, &discovery)?;
    let mut method = base.clone();
    method.scope = boundary(&calibration);
    ensure!(method.scope.is_some(), "no supported scope boundary");
    let mut gate = variable_budget(48)?;
    gate.extend(variable_budget(54)?);
    let validation = compare(&base, &method, &gate)?;
    let accepted = approve(&validation);
    let history = book.experiences();
    let outcome = json!({"discovery_start":24,"scope":method.scope,"calibration":summarize(&calibration),
        "validation":summarize(&validation),"optimizer_steps":0});
    let mut draft = book.clone();
    draft.review(Review {
        calibration,
        new_history: vec![],
        discovery_components: vec![],
        source: "scope".into(),
        parent: base.fingerprint()?,
        episodes: history.len(),
        contrasts: std::array::from_fn(|i| history.iter().map(|e| e.comparisons()[i]).sum()),
        experience_sha256: digest(&history)?,
        proposal: Proposal {
            method,
            focus: vec![],
            probe: vec![],
        },
        validation,
        accepted,
    })?;
    *book = Book::decode(&draft.encode()?)?;
    Ok(
        json!({"scope_review":outcome,"active":book.current(),"method_sha256":book.current().fingerprint()?,"optimizer_steps":0}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_repeated_functions_even_with_a_different_panel_budget() -> Result<()> {
        let mut book = Book::default();
        let mut review = panel(4, 1)?;
        let development = panel(0, 1)?;
        review[1] = (development[1].0.clone(), 24);
        let original = book.encode()?;
        assert!(revise(&mut book, &development, &review, &panel(8, 1)?).is_err());
        assert_eq!(book.encode()?, original);
        Ok(())
    }
    #[test]
    fn a_duplicate_episode_does_not_supply_independent_support() -> Result<()> {
        let method = Method::default();
        let (_, _, experience, _) = observe(&method, Task::new("mixed", 2, 112)?, 112)?;
        assert!(experience.comparisons()[0] > 0);
        assert_eq!(
            method.propose(&[experience.clone(), experience])?.method,
            method
        );
        Ok(())
    }
}
