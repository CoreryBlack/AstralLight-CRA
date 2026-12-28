//! Reproducible controls. Only this runner chooses a world and grades paths.
use super::{Library, Oracle, Policy, Report, Status, bench::Bench, public, space::Space};
use crate::{Executor, SNAPSHOT};
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn run(
    memory: &mut Library,
    kind: &str,
    seed: u64,
    budget: usize,
    policy: Policy,
) -> Result<Report> {
    ensure!(budget <= 144, "fixture budget must be <= 144");
    let mut bench = Bench::new(kind, seed, budget)?;
    let log = memory.discover(&mut bench, budget, policy)?;
    ensure!(
        bench.counts() == (log.probes.len(), log.proof_calls),
        "feedback count mismatch"
    );
    Ok(log)
}

#[derive(Default, Serialize)]
struct Grade {
    total: usize,
    answered: usize,
    correct: usize,
    entire_trace: usize,
}
fn grade(
    memory: &Library,
    chapter: usize,
    teacher: &Bench,
    reader: Option<&Executor>,
) -> Result<Value> {
    let symbols = teacher.symbols();
    let mut result = std::collections::BTreeMap::new();
    let mut digest = Sha256::new();
    for len in [1u32, 2, 3, 8] {
        let mut grade = Grade::default();
        for mut index in 0..if len == 8 {
            symbols.len()
        } else {
            symbols.len().pow(len)
        } {
            let mut path = vec![];
            for _ in 0..len {
                path.push(symbols[index % symbols.len()]);
                if len == 8 {
                    index += 1
                } else {
                    index /= symbols.len()
                }
            }
            for x in (0..64).filter(|&x| !public(x)) {
                let mut expected = x;
                let mut guess = Some(x);
                let mut trace = true;
                for &op in &path {
                    expected = teacher.answer(expected, &[op])?;
                    if let Some(y) = guess {
                        guess = memory.infer(chapter, y, &[op], reader)?;
                    }
                    trace &= guess == Some(expected);
                }
                digest.update([len as u8, x, expected]);
                digest.update(&path);
                grade.total += 1;
                grade.answered += usize::from(guess.is_some());
                grade.correct += usize::from(guess == Some(expected));
                grade.entire_trace += usize::from(trace);
            }
        }
        result.insert(len, grade);
    }
    Ok(json!({"lengths":result,"panel_sha256":format!("{:x}",digest.finalize())}))
}

pub fn score(memory: &Library, chapter: usize, kind: &str, seed: u64) -> Result<Value> {
    let teacher = Bench::new(kind, seed, 0)?;
    Ok(
        json!({"chapter":chapter,"symbols":teacher.symbols(),"memory_sha256":memory.fingerprint()?,
        "reader_sha256":SNAPSHOT,
        "symbolic":grade(memory,chapter,&teacher,None)?,
        "factored":grade(memory,chapter,&teacher,Some(&Executor::frozen()?))?}),
    )
}

fn summary(memory: &Library, log: &Report) -> Result<Value> {
    let total = |f: fn(&super::Decision) -> usize| log.decisions.iter().map(f).sum::<usize>();
    let mut digest = Sha256::new();
    for p in &log.probes {
        digest.update([p.op, p.input, p.output]);
    }
    Ok(json!({
        "questions":log.probes.len(),"proofs":log.proof_calls,
        "verified":memory.symbols(log.chapter)?.len(),
        "statuses":log.decisions.iter().map(|d|(d.op,d.status)).collect::<Vec<_>>(),
        "new":total(|d|d.new_concepts),"reuse":total(|d|d.reused_outputs),
        "nested":total(|d|d.nested_outputs),
        "leading_reuse_conflicts":log.probes.iter().filter(|p|p.conflicts.iter().any(|c|c.leading && c.uses_invention)).count(),
        "failed_challenges":log.probes.iter().filter(|p|p.challenge && p.conflicts.iter().any(|c|c.leading)).count(),
        "views":log.evaluated_views,"scored":log.scored_questions,"views_truncated":log.search_truncated,
        "partition_visits":log.partition_visits,"sampled_fronts":log.sampled_fronts,
        "latent":total(|d|d.latent_outputs),
        "transcript_sha256":format!("{:x}",digest.finalize()),"memory_sha256":memory.fingerprint()?
    }))
}

pub fn fixture() -> Result<Value> {
    let seed = 17;
    let mut source = Library::default();
    let first = run(&mut source, "source", seed, 144, Policy::Active)?;
    let mut cases = serde_json::Map::new();
    cases.insert("source".into(), summary(&source, &first)?);
    for (kind, name, policy) in [
        ("transfer", "transfer", Policy::Active),
        ("transfer", "raw_transfer", Policy::Raw),
        ("shift", "shift", Policy::Active),
        ("nested", "nested", Policy::Active),
        ("nested", "raw_nested", Policy::Raw),
        ("hidden", "hidden", Policy::Active),
        ("triple", "triple", Policy::Active),
    ] {
        let mut lib = Library::decode(&source.encode()?)?;
        let log = run(&mut lib, kind, seed, 144, policy)?;
        let mut case = summary(&lib, &log)?;
        if name == "nested" {
            let cold = Library::decode(&lib.encode()?)?;
            case["after_reload"] = score(&cold, 1, kind, seed)?;
            case["retention"] = score(&cold, 0, "source", seed)?;
        }
        cases.insert(name.into(), case);
    }
    for i in [17, 29] {
        let mut memory = Library::default();
        let log = run(&mut memory, "isolated", i, 48, Policy::Active)?;
        let mut case = summary(&memory, &log)?;
        case["detail"] = json!(log.decisions);
        case["after_reload"] = score(&Library::decode(&memory.encode()?)?, 0, "isolated", i)?;
        cases.insert(format!("isolated_{i}"), case);
    }
    Ok(
        json!({"seed":seed,"budget":144,"isolated_budget":48,"optimizer_steps":0,"cases":cases,
        "paired":paired()?}),
    )
}

#[derive(Default, Serialize)]
struct Arm {
    runs: usize,
    questions: usize,
    proofs: usize,
    verified: usize,
    rejected: usize,
    indistinguishable: usize,
    no_consistent_view: usize,
    insufficient_challenges: usize,
    budget_exhausted: usize,
    episodes_complete: usize,
    latent_outputs: usize,
    verified_inconsistent_with_raw_replay: usize,
    evaluated_views: usize,
    scored_questions: usize,
    partition_visits: usize,
    sampled_fronts: usize,
    view_truncations: usize,
    complete_seeds: Vec<u64>,
}

impl Arm {
    fn record(&mut self, seed: u64, log: &Report) {
        self.runs += 1;
        self.questions += log.probes.len();
        self.proofs += log.proof_calls;
        self.evaluated_views += log.evaluated_views;
        self.scored_questions += log.scored_questions;
        self.partition_visits += log.partition_visits;
        self.sampled_fronts += log.sampled_fronts;
        self.view_truncations += usize::from(log.search_truncated);
        if log.decisions.iter().all(|d| d.status == Status::Verified) {
            self.episodes_complete += 1;
            self.complete_seeds.push(seed);
        }
        let raw = Space::build(&Library::default(), Policy::Raw);
        for d in &log.decisions {
            self.latent_outputs += d.latent_outputs;
            match d.status {
                Status::Verified => {
                    self.verified += 1;
                    // Replay exactly the same public labels, with no further
                    // contact. Does any raw projection still explain them?
                    let samples = log
                        .probes
                        .iter()
                        .filter(|p| p.op == d.op)
                        .map(|p| (p.input, crate::language::digits(p.output)))
                        .collect();
                    self.verified_inconsistent_with_raw_replay +=
                        usize::from((0..3).any(|axis| raw.fit(&samples, axis).top == 0));
                }
                Status::Budget => self.budget_exhausted += 1,
                Status::Rejected => self.rejected += 1,
                Status::Indistinguishable => self.indistinguishable += 1,
                Status::NoConsistentView => self.no_consistent_view += 1,
                Status::InsufficientChallenges => self.insufficient_challenges += 1,
            }
        }
    }
}

/// Freeze the starting representation and give both controls exactly the
/// active arm's samples. No new questions, checks or within-episode memory.
fn replay(prior: &Library, log: &Report, policy: Policy, exam: &Bench) -> Result<usize> {
    let space = Space::build(prior, policy);
    let mut correct = 0;
    for op in exam.symbols() {
        let data = log
            .probes
            .iter()
            .filter(|p| p.op == op)
            .map(|p| (p.input, crate::language::digits(p.output)))
            .collect();
        let front: [_; 3] = std::array::from_fn(|i| space.fit(&data, i));
        if !front.iter().all(|f| f.settled()) {
            continue;
        }
        let mut ok = true;
        for x in 0..64 {
            let claim = crate::language::pack(std::array::from_fn(|i| {
                front[i].fits[0].predict(x).expect("settled")
            }));
            ok &= claim == exam.answer(x, &[op])?;
        }
        correct += usize::from(ok);
    }
    Ok(correct)
}

fn paired() -> Result<Value> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut results: BTreeMap<&str, Arm> = BTreeMap::new();
    let mut isolated_targets = BTreeSet::<[u8; 64]>::new();
    let mut matched = BTreeMap::<&str, usize>::new();
    for seed in 0..32 {
        let mut source = Library::default();
        let first = run(&mut source, "source", seed, 144, Policy::Active)?;
        results
            .entry("source_144")
            .or_default()
            .record(seed, &first);
        for (name, kind, budget, prior, policy) in [
            ("transfer_active_36", "transfer", 36, true, Policy::Active),
            (
                "transfer_random_36",
                "transfer",
                36,
                true,
                Policy::Random(1000 + seed),
            ),
            ("transfer_cold_36", "transfer", 36, false, Policy::Active),
            ("transfer_raw_36", "transfer", 36, true, Policy::Raw),
            ("nested_active_48", "nested", 48, true, Policy::Active),
            ("nested_raw_48", "nested", 48, true, Policy::Raw),
            ("shift_active_48", "shift", 48, true, Policy::Active),
            ("hidden_active_48", "hidden", 48, true, Policy::Active),
            ("isolated_active_48", "isolated", 48, false, Policy::Active),
            ("isolated_raw_48", "isolated", 48, false, Policy::Raw),
            (
                "isolated_random_48",
                "isolated",
                48,
                false,
                Policy::Random(1000 + seed),
            ),
        ] {
            let mut lib = if prior {
                Library::decode(&source.encode()?)?
            } else {
                Library::default()
            };
            let log = run(&mut lib, kind, seed, budget, policy)?;
            results.entry(name).or_default().record(seed, &log);
            if name == "isolated_active_48" {
                // Include unsuccessful acquisitions in both denominators.
                for (arm, control) in [
                    ("from_isolated_active_36", Policy::Active),
                    ("from_isolated_roots_36", Policy::Roots),
                ] {
                    let mut restored = Library::decode(&lib.encode()?)?;
                    let next = run(&mut restored, "transfer", seed, 36, control)?;
                    results.entry(arm).or_default().record(seed, &next);
                    if control == Policy::Active {
                        let exam = Bench::new("transfer", seed, 0)?;
                        for (name, p) in [("active", Policy::Active), ("roots", Policy::Roots)] {
                            *matched.entry(name).or_default() += replay(&lib, &next, p, &exam)?;
                        }
                    }
                }
            }
        }
        // Post hoc count of different target functions. Seed count is not
        // the number of independent mathematical systems.
        let world = Bench::new("isolated", seed, 0)?;
        let mut table = [0; 64];
        for (x, v) in table.iter_mut().enumerate() {
            *v = world.answer(x as u8, &world.symbols())? / 4 % 4;
        }
        isolated_targets.insert(table);
    }
    Ok(
        json!({"seeds":"0..=31","isolated_distinct_middle_functions":isolated_targets.len(),"arms":results,
        "from_isolated_same_questions":{"symbols":96,"unique_and_correct":matched}}),
    )
}
