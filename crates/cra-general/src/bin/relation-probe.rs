//! CPU exploration only. The P1 reader opens train and dev explicitly.
//! The composition task uses independent random functions per world.
use cra_general::{
    CoreConfig, Result, Tensor,
    optim::AdamWConfig,
    relation::{CompiledReader, ReadMode, RelationBatch, RelationReader},
    rng::SplitMix64,
};
use serde::Deserialize;
use serde_json::json;
use std::{collections::BTreeSet, time::Instant};

#[derive(Clone, Copy, Debug, Deserialize)]
struct Fact {
    entity: usize,
    relation: usize,
    value: usize,
}
#[derive(Clone)]
struct Case {
    facts: Vec<Fact>,
    start: usize,
    path: Vec<usize>,
    label: usize,
}

struct Task {
    states: usize,
    relations: usize,
    train: Vec<Case>,
    eval: Vec<Vec<Case>>,
    train_worlds: usize,
    eval_worlds: usize,
}

impl Task {
    fn encode(&self, cases: &[Case]) -> Result<(RelationBatch, Vec<usize>)> {
        let (b, v, r, f) = (
            cases.len(),
            self.states,
            self.relations,
            cases[0].facts.len(),
        );
        let mut keys = Tensor::zeros(vec![b, f, v + r])?;
        let mut values = Tensor::zeros(vec![b, f, v])?;
        let mut start = Tensor::zeros(vec![b, v])?;
        let mut steps = vec![Tensor::zeros(vec![b, r])?; cases[0].path.len()];
        let mut labels = Vec::with_capacity(b);
        for (i, case) in cases.iter().enumerate() {
            assert_eq!(case.facts.len(), f);
            assert_eq!(case.path.len(), steps.len());
            assert!(case.start < v && case.label < v);
            for (j, x) in case.facts.iter().enumerate() {
                assert!(x.entity < v && x.relation < r && x.value < v);
                keys.data_mut()[(i * f + j) * (v + r) + x.entity] = 1.;
                keys.data_mut()[(i * f + j) * (v + r) + v + x.relation] = 1.;
                values.data_mut()[(i * f + j) * v + x.value] = 1.;
            }
            start.data_mut()[i * v + case.start] = 1.;
            for (&op, step) in case.path.iter().zip(&mut steps) {
                assert!(op < r);
                step.data_mut()[i * r + op] = 1.;
            }
            labels.push(case.label);
        }
        Ok((
            RelationBatch {
                keys,
                values,
                start,
                steps,
            },
            labels,
        ))
    }
}

fn p1() -> std::result::Result<Task, Box<dyn std::error::Error>> {
    #[derive(Deserialize)]
    struct Query {
        entity: usize,
        relation: usize,
    }
    #[derive(Deserialize)]
    struct Input {
        facts: Vec<Fact>,
        query: Query,
    }
    #[derive(Deserialize)]
    struct Target {
        value: usize,
    }
    #[derive(Deserialize)]
    struct Row {
        input: Input,
        target: Target,
    }
    let mut seen = BTreeSet::new();
    let mut load = |file: &str| -> std::result::Result<Vec<Case>, Box<dyn std::error::Error>> {
        let mut data = Vec::new();
        for line in std::fs::read_to_string(format!(
            "experiments/corpora/cra-math-relations-v1/p1/{file}.jsonl"
        ))?
        .lines()
        {
            let Row {
                input: Input { facts, query },
                target,
            } = serde_json::from_str(line)?;
            data.push(Case {
                facts,
                start: query.entity,
                path: vec![query.relation],
                label: target.value,
            });
        }
        assert_eq!(data.len(), 2592);
        for world in data.chunks_exact(96) {
            let mut canonical = None;
            for x in world {
                let mut map = [usize::MAX; 4];
                for fact in &x.facts {
                    assert!(fact.entity < 2 && fact.relation < 2 && fact.value < 3);
                    map[2 * fact.relation + fact.entity] = fact.value;
                }
                assert!(!map.contains(&usize::MAX));
                assert_eq!(map[2 * x.path[0] + x.start], x.label);
                assert_eq!(*canonical.get_or_insert(map), map);
            }
            assert!(seen.insert(canonical.unwrap()));
        }
        Ok(data)
    };
    Ok(Task {
        states: 3,
        relations: 2,
        train: load("train")?,
        eval: vec![load("dev")?],
        train_worlds: 27,
        eval_worlds: 27,
    })
}

fn shuffle<T>(rng: &mut SplitMix64, xs: &mut [T]) {
    for n in (1..xs.len()).rev() {
        xs.swap(n, (rng.next_u64() % (n as u64 + 1)) as usize);
    }
}

fn composition(holdout: bool) -> Task {
    let (v, r) = (4, 3);
    let mut rng = SplitMix64::new(20261212);
    let mut seen = BTreeSet::new();
    let mut train = Vec::new();
    let mut eval = vec![Vec::new(); 4];
    while seen.len() < 320 {
        let table: Vec<_> = (0..v * r)
            .map(|_| (rng.next_u64() % v as u64) as usize)
            .collect();
        if !seen.insert(table.clone()) {
            continue;
        }
        let mut facts: Vec<_> = table
            .iter()
            .enumerate()
            .map(|(i, &value)| Fact {
                entity: i % v,
                relation: i / v,
                value,
            })
            .collect();
        shuffle(&mut rng, &mut facts);
        if holdout && seen.len() <= 256 {
            facts.retain(|x| x.entity != x.relation);
        }
        for start in 0..v {
            for first in 0..r {
                if holdout && ((seen.len() <= 256) == (start == first)) {
                    continue;
                }
                let mut path = vec![first];
                let mut label = table[first * v + start];
                for level in &mut eval {
                    let case = Case {
                        facts: facts.clone(),
                        start,
                        path: path.clone(),
                        label,
                    };
                    if seen.len() <= 256 {
                        train.push(case);
                        break;
                    }
                    level.push(case);
                    let op = (rng.next_u64() % r as u64) as usize;
                    label = table[op * v + label];
                    path.push(op);
                }
            }
        }
    }
    Task {
        states: v,
        relations: r,
        train,
        eval,
        train_worlds: 256,
        eval_worlds: 64,
    }
}

// Fresh worlds for the selected budgets. Every possible continuation
// follows each of the three unseen initial keys. Never sample by correctness.
fn confirm() -> Task {
    let mut task = composition(true);
    let mut excluded = BTreeSet::new();
    for data in [&task, &composition(false)] {
        for case in data.train.iter().chain(&data.eval[0]) {
            let mut table = [usize::MAX; 12];
            for x in &case.facts {
                table[4 * x.relation + x.entity] = x.value;
            }
            excluded.insert(table);
        }
    }
    task.eval.iter_mut().for_each(Vec::clear);
    let mut rng = SplitMix64::new(8713501);
    while task.eval[0].len() < 3 * task.eval_worlds {
        let table: [usize; 12] = std::array::from_fn(|_| (rng.next_u64() % 4) as usize);
        if !excluded.insert(table) {
            continue;
        }
        let mut facts: Vec<_> = table
            .iter()
            .enumerate()
            .map(|(i, &value)| Fact {
                entity: i % 4,
                relation: i / 4,
                value,
            })
            .collect();
        shuffle(&mut rng, &mut facts);
        for start in 0..3 {
            let mut paths = vec![(vec![start], table[start * 4 + start])];
            for level in &mut task.eval {
                let mut next = Vec::new();
                for (path, label) in paths {
                    for op in 0..3 {
                        let mut extended = path.clone();
                        extended.push(op);
                        next.push((extended, table[op * 4 + label]));
                    }
                    level.push(Case {
                        facts: facts.clone(),
                        start,
                        path,
                        label,
                    });
                }
                paths = next;
            }
        }
    }
    task
}

fn score(
    reader: &RelationReader,
    compiled: Option<&CompiledReader>,
    task: &Task,
    cases: &[Case],
    worlds: usize,
) -> Result<serde_json::Value> {
    let mut correct = Vec::with_capacity(cases.len());
    let mut seconds = 0.;
    let mut fast_seconds = 0.;
    let mut max_diff = 0.0f64;
    for chunk in cases.chunks(32) {
        let (batch, labels) = task.encode(chunk)?;
        let now = Instant::now();
        let output = reader.logits(&batch)?;
        seconds += now.elapsed().as_secs_f64();
        if let Some(snapshot) = compiled {
            let now = Instant::now();
            let fast = snapshot.logits(&batch)?;
            fast_seconds += now.elapsed().as_secs_f64();
            for (&expected, &actual) in output.data().iter().zip(fast.data()) {
                max_diff = max_diff.max((expected - actual).abs());
            }
            for (a, b) in output
                .data()
                .chunks_exact(task.states)
                .zip(fast.data().chunks_exact(task.states))
            {
                let winner = |row: &[f64]| {
                    (0..row.len())
                        .find(|&i| row.iter().enumerate().all(|(j, &x)| j == i || row[i] > x))
                };
                assert_eq!(winner(a), winner(b));
            }
        }
        for (row, y) in output.data().chunks_exact(task.states).zip(labels) {
            correct.push(row.iter().enumerate().all(|(i, &x)| i == y || row[y] > x));
        }
    }
    assert_eq!(correct.len(), cases.len());
    assert_eq!(cases.len() % worlds, 0);
    let group = cases.len() / worlds;
    Ok(
        json!({"hops":cases[0].path.len(),"correct":correct.iter().filter(|&&x| x).count(),"total":cases.len(),
        "all_correct_worlds":correct.chunks_exact(group).filter(|world|world.iter().all(|&x|x)).count(),
        "worlds":worlds, "inference_ms":seconds*1e3,"compiled_ms":compiled.map(|_|fast_seconds*1e3),
        "max_abs_diff":compiled.map(|_|max_diff)}),
    )
}

fn run(
    task: &Task,
    name: &str,
    mode: ReadMode,
    seed: u64,
    updates: usize,
    width: usize,
) -> Result<()> {
    let core = CoreConfig::new(
        task.states * 2 + task.relations,
        width,
        1,
        2,
        task.eval[0][0].facts.len() + 1,
    )?;
    let reader = RelationReader::new(core, task.states, mode, seed)?;
    let count: usize = reader.weights().iter().map(|(_, t)| t.numel()).sum();
    let mut trainer = reader.trainer(AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?)?;
    let mut rng = SplitMix64::new(712);
    let mut order: Vec<_> = (0..task.train.len()).collect();
    assert_eq!(order.len() % 32, 0);
    let mut seconds = 0.;
    let mut losses = Vec::new();
    for step in 0..updates {
        let offset = (step * 32) % order.len();
        if offset == 0 {
            shuffle(&mut rng, &mut order);
        }
        let cases: Vec<_> = order[offset..offset + 32]
            .iter()
            .map(|&i| task.train[i].clone())
            .collect();
        let (batch, labels) = task.encode(&cases)?;
        let now = Instant::now();
        let loss = trainer.train_step(&batch, &labels, 0.02)?;
        seconds += now.elapsed().as_secs_f64();
        if step == 0 || (step + 1) % 32 == 0 {
            losses.push((step + 1, loss));
        }
    }
    let now = Instant::now();
    let compiled = if mode == ReadMode::Full {
        None
    } else {
        Some(trainer.reader().compile_position()?)
    };
    let compile_ms = compiled.as_ref().map(|_| now.elapsed().as_secs_f64() * 1e3);
    if mode == ReadMode::Factored && name == "fresh" && width == 8 && seed == 101 {
        if let Some(file) = std::env::args_os().nth(2) {
            use std::io::Write;
            let data = compiled.as_ref().unwrap().to_json()?;
            std::fs::File::create_new(file)
                .and_then(|mut f| f.write_all(data.as_bytes()))
                .map_err(|e| cra_general::Error::Value(format!("snapshot export: {e}")))?;
        }
    }
    let train = score(
        trainer.reader(),
        compiled.as_ref(),
        task,
        &task.train,
        task.train_worlds,
    )?;
    let eval = task
        .eval
        .iter()
        .map(|cases| {
            score(
                trainer.reader(),
                compiled.as_ref(),
                task,
                cases,
                task.eval_worlds,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    println!(
        "{}",
        json!({"task":name,"seed":seed,"mode":format!("{mode:?}"),"width":width,"params":count,
        "compile_ms":compile_ms,"updates":updates,"batch":32,"lr":0.02,"train_ms":seconds*1e3,"sampled_losses":losses,"train":train,"dev":eval})
    );
    Ok(())
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref() {
        Some("sweep") => {
            for (name, task) in [
                ("p1", p1()?),
                ("composition", composition(false)),
                ("holdout", composition(true)),
            ] {
                for width in [4, 8, 12, 16] {
                    for seed in [11, 23, 42] {
                        for updates in [32, 64, 96, 128] {
                            for mode in [ReadMode::Position, ReadMode::Factored] {
                                run(&task, name, mode, seed, updates, width)?;
                            }
                        }
                    }
                }
            }
        }
        Some("verify") => {
            for (name, task, profiles) in [
                ("p1", p1()?, vec![(8, 32)]),
                ("fresh", confirm(), vec![(8, 96), (12, 64)]),
            ] {
                for (width, updates) in profiles {
                    for seed in [101, 211, 307] {
                        for mode in [ReadMode::Position, ReadMode::Factored, ReadMode::Full] {
                            run(&task, name, mode, seed, updates, width)?;
                        }
                    }
                }
            }
        }
        Some("replay") => {
            let path = std::env::args_os().nth(2).ok_or("missing snapshot")?;
            let reader = CompiledReader::from_json(&std::fs::read_to_string(path)?)?;
            replay(&reader)?;
        }
        _ => {
            return Err(
                "usage: relation-probe sweep | verify [new-snapshot.json] | replay snapshot.json"
                    .into(),
            );
        }
    }
    Ok(())
}

// Check a loaded snapshot against fresh worlds and synthetic banks where
// every distractor agrees. For each possible first key, vary both the target
// and the common distractor over all states, then enumerate continuations.
fn replay(reader: &CompiledReader) -> Result<()> {
    let task = confirm();
    let mut stress = vec![Vec::new(); 4];
    for key in 0..12 {
        for target in 0..4 {
            for background in 0..4 {
                let facts: Vec<_> = (0..12)
                    .map(|i| Fact {
                        entity: i % 4,
                        relation: i / 4,
                        value: if i == key { target } else { background },
                    })
                    .collect();
                let mut paths = vec![(vec![key / 4], target)];
                for level in &mut stress {
                    let mut next = Vec::new();
                    for (path, label) in paths {
                        for op in 0..3 {
                            let mut extended = path.clone();
                            extended.push(op);
                            next.push((extended, facts[op * 4 + label].value));
                        }
                        level.push(Case {
                            facts: facts.clone(),
                            start: key % 4,
                            path,
                            label,
                        });
                    }
                    paths = next;
                }
            }
        }
    }
    for (name, levels) in [("fresh", &task.eval), ("uniform_distractors", &stress)] {
        for cases in levels {
            for greedy in [false, true] {
                let mut ms = 0.;
                let mut correct = 0;
                let mut min_margin = f64::INFINITY;
                for chunk in cases.chunks(32) {
                    let (batch, labels) = task.encode(chunk)?;
                    let now = Instant::now();
                    let logits = if greedy {
                        reader.greedy_logits(&batch)?
                    } else {
                        reader.logits(&batch)?
                    };
                    ms += now.elapsed().as_secs_f64() * 1e3;
                    for (row, y) in logits.data().chunks_exact(4).zip(labels) {
                        let rival = (0..4)
                            .filter(|&i| i != y)
                            .map(|i| row[i])
                            .fold(f64::NEG_INFINITY, f64::max);
                        min_margin = min_margin.min(row[y] - rival);
                        correct += usize::from(row[y] > rival);
                    }
                }
                println!(
                    "{}",
                    json!({"task":name,"greedy":greedy,"hops":cases[0].path.len(),
                    "correct":correct,"total":cases.len(),"min_margin":min_margin,"inference_ms":ms})
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_step_training_transfers_to_unseen_pairs_and_paths() -> Result<()> {
        let task = confirm();
        let core = CoreConfig::new(11, 8, 1, 2, 13)?;
        let mut trainer = RelationReader::new(core, 4, ReadMode::Factored, 101)?
            .trainer(AdamWConfig::new(0.9, 0.95, 1e-8, 0., 1.)?)?;
        let mut rng = SplitMix64::new(712);
        let mut order: Vec<_> = (0..task.train.len()).collect();
        for step in 0..96 {
            let offset = (step * 32) % order.len();
            if offset == 0 {
                shuffle(&mut rng, &mut order);
            }
            let cases: Vec<_> = order[offset..offset + 32]
                .iter()
                .map(|&i| task.train[i].clone())
                .collect();
            let (batch, labels) = task.encode(&cases)?;
            trainer.train_step(&batch, &labels, 0.02)?;
        }
        let saved = trainer.reader().compile_position()?.to_json()?;
        let snapshot = CompiledReader::from_json(&saved)?;
        for cases in &task.eval {
            for chunk in cases.chunks(32) {
                let (batch, labels) = task.encode(chunk)?;
                for output in [snapshot.logits(&batch)?, snapshot.greedy_logits(&batch)?] {
                    for (row, &label) in output.data().chunks_exact(4).zip(&labels) {
                        assert!(
                            row.iter()
                                .enumerate()
                                .all(|(i, &x)| i == label || row[label] > x)
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn held_keys_never_enter_training_and_every_continuation_is_scored() {
        let task = confirm();
        assert_eq!(task.train.len(), 256 * 9);
        for x in &task.train {
            assert_eq!(x.path.len(), 1);
            assert_ne!(x.start, x.path[0]);
            assert_eq!(x.facts.len(), 9);
            assert!(x.facts.iter().all(|f| f.entity != f.relation));
        }
        for (i, level) in task.eval.iter().enumerate() {
            let count = 3usize.pow(i as u32 + 1);
            assert_eq!(level.len(), 64 * count);
            for world in level.chunks_exact(count) {
                let mut paths = BTreeSet::new();
                for x in world {
                    assert_eq!(x.path[0], x.start);
                    assert!(paths.insert(x.path.clone()));
                    assert_eq!(x.path.len(), i + 1);
                    let mut state = x.start;
                    for &op in &x.path {
                        let mut matching = x
                            .facts
                            .iter()
                            .filter(|f| f.entity == state && f.relation == op);
                        let next = matching.next().unwrap().value;
                        assert!(matching.next().is_none());
                        state = next;
                    }
                    assert_eq!(x.label, state);
                }
            }
        }
    }
}
