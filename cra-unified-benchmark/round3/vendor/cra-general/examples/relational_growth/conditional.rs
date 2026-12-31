//! Isolate the generative component with frozen weights: a single source
//! and a query, no historical lookups, verification or gradient update.
use super::{
    GeneralCraLm, R, SEEDS, WorkingMode,
    association::{batch, decode},
    experience::{END, Record, unpack},
    load,
};
use cra_general::{core::evolution::ReadMode, train::Trainer};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path};

fn next(m: &GeneralCraLm, prefix: &[u32]) -> R<u32> {
    let f = m.forward_events(&batch(&[prefix])?, ReadMode::Full, WorkingMode::Learned)?;
    Ok(f.logits()
        .data()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32)
}
pub fn answer(m: &GeneralCraLm, fact: &str, prompt: &str) -> R<Option<String>> {
    unpack(fact)?;
    let body = prompt
        .strip_suffix('=')
        .ok_or("expected a prompt ending in =")?;
    if body.contains('=') || !body.ends_with(|c: char| c.is_ascii_digit()) {
        return Err("invalid query".into());
    }
    let source = Record::parse(fact)?;
    let query = Record::parse(prompt)?;
    let mut p = source.prefix();
    p.extend(source.relative(&query));
    let start = p.len();
    for _ in 0..4 {
        let k = next(m, &p)?;
        if k == END {
            return Ok(source.render(&p[start..]));
        }
        p.push(k);
    }
    Ok(None)
}

fn cases(data: &Path, name: &str) -> R<Vec<(String, String)>> {
    if name == "repeat" {
        return fs::read_to_string(data.join("repeat.txt"))?
            .lines()
            .map(|line| {
                let (a, b) = line.split_once(' ').ok_or("bad repeated example")?;
                Ok((a.into(), b.into()))
            })
            .collect();
    }
    let facts = fs::read_to_string(data.join(format!("lesson-{name}.txt")))?;
    let probes = fs::read_to_string(data.join(format!("probe-{name}.txt")))?;
    assert_eq!(facts.lines().count() * 3, probes.lines().count());
    Ok(facts
        .lines()
        .flat_map(|fact| std::iter::repeat_n(fact, 3))
        .zip(probes.lines())
        .map(|(f, q)| (f.to_owned(), q.to_owned()))
        .collect())
}
fn measure(m: &GeneralCraLm, data: &Path, name: &str) -> R<Value> {
    let mut rows = vec![];
    let mut beams = BTreeMap::new();
    for (fact, target) in cases(data, name)? {
        let source = Record::parse(&fact)?;
        let q = unpack(&target)?;
        let query = Record::parse(&q.prompt)?;
        let refs = source.relative(&query);
        let mut prefix = source.prefix();
        // Operator test: the model can see the first identifier of the query
        // but not its operator, second identifier or answer.
        prefix.push(refs[0]);
        let operation = source.render(&[next(m, &prefix)?]);
        let op_correct = operation.is_some() && operation == source.render(&refs[1..2]);
        let y = answer(m, &fact, &q.prompt)?;
        // Entire record generated from the source alone (without the query).
        if !beams.contains_key(&source.symbols) {
            beams.insert(source.symbols.clone(), decode(m, &source)?);
        }
        let beam = &beams[&source.symbols];
        let rank = beam
            .iter()
            .position(|(p, _)| source.render(p).as_ref() == Some(&target))
            .map(|i| i + 1);
        rows.push(json!({"source":fact,"target":target,"greedy":y,"hit":y.as_ref()==Some(&q.answer),"operator":operation,"op_hit":op_correct,"rank":rank}));
    }
    Ok(json!(rows))
}

pub fn test(fit: &Path, run: &Path, review: &Path, data: &Path) -> R<()> {
    let mut report = vec![];
    for seed in SEEDS {
        let (t, _) = load(seed)?;
        let mut results = BTreeMap::new();
        for name in [
            "parent", "linked", "broken", "linked-a", "broken-a", "linked-c", "broken-c",
            "linked-d", "broken-d",
        ] {
            let model = match name {
                "parent" => t.model().clone(),
                "linked" | "broken" => {
                    Trainer::load_checkpoint(fit.join(format!("{name}-{seed}.ckpt")))?
                        .model()
                        .clone()
                }
                _ => {
                    let (arm, stage) = name.split_once('-').unwrap();
                    let root = if matches!(stage, "c" | "d") {
                        review
                    } else {
                        run
                    };
                    Trainer::load_checkpoint(root.join(format!("{arm}-{seed}-{stage}.ckpt")))?
                        .model()
                        .clone()
                }
            };
            let mut sets = BTreeMap::new();
            for set in ["a", "b", "repeat"] {
                sets.insert(set, measure(&model, data, set)?);
            }
            results.insert(name, sets);
        }
        report.push(json!({"seed":seed,"checkpoints":results}));
    }
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
