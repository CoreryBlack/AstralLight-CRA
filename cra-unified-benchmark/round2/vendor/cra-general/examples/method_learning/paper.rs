//! Offline benchmark adapter only. Read paired archived questions/results.
//! Never called by training or model inference. No arithmetic answer generation.
use super::{OLD, R, ROOT, Value, edit, read, run::Input, train};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
};
pub struct Case {
    pub set: String,
    pub subgroup: String,
    pub input: Input,
    pub target: String,
    pub steps: Vec<String>,
    pub order: Vec<usize>,
}
pub fn json_file(path: String) -> R<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
pub fn prior(seed: u64) -> R<BTreeSet<String>> {
    Ok(read("history")?
        .into_iter()
        .chain(train::recent(seed)?)
        .map(|q| q.prompt.trim_end_matches('=').to_string())
        .collect())
}
fn mark(k: &Value) -> char {
    b"+-*/"[k.as_u64().unwrap() as usize] as char
}
fn numbers(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(Value::to_string).collect()
}
fn ratio(v: &Value) -> String {
    if v[1].is_null() || v[1] == 1 {
        v[0].to_string()
    } else {
        format!("{}/{}", v[0], v[1])
    }
}
fn plain(set: &str, subgroup: &str, s: &str, target: String) -> Case {
    Case {
        set: set.into(),
        subgroup: subgroup.into(),
        input: Input::plain(s),
        target,
        steps: vec![],
        order: vec![],
    }
}
fn chain(set: &str, tag: &str, q: &str, steps: Vec<String>) -> Case {
    let mut c = plain(set, tag, q, steps.last().unwrap().clone());
    c.order = (0..steps.len()).collect();
    c.steps = steps;
    c
}
fn v4(cases: &mut Vec<Case>, id: u64, seen: &BTreeSet<String>) -> R<()> {
    let path = format!("{ROOT}/cra-primary-four-v4/{id}");
    for name in ["test", "novel", "transfer", "sealed"] {
        let report = json_file(format!("{path}/located-{name}.json"))?;
        for row in report["records"].as_array().unwrap() {
            let x = &row["item"];
            let s = format!("{}{}{}", x["a"], mark(&x["op"]), x["b"]);
            cases.push(plain(
                &format!("v4-{name}"),
                if seen.contains(&s) { "prior" } else { "unseen" },
                &s,
                x["answer"].to_string(),
            ));
        }
    }
    let chains = json_file(format!("{path}/located-chains.json"))?;
    for row in chains["records"].as_array().unwrap() {
        let q = &row["input"];
        let steps = numbers(&row["truth"]);
        let first = format!("{}{}{}", q[0], mark(&q[1]), q[2]);
        let second = format!("{}{}{}", steps[0], mark(&q[3]), q[4]);
        let text = format!("{}{}{}", first, mark(&q[3]), q[4]);
        if seen.contains(&text) {
            return Err("V4 full problem overlap".into());
        }
        let key = match (seen.contains(&first), seen.contains(&second)) {
            (true, true) => "both",
            (true, false) => "first",
            (false, true) => "second",
            _ => "neither",
        };
        cases.push(chain("v4-chain", key, &text, steps));
    }
    Ok(())
}

// Build control tests by joining known feedback records on text identity.
fn controls(cases: &mut Vec<Case>, seen: &BTreeSet<String>) -> R<()> {
    let records = read("history")?;
    let mut first = BTreeMap::new();
    for q in records.iter().chain(&read("probe-b")?) {
        first.insert(q.prompt.trim_end_matches('=').to_owned(), q.answer.clone());
    }
    let mut add = |tag: &str, s: &str, y: &str| -> R<()> {
        let text = s.trim_end_matches('=');
        if seen.contains(text) {
            return Err("held-out sequence was rehearsed".into());
        }
        let x = edit::lex(text);
        let a = &first[&x[..3].concat()];
        cases.push(chain(tag, "all", text, vec![a.clone(), y.into()]));
        Ok(())
    };
    for c in read("chain")? {
        add("old-chain", &c.prompt, &c.answer)?;
    }
    let report = json_file(format!("{OLD}/mixed/transfer.json"))?;
    for tag in ["related-first", "related-last"] {
        for row in report[0]["checkpoints"]["linked-d"]["compositions"][tag]["rows"]
            .as_array()
            .unwrap()
        {
            add(tag, row[0].as_str().unwrap(), row[2].as_str().unwrap())?;
        }
    }
    // Extend each original two-edit experience by one observed continuation.
    let mut next = BTreeMap::<String, Vec<(String, String)>>::new();
    for q in &records {
        let w = edit::lex(q.prompt.trim_end_matches('='));
        if w.len() == 3 {
            next.entry(w[0].clone())
                .or_default()
                .push((w[1..].concat(), q.answer.clone()));
        }
    }
    for q in &records {
        let s = q.prompt.trim_end_matches('=');
        let w = edit::lex(s);
        if w.len() == 5 {
            for (extra, y) in &next[&q.answer] {
                let text = format!("{s}{extra}");
                if seen.contains(&text) {
                    return Err("three-step exposure".into());
                }
                cases.push(chain(
                    "three",
                    "all",
                    &text,
                    vec![first[&w[..3].concat()].clone(), q.answer.clone(), y.clone()],
                ));
            }
        }
    }
    Ok(())
}

fn school(cases: &mut Vec<Case>, id: u64, seen: &BTreeSet<String>) -> R<()> {
    let dir = format!("{ROOT}/cra-school-v1/paired-v1/later{id}");
    let questions = json_file(format!("{dir}/fresh-paper.json"))?;
    let answers = json_file(format!("{dir}/fresh-predictions.json"))?;
    let grade = json_file(format!("{dir}/fresh-grade.json"))?;
    assert_eq!(answers["questions_sha256"], grade["sha256"]);
    for (tag, score) in grade["scores"].as_object().unwrap() {
        if !tag.starts_with("stories") {
            assert_eq!(score["n"], score["full"]);
        }
    }
    let questions = questions.as_array().unwrap();
    let answers = answers["answers"].as_array().unwrap();
    assert_eq!(questions.len(), answers.len());
    for (q, a) in questions.iter().zip(answers) {
        if let Some(x) = q.get("Expression") {
            let mut words = edit::lex(x["text"].as_str().unwrap());
            for w in &mut words {
                if let Some(bound) = x["bindings"].get(w.as_str()) {
                    *w = ratio(bound);
                }
            }
            let mode = super::context::mode(x["world"].as_str().unwrap())?;
            let order: Vec<usize> = serde_json::from_value(a["order"].clone())?;
            let steps = a["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(ratio)
                .collect::<Vec<_>>();
            assert_eq!(order.len(), steps.len());
            let simple = words.iter().all(|s| {
                s.bytes().all(|c| c.is_ascii_digit()) || matches!(&s[..], "+" | "-" | "*" | "/")
            });
            let key = if !simple {
                "other"
            } else if order[0] == 0 {
                "flat-head"
            } else {
                "flat-interior"
            };
            if seen.contains(&words.concat()) {
                return Err("school expression repeated".into());
            }
            cases.push(Case {
                set: "school-expr".into(),
                subgroup: key.into(),
                target: ratio(&a["value"]["Quantity"]),
                input: Input { words, mode },
                steps,
                order,
            });
        } else if let Some(x) = q.get("Skill") {
            let z = &a["value"]["Unit"];
            let text = format!("{}{}{}", x[1][0], x[0].as_str().unwrap(), x[1][1]);
            // Pair outputs in this section include a remainder, even when it is 1.
            let target = if z[1].is_null() {
                z[0].to_string()
            } else {
                format!("{}/{}", z[0], z[1])
            };
            cases.push(plain("school-unit", x[0].as_str().unwrap(), &text, target));
        } else if let Some(x) = q.get("Equation") {
            cases.push(plain(
                "school-eq",
                "all",
                x["text"].as_str().unwrap(),
                ratio(&a["value"]["Quantity"]),
            ));
        } else if let Some(x) = q.get("Concept") {
            let text = format!("{}({})", x[0].as_str().unwrap(), numbers(&x[1]).join(","));
            cases.push(plain(
                "school-concept",
                "all",
                &text,
                ratio(&a["value"]["Quantity"]),
            ));
        } else if q.get("Story").is_none() {
            return Err("unrecognized question".into());
        }
    }
    Ok(())
}
pub fn all(seed: u64) -> R<Vec<Case>> {
    let id = match seed {
        101 => 11,
        211 => 23,
        307 => 37,
        _ => return Err("unknown seed".into()),
    };
    let seen = prior(seed)?;
    let mut c = vec![];
    v4(&mut c, id, &seen)?;
    controls(&mut c, &seen)?;
    school(&mut c, id, &seen)?;
    let course = super::context::lessons(seed)?
        .into_iter()
        .map(|(_, s, _, _)| s)
        .collect::<BTreeSet<_>>();
    for row in &c {
        if course.contains(&row.input.words.concat()) {
            return Err(format!("duplicate course example {}", row.input.words.concat()).into());
        }
    }
    let mut excluded = course;
    excluded.extend(seen);
    excluded.extend(c.iter().map(|x| x.input.words.concat()));
    unseen_order(&mut c, id, &excluded)?;
    Ok(c)
}

// Other classroom's demonstrations, held out from this individual's entire
// course. The full classroom records are used by the grader only.
fn unseen_order(cases: &mut Vec<Case>, id: u64, excluded: &BTreeSet<String>) -> R<()> {
    let next = match id {
        11 => 23,
        23 => 37,
        37 => 11,
        _ => unreachable!(),
    };
    for world in ["A", "B", "C"] {
        let rows = json_file(format!(
            "{ROOT}/cra-school-v1/paired-v1/s{next}/order-{world}.json"
        ))?;
        for row in rows.as_array().unwrap() {
            let q = row["question"].as_str().unwrap();
            if excluded.contains(q) {
                continue;
            }
            let early = row["earlier"].as_bool().unwrap();
            let gold = &row[if early { "reduce" } else { "defer" }];
            assert_eq!(gold[1], row["answer"]);
            let mut c = chain(
                "other-class",
                if early { "head" } else { "interior" },
                q,
                gold.as_array().unwrap().iter().map(ratio).collect(),
            );
            if !early {
                c.order.reverse();
            }
            c.input.mode = super::context::mode(world)?;
            cases.push(c);
        }
    }
    Ok(())
}
impl Case {
    // Response format is assigned by the public task, never by reference length.
    pub fn requests_trace(&self) -> bool {
        matches!(
            self.set.as_str(),
            "school-expr"
                | "v4-chain"
                | "other-class"
                | "old-chain"
                | "related-first"
                | "related-last"
                | "three"
        )
    }
}
