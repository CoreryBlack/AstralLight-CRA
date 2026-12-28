//! Construct and compare experiments without an oracle. Indexing by operator
//! occurrence keeps different schedules of the same DAG together.
use super::*;
use std::collections::BTreeSet;

#[derive(Clone)]
pub(super) struct Candidate {
    pub ctrl: Controller,
    pub program: u8,
}
impl Candidate {
    fn graph(&self, e: &Expression) -> Result<Graph> {
        self.ctrl.graph(e, self.program)
    }
}
pub(super) fn expand(local: &Controller) -> Vec<Candidate> {
    let mut policies = vec![local.clone()];
    for a in OPS {
        for b in OPS {
            let key = ContextKey {
                left: a,
                right: b,
                depth: 0,
            };
            if !local.decisions.contains_key(&key) {
                policies = policies
                    .into_iter()
                    .flat_map(|c| {
                        [true, false].map(|left| {
                            let mut d = c.clone();
                            d.decisions.insert(key, left);
                            d
                        })
                    })
                    .collect()
            }
        }
    }
    policies
        .into_iter()
        .flat_map(|ctrl| {
            (0..16).map(move |program| Candidate {
                ctrl: ctrl.clone(),
                program,
            })
        })
        .collect()
}

fn input(word: &str, numbers: &[i64]) -> String {
    let mut text = numbers[0].to_string();
    for (i, op) in word.chars().enumerate() {
        text.push(op);
        text.push_str(&numbers[(i + 1) % numbers.len()].to_string())
    }
    text
}
fn grouped(g: &Graph, e: &Expression, id: usize) -> String {
    let n = e.values.len();
    if id <= n {
        return e.values[id - 1].to_string();
    }
    let [l, r] = g.edges[&id];
    format!(
        "({}{}{})",
        grouped(g, e, l),
        OPS[e.ops[id - n - 1]],
        grouped(g, e, r)
    )
}
// Templates contain neither literals nor environment labels.
#[derive(Clone, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Method {
    pub word: String,
    pub verifier: Option<String>,
    pub sources: Vec<[usize; 2]>,
}
impl Method {
    fn new(word: &str, g: &Graph) -> Self {
        Self {
            word: word.into(),
            verifier: None,
            sources: g.edges.values().copied().collect(),
        }
    }
}
pub(super) struct Trial {
    pub method: Method,
    pub cases: Vec<(String, String, Number, Vec<Number>)>,
    balance: usize,
}
pub(super) fn graphs(models: &[Candidate], e: &Expression) -> Result<(Vec<Graph>, Vec<usize>)> {
    let mut list = vec![];
    let mut ids = vec![];
    for model in models {
        let graph = model.graph(e)?;
        let index = list.iter().position(|g| g == &graph).unwrap_or_else(|| {
            list.push(graph);
            list.len() - 1
        });
        ids.push(index);
    }
    Ok((list, ids))
}
const VALUES: [[i64; 5]; 3] = [[2, 3, 5, 7, 11], [13, 11, 7, 5, 3], [17, 19, 23, 29, 31]];
fn propose(models: &[Candidate], word: &str, only: Option<&Method>) -> Result<Option<Trial>> {
    let (list, ids) = graphs(models, &Expression::parse(&input(word, &VALUES[0]))?)?;
    if list.len() < 2 {
        return Ok(None);
    }
    let mut samples = vec![];
    for values in VALUES {
        let q = input(word, &values);
        let e = Expression::parse(&q)?;
        let Ok(answers) = list
            .iter()
            .map(|g| g.clone().run(&e, None).map(|r| r.answer))
            .collect::<Result<Vec<_>>>()
        else {
            return Ok(None);
        };
        if answers.iter().all(|a| *a == answers[0]) {
            return Ok(None);
        }
        samples.push((q, e, answers));
    }
    let mut best = None;
    for (i, g) in list.iter().enumerate() {
        let method = Method::new(word, g);
        if only.is_some_and(|m| m.word != method.word || m.sources != method.sources) {
            continue;
        }
        let mask = |a: &[Number]| ids.iter().map(|&id| a[id] == a[i]).collect::<Vec<_>>();
        let vote = mask(&samples[0].2);
        if !samples.iter().all(|(_, _, a)| mask(a) == vote) {
            continue;
        }
        let n = vote.iter().filter(|&&b| b).count();
        let balance = n * (models.len() - n);
        if best.as_ref().is_some_and(|t: &Trial| t.balance >= balance) {
            continue;
        }
        let cases = samples
            .iter()
            .map(|(q, e, a)| {
                (
                    q.clone(),
                    grouped(g, e, g.root),
                    a[i],
                    ids.iter().map(|&id| a[id]).collect(),
                )
            })
            .collect();
        best = Some(Trial {
            method,
            cases,
            balance,
        });
    }
    Ok(best)
}

// Grow contexts by inserting observed operators at every boundary. Stop
// at the shortest length with any reproducible separation.
pub(super) fn choose(
    models: &[Candidate],
    library: &[Method],
    scanned: &mut usize,
) -> Result<Option<(Trial, bool)>> {
    for m in library {
        *scanned += 1;
        if let Some(t) = propose(models, &m.word, Some(m))? {
            return Ok(Some((t, true)));
        }
    }
    let mut frontier = OPS
        .iter()
        .flat_map(|a| OPS.map(|b| format!("{a}{b}")))
        .collect::<BTreeSet<_>>();
    for _ in 3..=4 {
        let mut expanded = BTreeSet::new();
        for w in frontier {
            for i in 0..=w.len() {
                for op in OPS {
                    let mut x = w.clone();
                    x.insert(i, op);
                    expanded.insert(x);
                }
            }
        }
        let mut best = None;
        for w in &expanded {
            *scanned += 1;
            if let Some(trial) = propose(models, w, None)?
                && best
                    .as_ref()
                    .is_none_or(|t: &Trial| t.balance < trial.balance)
            {
                best = Some(trial)
            }
        }
        if let Some(t) = best {
            return Ok(Some((t, false)));
        }
        frontier = expanded;
    }
    Ok(None)
}

pub(super) fn consensus(models: &[Candidate], q: &str) -> Result<Prediction> {
    let e = Expression::parse(q)?;
    ensure!(
        e.depths.iter().all(|&d| d == 0),
        "only ungrouped expressions are covered"
    );
    let (list, _) = graphs(models, &e)?;
    let mut answers = BTreeSet::new();
    for g in &list {
        answers.insert(g.clone().run(&e, None)?.answer);
    }
    Ok(Prediction {
        answer: if answers.len() == 1 {
            answers.first().copied()
        } else {
            None
        },
        graphs: list.len(),
        example_graphs: list.into_iter().take(2).collect(),
        numeric_alternatives: answers.len(),
    })
}
pub(super) fn local_disputes(models: &[Candidate]) -> Vec<String> {
    let mut count = vec![];
    for a in OPS {
        for b in OPS {
            let k = ContextKey {
                left: a,
                right: b,
                depth: 0,
            };
            if models
                .iter()
                .any(|m| m.ctrl.decisions[&k] != models[0].ctrl.decisions[&k])
            {
                count.push(format!("{a}{b}"))
            }
        }
    }
    count
}

// Learn an alternative measurement by matching partitions, not raw values.
// For a verifier to substitute for a repeated question, its responses must
// separate exactly the same pairs of live hypotheses on all literal sets.
fn equivalent(a: &[Number], b: &[Number]) -> bool {
    let mut f = BTreeMap::new();
    let mut inverse = BTreeMap::new();
    for (&x, &y) in a.iter().zip(b) {
        if f.insert(x, y).is_some_and(|v| v != y) || inverse.insert(y, x).is_some_and(|v| v != x) {
            return false;
        }
    }
    true
}
pub(super) fn alternative(
    models: &[Candidate],
    trial: &Trial,
    library: &[Method],
    inspected: &mut usize,
) -> Result<Option<(String, String, Vec<Number>)>> {
    let word = &trial.method.word;
    let mut edits = BTreeSet::new();
    for i in 0..=word.len() {
        for op in OPS {
            let mut v = word.clone();
            v.insert(i, op);
            edits.insert(v.clone());
            if i < word.len() {
                v.remove(i + 1);
                edits.insert(v);
            }
        }
    }
    edits.remove(word);
    let hint = library
        .iter()
        .find(|m| m.word == *word)
        .and_then(|m| m.verifier.clone())
        .filter(|w| edits.remove(w));
    'edit: for w in hint.into_iter().chain(edits) {
        *inspected += 1;
        let mut last = None;
        for (case, values) in trial.cases.iter().zip(VALUES) {
            let q = input(&w, &values);
            let e = Expression::parse(&q)?;
            let (graphs, ids) = graphs(models, &e)?;
            if graphs.len() < 2 {
                continue 'edit;
            }
            let Ok(ys) = graphs
                .into_iter()
                .map(|g| g.run(&e, None).map(|r| r.answer))
                .collect::<Result<Vec<_>>>()
            else {
                continue 'edit;
            };
            let ys = ids.iter().map(|&id| ys[id]).collect::<Vec<_>>();
            if !equivalent(&case.3, &ys) || case.3 == ys {
                continue 'edit;
            }
            last = Some((q, ys));
        }
        if let Some((q, ys)) = last {
            return Ok(Some((w, q, ys)));
        }
    }
    Ok(None)
}
