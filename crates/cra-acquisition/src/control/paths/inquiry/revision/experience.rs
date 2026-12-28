//! The examiner is present only when collecting replay data and scoring.
//! Method construction sees anonymous rows, never a convention's key.
use super::*;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Probe {
    pub expression: String,
    pub predictions: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub probes: Vec<Probe>,
    pub readings: Vec<Vec<String>>,
    pub future: Vec<Probe>,
    pub answers: Vec<Vec<String>>,
}
fn shape(s: &str) -> Result<String> {
    let e = Expression::parse(s)?;
    Ok(e.ops.iter().map(|&i| OPS[i]).collect())
}
fn question(word: &str, literals: &[u32], offset: usize) -> String {
    let mut q = literals[offset % literals.len()].to_string();
    for (i, c) in word.chars().enumerate() {
        q.push(c);
        q.push_str(&literals[(offset + i + 1) % literals.len()].to_string());
    }
    q
}
pub(super) fn predict(rows: &[Study], q: &str) -> Result<Probe> {
    let predictions = rows
        .iter()
        .map(|s| {
            s.predict(q)
                .with_context(|| q.to_string())?
                .answer
                .map(|n| n.to_string())
                .context("unresolved source prediction")
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Probe {
        expression: q.into(),
        predictions,
    })
}
fn collect(probes: &[Probe], envs: &mut [impl Teacher]) -> Result<Vec<Vec<String>>> {
    envs.iter_mut()
        .map(|env| {
            probes
                .iter()
                .map(|p| env.answer(&p.expression).map(|y| y.to_string()))
                .collect()
        })
        .collect()
}
pub(super) fn atoms(rows: &[Study]) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for s in rows {
        for r in &s.transcript[..s.local_calls] {
            if !r.expression.contains('(') {
                let w = shape(&r.expression)?;
                if w.len() == 2 {
                    out.insert(w);
                }
            }
        }
    }
    ensure!(!out.is_empty(), "no observed fragments");
    Ok(out)
}
// Splice fragments only where their boundary symbols overlap.
pub(super) fn grow(words: &BTreeSet<String>, atoms: &BTreeSet<String>) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for w in words {
        for tail in atoms {
            if w.ends_with(&tail[..1]) {
                out.insert(format!("{}{}", w, &tail[1..]));
            }
        }
    }
    out
}
pub(super) fn panel(
    rows: &[Study],
    envs: &mut [impl Teacher],
    words: &BTreeSet<String>,
    challenges: &BTreeSet<String>,
    digits: &[u32],
    future_digits: &[u32],
) -> Result<Panel> {
    let mut probes = vec![];
    // Bound redundant partitions while retaining distinct expressions.
    let mut counts = BTreeMap::new();
    for shift in 0..digits.len() {
        for w in words {
            let q = question(w, digits, shift);
            let p = predict(rows, &q)?;
            let partition = p
                .predictions
                .iter()
                .map(|v| p.predictions.iter().position(|y| y == v).unwrap())
                .collect::<Vec<_>>();
            let count = counts.entry(partition).or_insert(0usize);
            if *count < 5 {
                probes.push(p);
                *count += 1
            }
        }
    }
    let mut future = vec![];
    for w in challenges {
        future.push(predict(rows, &question(w, future_digits, 0))?);
    }
    let readings = collect(&probes, envs)?;
    let answers = collect(&future, envs)?;
    Ok(Panel {
        probes,
        readings,
        future,
        answers,
    })
}
pub(super) fn indistinguishable(panel: &Panel) -> Vec<(usize, usize)> {
    pairs(panel.readings.len())
        .filter(|&(a, b)| {
            panel.readings[a] == panel.readings[b] && panel.answers[a] != panel.answers[b]
        })
        .collect()
}

// Infer how to regenerate a missing question from fragments in memory.
// The overlap width is obtained from a witnessed disagreement, not a
// schedule of hand-assigned experiments.
#[derive(Serialize)]
pub struct Splice {
    pub episodes: (usize, usize),
    pub fragments: (String, String),
    pub shared: usize,
    pub witness: String,
    pub answers: (String, String),
}
pub(super) fn invent(
    panel: &Panel,
    atoms: &BTreeSet<String>,
) -> Result<(Vec<Splice>, BTreeSet<String>)> {
    let mut evidence = vec![];
    let mut words = BTreeSet::new();
    for (a, b) in indistinguishable(panel) {
        let mut operator = None;
        'search: for (i, q) in panel.future.iter().enumerate() {
            if panel.answers[a][i] == panel.answers[b][i] {
                continue;
            }
            let w = shape(&q.expression)?;
            for l in atoms.iter().filter(|s| w.starts_with(s.as_str())) {
                for r in atoms.iter().filter(|s| w.ends_with(s.as_str())) {
                    if l.len() + r.len() < w.len() || l.len() >= w.len() || r.len() >= w.len() {
                        continue;
                    }
                    let shared = l.len() + r.len() - w.len();
                    operator = Some(Splice {
                        episodes: (a, b),
                        fragments: (l.clone(), r.clone()),
                        shared,
                        witness: q.expression.clone(),
                        answers: (panel.answers[a][i].clone(), panel.answers[b][i].clone()),
                    });
                    break 'search;
                }
            }
        }
        let op = operator.context("cannot express missing operation")?;
        for l in atoms {
            for r in atoms {
                if r.len() > op.shared && l.ends_with(&r[..op.shared]) {
                    words.insert(format!("{}{}", l, &r[op.shared..]));
                }
            }
        }
        evidence.push(op);
    }
    ensure!(!words.is_empty(), "no evidence of an observation gap");
    Ok((evidence, words))
}

pub(super) fn transfer(
    rows: &[Study],
    envs: &mut [impl Teacher],
    source: &Panel,
    plans: &[&Plan],
    words: &BTreeSet<String>,
) -> Result<Panel> {
    let mut probes = vec![];
    for p in plans {
        for &i in p.iter() {
            let w = shape(&source.probes[i].expression)?;
            probes.push(predict(
                rows,
                &question(&w, &[307, 149, 71, 31, 13], i % 5),
            )?);
        }
    }
    let future = words
        .iter()
        .map(|w| predict(rows, &question(w, &[181, 79, 37, 17], 0)))
        .collect::<Result<Vec<_>>>()?;
    let readings = collect(&probes, envs)?;
    let answers = collect(&future, envs)?;
    Ok(Panel {
        probes,
        readings,
        future,
        answers,
    })
}
