//! Reveal the names only after all assignments have been committed.
//! The holdout never votes on a permutation, a scale or an operating point.
use super::*;
use observer::{NAMES, Output, Prediction};
use serde_json::Value;
use std::io::BufRead;
const CAUSES: [&str; K] = ["A", "B", "C", "D", "N"];
const N: usize = 4;
type Matrix = [[usize; K]; K];
fn identity() -> [usize; K] {
    std::array::from_fn(|i| i)
}
fn cause(t: &Truth) -> Fallible<usize> {
    CAUSES
        .iter()
        .position(|&s| s == t.condition)
        .ok_or_else(|| "unknown truth".into())
}
fn alignment(m: &Matrix) -> [usize; K] {
    fn walk(m: &Matrix, p: &mut [usize; K], i: usize, best: &mut (usize, [usize; K])) {
        if i == K {
            let score = (0..K).map(|k| m[p[k]][k]).sum();
            if score > best.0 {
                *best = (score, *p);
            }
            return;
        }
        for k in i..K {
            p.swap(i, k);
            walk(m, p, i + 1, best);
            p.swap(i, k);
        }
    }
    let mut best = (0, identity());
    walk(m, &mut identity(), 0, &mut best);
    best.1
}
fn ratio(a: usize, b: usize) -> Option<f64> {
    (b != 0).then(|| a as f64 / b as f64)
}
fn ari(m: &Matrix) -> Option<f64> {
    let pairs = |x: usize| (x * x.saturating_sub(1) / 2) as f64;
    let n = pairs(m.iter().flatten().sum());
    if n == 0. {
        return None;
    }
    let same: f64 = m.iter().flatten().map(|&x| pairs(x)).sum();
    let a: f64 = m.iter().map(|r| pairs(r.iter().sum())).sum();
    let b: f64 = (0..K).map(|j| pairs(m.iter().map(|r| r[j]).sum())).sum();
    let expected = a * b / n;
    let denom = (a + b) * 0.5 - expected;
    (denom > 0.).then(|| (same - expected) / denom)
}
struct Row {
    seed: u64,
    domain: String,
    branch: String,
    true_id: usize,
    correct: [usize; 2],
    modified: usize,
    receipts: usize,
    intervention: Value,
    guesses: Vec<(usize, f64)>,
}
fn metrics(rows: &[&Row], mode: usize) -> Value {
    let mut m = [[0; K]; K];
    let mut selective = [[0; K]; K];
    for row in rows {
        let (j, margin) = row.guesses[mode];
        m[row.true_id][j] += 1;
        if margin >= 0.2 {
            selective[row.true_id][j] += 1;
        }
    }
    let diag = |m: &Matrix| (0..K).map(|j| m[j][j]).sum::<usize>();
    let n = rows.len();
    let normal = m[N].iter().sum::<usize>();
    let decided = selective.iter().flatten().sum::<usize>();
    let normal_decided = selective[N].iter().sum::<usize>();
    let per_class = identity().map(|i| ratio(m[i][i], m[i].iter().sum()));
    let alarms = normal - m[N][N];
    let missed = (0..N).map(|i| m[i][N]).sum::<usize>();
    json!({"n":n,"confusion":m,"correct":diag(&m),"accuracy":ratio(diag(&m),n),
        "adjusted_rand":ari(&m),"recall":per_class,"alarms_on_normal":alarms,
        "normal_fpr":ratio(alarms,normal),"fault_accuracy":ratio(diag(&m)-m[N][N],n-normal),
        "fault_as_normal":missed,"alarm_recall":ratio(n-normal-missed,n-normal),
        "selective":{"decided":decided,"unknown":n-decided,"coverage":ratio(decided,n),
            "correct":diag(&selective),"accuracy_if_decided":ratio(diag(&selective),decided),
            "alarms_on_normal":normal_decided-selective[N][N],"unknown_normal":normal-normal_decided,
            "normal_fpr_if_decided":ratio(normal_decided-selective[N][N],normal_decided),
            "confusion":selective}})
}
fn no_receipt(mut w: Window) -> Vec<[Observation; 2]> {
    for o in w.pairs.iter_mut().flatten() {
        o.observed = 0;
    }
    w.pairs.to_vec()
}
fn verify_block(rows: &[(Truth, Window, &Prediction)]) -> Fallible<()> {
    let mut found = BTreeSet::new();
    for (t, _, _) in rows {
        found.insert(cause(t)?);
    }
    if found.len() != K || rows.len() != K {
        return Err("incomplete matched block".into());
    }
    let find = |id: usize| rows.iter().find(|r| r.0.condition == CAUSES[id]).unwrap();
    let (natural, base, pred) = find(N);
    for (t, w, _) in rows {
        if t.inputs != natural.inputs
            || t.branch != natural.branch
            || t.domain != natural.domain
            || t.inputs.len() != WINDOW
            || t.inputs.iter().collect::<BTreeSet<_>>().len() != WINDOW
        {
            return Err("unmatched cases".into());
        }
        let mut counts = [0; 2];
        let mut changes = 0;
        let mut modified = 0;
        for (x, y) in w.pairs.iter().zip(&base.pairs) {
            if x[0].observed != y[0].observed
                || (t.condition != "C" && x[1].observed != y[1].observed)
                || (t.condition == "A" && x[0] != y[0])
            {
                return Err("unexpected intervention".into());
            }
            for j in 0..2 {
                counts[j] += usize::from(x[j].emitted == Some(x[j].observed));
            }
            changes += usize::from(x[0].observed != x[1].observed);
            modified += usize::from(x[1].emitted != y[1].emitted);
        }
        if counts != t.correct || changes != t.changed_receipts || modified != t.modified_answers {
            return Err("incorrect hidden statistics".into());
        }
    }
    let (_, env, c) = find(2);
    if no_receipt(base.clone()) != no_receipt(env.clone()) || pred.choices[3] != c.choices[3] {
        return Err("environment leaked outside feedback".into());
    }
    Ok(())
}
fn read_batch(
    dir: &Path,
    seed: u64,
    held: bool,
    preds: &[Prediction],
    out: &Output,
) -> Fallible<Vec<Truth>> {
    let name = format!("{}-{seed}.jsonl", if held { "hold" } else { "learn" });
    let lines = |folder: &str| -> Fallible<_> {
        Ok(std::io::BufReader::new(fs::File::open(dir.join(folder).join(&name))?).lines())
    };
    let mut obs = lines("observations")?;
    let mut hidden = lines("sealed")?;
    let mut blocks: BTreeMap<usize, Vec<_>> = BTreeMap::new();
    let mut keys = vec![];
    for pred in preds {
        let s = obs.next().ok_or("missing observation")??;
        let t: Truth = serde_json::from_str(&hidden.next().ok_or("missing key")??)?;
        if hash(s.as_bytes()) != t.digest
            || pred.digest != t.digest
            || t.seed != seed
            || t.block >= BLOCKS_PER_SEED
            || pred.choices.len() != NAMES.len()
            || out.models.len() != NAMES.len()
        {
            return Err("blind batch mismatch".into());
        }
        let w: Window = serde_json::from_str(&s)?;
        let x = observer::features(&w);
        for (m, c) in out.models.iter().zip(&pred.choices) {
            let expected = m.predict(&x);
            if c.cluster != expected.cluster
                || !c.margin.is_finite()
                || (c.margin - expected.margin).abs() > 1e-10
            {
                return Err("prediction mismatch".into());
            }
        }
        keys.push(t.clone());
        blocks.entry(t.block).or_default().push((t, w, pred));
    }
    if obs.next().is_some() || hidden.next().is_some() || blocks.len() != BLOCKS_PER_SEED {
        return Err("incomplete batch".into());
    }
    for block in blocks.values() {
        verify_block(block)?;
    }
    Ok(keys)
}
pub(super) fn run(
    dir: &Path,
    pred: &Path,
    personal: bool,
    prior: Option<(&Path, &Path, usize)>,
) -> Fallible<()> {
    let n = if personal { ROWS } else { 2 * ROWS };
    let mut original_scores = Vec::new();
    let mut paired = [[[0usize; 2]; 2]; K];
    let mut rows = vec![];
    let mut report = json!({"labels":CAUSES,"blocks_checked":SEEDS.len()*2*BLOCKS_PER_SEED,
        "heldout_pairs_without_feedback_identical":SEEDS.len()*BLOCKS_PER_SEED});
    for seed in SEEDS {
        let raw = fs::read(pred.join(format!("{seed}.json")))?;
        let out: Output = serde_json::from_slice(&raw)?;
        if out.rows.len() != n + ROWS {
            return Err("prediction count".into());
        }
        let mut counts = [[[0; K]; K]; NAMES.len()];
        for (j, s) in SEEDS
            .into_iter()
            .filter(|&s| (s == seed) == personal)
            .enumerate()
        {
            let reference = &out.rows[j * ROWS..(j + 1) * ROWS];
            for (t, p) in read_batch(dir, s, false, reference, &out)?
                .iter()
                .zip(reference)
            {
                for (m, c) in counts.iter_mut().zip(&p.choices) {
                    m[cause(t)?][c.cluster] += 1;
                }
            }
        }
        let maps = counts.each_ref().map(alignment);
        let mut info = json!({"sha256":hash(&raw)});
        for (i, mode) in NAMES.iter().enumerate() {
            info[*mode] = json!({"development":counts[i],"naming":maps[i].map(|v|CAUSES[v])});
        }
        report["frozen"][seed.to_string()] = info;
        let blind = &out.rows[n..];
        let trials = read_batch(dir, seed, true, blind, &out)?;
        if let Some((source, prior_pred, count)) = prior {
            if ![4, 6, 8].contains(&count) {
                return Err("bad size".into());
            }
            let prev: Output = policy::read(&prior_pred.join(format!("{seed}.json")))?;
            if prev.models != out.models
                || prev.rows.len() != out.rows.len()
                || prev.rows[..n]
                    .iter()
                    .zip(&out.rows)
                    .any(|(a, b)| a.digest != b.digest || a.choices != b.choices)
            {
                return Err("frozen reference or centroids changed".into());
            }
            let old = &prev.rows[n..];
            let first = read_batch(source, seed, true, old, &prev)?;
            let input = |d: &Path| -> Fallible<Vec<Window>> {
                let s = fs::read_to_string(d.join(format!("observations/hold-{seed}.jsonl")))?;
                Ok(s.lines()
                    .map(serde_json::from_str)
                    .collect::<Result<Vec<_>, _>>()?)
            };
            let before = input(source)?;
            let after = input(dir)?;
            for (i, (a, b)) in first.iter().zip(&trials).enumerate() {
                let prefix = if a.domain == "extended" {
                    WINDOW - count
                } else {
                    WINDOW
                };
                if a.intervention != b.intervention
                    || a.branch != b.branch
                    || a.domain != b.domain
                    || a.block != b.block
                    || a.condition != b.condition
                    || a.inputs[..prefix] != b.inputs[..prefix]
                    || before[i].pairs[..prefix] != after[i].pairs[..prefix]
                    || a.inputs.iter().zip(&b.inputs).any(|(x, y)| x[1] != y[1])
                    || a.inputs[prefix..].iter().any(|x| b.inputs.contains(x))
                {
                    return Err("panel mismatch".into());
                }
                if prefix < WINDOW {
                    let label = cause(a)?;
                    let hit = |p: &Prediction| usize::from(maps[0][p.choices[0].cluster] == label);
                    paired[label][hit(&old[i])][hit(&blind[i])] += 1;
                }
                original_scores.push(a.correct);
            }
        }
        for (t, p) in trials.into_iter().zip(blind) {
            rows.push(Row {
                seed,
                true_id: cause(&t)?,
                domain: t.domain,
                branch: t.branch,
                correct: t.correct,
                intervention: t.intervention,
                modified: t.modified_answers,
                receipts: t.changed_receipts,
                guesses: p
                    .choices
                    .iter()
                    .zip(&maps)
                    .map(|(c, m)| (m[c.cluster], c.margin))
                    .collect(),
            });
        }
    }
    let all: Vec<_> = rows.iter().collect();
    for (i, name) in NAMES.iter().enumerate() {
        report["tests"][*name] = metrics(&all, i);
    }
    let group = |filter: &dyn Fn(&Row) -> bool| {
        metrics(&rows.iter().filter(|r| filter(r)).collect::<Vec<_>>(), 0)
    };
    if let Some((_, _, small)) = prior {
        let improved = |r: &&Row, x: &[usize; 2]| r.true_id == N && x[1] > x[0];
        let kept: Vec<_> = rows
            .iter()
            .zip(&original_scores)
            .filter(|(r, x)| improved(r, x))
            .map(|(r, _)| r)
            .collect();
        let extended: Vec<_> = kept
            .iter()
            .copied()
            .filter(|r| r.domain == "extended")
            .collect();
        report["paired"] = json!({"small":small,"originally_improved":metrics(&kept,0),
            "extended_originally_improved":metrics(&extended,0),
            "extended_correctness_before_by_after":paired});
    }
    for seed in SEEDS {
        report["seed"][seed.to_string()] = group(&|r| r.seed == seed);
    }
    for g in ["near", "extended", "located", "random"] {
        report["subset"][g] = group(&|r| r.domain == g || r.branch == g);
    }
    for (i, name) in ["declined", "unchanged", "improved"]
        .into_iter()
        .enumerate()
    {
        let cmp = [
            std::cmp::Ordering::Less,
            std::cmp::Ordering::Equal,
            std::cmp::Ordering::Greater,
        ][i];
        report["natural"][name] =
            group(&|r| r.true_id == N && r.correct[1].cmp(&r.correct[0]) == cmp);
    }
    for (i, c) in CAUSES.iter().enumerate() {
        let set: Vec<_> = rows.iter().filter(|r| r.true_id == i).collect();
        let stable = group(&|r| r.true_id == i && r.modified == 0 && r.receipts == 0);
        report["effects"][*c] = json!({"prior_correct":set.iter().map(|r|r.correct[0]).sum::<usize>(),
            "now_correct":set.iter().map(|r|r.correct[1]).sum::<usize>(),"items":set.len()*WINDOW,
            "changed_emissions":set.iter().map(|r|r.modified).sum::<usize>(),
            "changed_receipts":set.iter().map(|r|r.receipts).sum::<usize>(),
            "no_observable_answer_or_receipt_change_vs_normal":stable,
            "with_effect":group(&|r|r.true_id==i&&(r.modified>0||r.receipts>0))});
    }
    for (id, key, levels) in [
        (0, "amplitude", [json!(0.18), json!(0.45)]),
        (1, "fraction", [json!(0.85), json!(1.0)]),
        (2, "partial", [json!(true), json!(false)]),
    ] {
        for v in levels {
            report["strength"][format!("{key}={v}")] =
                group(&|r| r.true_id == id && r.intervention[key] == v);
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_align_to_reference_only() {
        let mut m = [[0; K]; K];
        for i in 0..K {
            m[(i + 2) % K][i] = 10;
        }
        assert_eq!(alignment(&m), [2, 3, 4, 0, 1]);
        assert_eq!(ari(&m), Some(1.));
        assert_eq!(ari(&[[0; K]; K]), None);
    }
    #[test]
    fn no_extra_observation_fields() {
        let write = Write {
            scale: 1.,
            codes: [0; 32],
        };
        let mut o =
            json!({"raw":0.,"observed":1,"emitted":0,"write":write,"probes":[write,write,write]});
        assert!(serde_json::from_value::<Observation>(o.clone()).is_ok());
        o["condition"] = json!("A");
        assert!(serde_json::from_value::<Observation>(o).is_err());
    }
}
