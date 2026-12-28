//! The only post-commit consumer of the ground truth.
use super::*;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

struct Case {
    key: Key,
    c: Commit,
}
fn fault(c: &Case) -> bool {
    matches!(c.key.condition.as_str(), "weak" | "strong")
}
fn rank(level: &Level, row: usize) -> usize {
    if level.lead <= 1. {
        return 32;
    }
    level.ranking.iter().position(|&j| j == row).unwrap() + 1
}
fn rate(a: usize, b: usize) -> Option<f64> {
    (b > 0).then(|| a as f64 / b as f64)
}
fn load_cases(root: &Path) -> Fallible<Vec<Case>> {
    let mut rows = vec![];
    let mut blocks: BTreeMap<_, (Vec<usize>, u64, usize, BTreeSet<String>)> = BTreeMap::new();
    for seed in [11, 23, 37] {
        let dir = root.join(seed.to_string());
        let bank: Vec<Prior> = policy::read(&dir.join("bank.json"))?;
        let mut train = BTreeSet::new();
        for line in BufReader::new(fs::File::open(dir.join("past.jsonl"))?).lines() {
            let p: learn::Past = serde_json::from_str(&line?)?;
            if p.ids.len() != 34
                || p.real.len() != 8
                || p.later.len() != 16
                || p.real
                    .iter()
                    .chain(&p.later)
                    .map(|x| x.id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    != 24
                || p.later.iter().any(|x| p.ids.contains(&x.id))
            {
                return Err("review contamination".into());
            }
            train.extend(p.ids);
            train.extend(p.later.iter().map(|o| o.id));
        }
        let mut keys = BufReader::new(fs::File::open(dir.join("key.jsonl"))?).lines();
        for line in BufReader::new(fs::File::open(dir.join("decisions.jsonl"))?).lines() {
            let text = line?;
            let c: Commit = serde_json::from_str(&text)?;
            let key: Key = serde_json::from_str(&keys.next().ok_or("missing key")??)?;
            if hash(text.as_bytes()) != key.digest
                || key.seed != seed
                || key.row >= 32
                || key.wave >= 2
                || c.choices.len() != ARMS.len()
                || c.ids.len() != 34
                || c.ids.iter().any(|j| train.contains(j))
                || c.ids.iter().collect::<BTreeSet<_>>().len() != 34
            {
                return Err("invalid trial".into());
            }
            let group = blocks
                .entry((seed, key.wave, key.branch.clone(), key.block))
                .or_insert_with(|| (c.ids.clone(), c.lottery, key.row, BTreeSet::new()));
            if group.0 != c.ids
                || group.1 != c.lottery
                || group.2 != key.row
                || !group.3.insert(key.condition.clone())
            {
                return Err("unmatched interventions".into());
            }
            let mut union = BTreeSet::new();
            for p in &c.choices {
                if p.levels.len() != 7 || p.levels.last().unwrap().chosen.is_some() {
                    return Err("bad steps".into());
                }
                let mut used = BTreeSet::from([c.ids[0], c.ids[1]]);
                for step in &p.levels[..6] {
                    let id = step.chosen.ok_or("missing action")?;
                    if !c.ids.contains(&id) || !used.insert(id) {
                        return Err("invalid test".into());
                    }
                }
                if p.levels[0].ranking != c.choices[0].levels[0].ranking {
                    return Err("different starting evidence".into());
                }
                union.extend(used);
            }
            if c.outcomes.len() != union.len()
                || c.outcomes
                    .iter()
                    .any(|o| o.feedback != bank[o.id].feedback || !union.remove(&o.id))
            {
                return Err("mismatched experimental receipts".into());
            }
            rows.push(Case { key, c });
        }
        if keys.next().is_some() {
            return Err("unconsumed labels".into());
        }
    }
    if blocks.len() != 384 || blocks.values().any(|b| b.3.len() != 4) {
        return Err("incomplete experiment".into());
    }
    Ok(rows)
}
fn metrics(rows: &[&Case], methods: std::ops::Range<usize>, at: usize) -> Value {
    let mut n = 0;
    let (
        mut correct,
        mut three,
        mut accept,
        mut ok,
        mut regressed,
        mut gained,
        mut ranks,
        mut mrr,
        mut up,
        mut helpful,
        mut wrong,
        mut reject_ok,
    ) = (0, 0, 0, 0, 0, 0, 0, 0., 0, 0, 0, 0);
    let mut earlier = 0;
    let mut avg_value = 0.;
    for r in rows {
        for method in methods.clone() {
            let p = &r.c.choices[method];
            let s = &p.levels[at];
            n += 1;
            avg_value += s.predicted_value;
            if at == 6 {
                accept += p.enough as usize;
            }
            if !fault(r) {
                continue;
            }
            let a = rank(&p.levels[0], r.key.row);
            let k = rank(s, r.key.row);
            earlier += a;
            ranks += k;
            mrr += 1. / k as f64;
            correct += usize::from(k == 1);
            three += usize::from(k <= 3);
            regressed += usize::from(a == 1 && k > 1);
            gained += usize::from(a > 1 && k == 1);
            if at == 6 {
                ok += usize::from(k == 1 && p.enough);
                reject_ok += usize::from(k == 1 && !p.enough);
            }
            for pair in p.levels[..=at].windows(2) {
                if pair[1].predicted_value > pair[0].predicted_value {
                    up += 1;
                    let r0 = rank(&pair[0], r.key.row);
                    let r1 = rank(&pair[1], r.key.row);
                    helpful += usize::from(r1 < r0);
                    wrong += usize::from(r1 > r0);
                }
            }
        }
    }
    let mut v = json!({"windows":rows.len(),"draws":n,"mean_value":avg_value/n.max(1) as f64});
    if at == 6 {
        v["decision"] = json!({"named":accept,"unknown":n-accept,"coverage":rate(accept,n)});
    }
    if rows.first().is_some_and(|c| fault(c)) {
        v["rank"] = json!({"first":correct,"top1":rate(correct,n),"top3":rate(three,n),"mrr":mrr/n as f64,
        "net_competitors_passed":(earlier as f64-ranks as f64)/n as f64,
        "gained_first":gained,"lost_first":regressed,"value_up":up,"rank_improved_given_up":helpful,"rank_worsened_given_up":wrong});
        if at == 6 {
            v["decision"] = json!({"named":accept,"coverage":rate(accept,n),"unknown":n-accept,
                "correct":ok,"wrong":accept-ok,"named_correct_fraction":rate(ok,accept),"hit":rate(ok,n),
                "unknown_would_have_been_right":reject_ok,"unknown_accuracy":rate(reject_ok,n-accept)});
        }
    }
    v
}

fn paired(rows: &[&Case], methods: std::ops::Range<usize>) -> Value {
    let (mut wins, mut losses, mut start, mut changed, mut sets) = (0, 0, 0, 0, 0);
    let mut pairs = BTreeMap::new();
    for &r in rows {
        let actions = |i: usize| {
            r.c.choices[i]
                .levels
                .iter()
                .filter_map(|l| l.chosen)
                .collect::<Vec<_>>()
        };
        let right = |i: usize| rank(&r.c.choices[i].levels[6], r.key.row) == 1;
        let a = actions(0);
        for i in methods.clone() {
            let mut b = actions(i);
            start += usize::from(a[0] != b[0]);
            changed += usize::from(a != b);
            let mut alt = a.clone();
            alt.sort_unstable();
            b.sort_unstable();
            sets += usize::from(alt != b);
            wins += usize::from(right(0) && !right(i));
            losses += usize::from(!right(0) && right(i));
            *pairs
                .entry((r.key.seed, r.key.wave, &r.key.branch, r.key.block))
                .or_insert(0.) +=
                (f64::from(right(0)) - f64::from(right(i))) / methods.len() as f64;
        }
    }
    let n = methods.len() * rows.len();
    let groups = pairs.len();
    // Resample joint strong/weak observations, keeping all random replicates together.
    let scores = pairs.into_values().collect::<Vec<_>>();
    let mut rng = SplitMix64::new(5308812);
    let mut deltas = (0..3000)
        .map(|_| {
            (0..groups)
                .map(|_| scores[rng.next_u64() as usize % groups])
                .sum::<f64>()
                / rows.len() as f64
        })
        .collect::<Vec<_>>();
    deltas.sort_by(f64::total_cmp);
    json!({"blocks":groups,"comparisons":n,"only_learned":wins,"only_reference":losses,
        "delta":(wins as f64-losses as f64)/n as f64,"block_interval":[deltas[75],deltas[2924]],
        "different_first":start,"different_order_or_set":changed,"different_set":sets})
}
fn auc(mut items: Vec<(f64, bool)>) -> Option<f64> {
    items.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut neg, mut wins, mut start) = (0, 0., 0);
    while start < items.len() {
        let mut end = start + 1;
        while end < items.len() && items[end].0 == items[start].0 {
            end += 1;
        }
        let pos = items[start..end].iter().filter(|x| x.1).count();
        let others = end - start - pos;
        wins += pos as f64 * (neg as f64 + 0.5 * others as f64);
        neg += others;
        start = end;
    }
    (neg != 0 && neg != items.len()).then(|| wins / (neg * (items.len() - neg)) as f64)
}
fn evidence(rows: &[&Case], i: usize) -> Value {
    let mut trust = vec![];
    let mut lead = vec![];
    let mut changes = vec![];
    let (mut up, mut down, mut spoil, mut pos, mut neg) = (0, 0, 0, 0, 0);
    for &r in rows {
        let p = &r.c.choices[i];
        let end = &p.levels[6];
        let correct = fault(r) && rank(end, r.key.row) == 1;
        trust.push((end.reliability, correct));
        lead.push((end.lead, correct));
        if !fault(r) {
            continue;
        }
        for w in p.levels.windows(2) {
            let before = rank(&w[0], r.key.row);
            let after = rank(&w[1], r.key.row);
            if before == after {
                continue;
            }
            let gain = w[1].predicted_value - w[0].predicted_value;
            changes.push((gain, after < before));
            if gain > 0. {
                up += 1;
                pos += usize::from(after < before);
                spoil += usize::from(before == 1);
            } else {
                down += 1;
                neg += usize::from(after > before);
            }
        }
    }
    json!({"trust_auc":auc(trust),"lead_auc":auc(lead),"changed_rank_gain_auc":auc(changes),
        "up":up,"up_and_improved":pos,"up_but_lost_first":spoil,"not_up":down,"not_up_and_worse":neg})
}
pub(super) fn score(root: &Path) -> Fallible<()> {
    let cases = load_cases(root)?;
    let arms = [
        ("learned", 0..1),
        ("early", 1..2),
        ("shuffled", 2..3),
        ("prior_only", 3..4),
        ("random", 4..9),
    ];
    let mut out = json!({"windows":cases.len(),"arms":ARMS});
    let faults = cases.iter().filter(|c| fault(c)).collect::<Vec<_>>();
    let all = cases.iter().collect::<Vec<_>>();
    let mut groups = vec![("damage".to_string(), faults.clone())];
    for k in ["weak", "strong", "growth", "still"] {
        groups.push((
            k.into(),
            cases.iter().filter(|r| r.key.condition == k).collect(),
        ));
    }
    groups.push((
        "improved".into(),
        cases
            .iter()
            .filter(|r| r.key.condition == "growth" && r.key.growth)
            .collect(),
    ));
    groups.push((
        "hard_growth".into(),
        cases
            .iter()
            .filter(|r| r.key.condition == "growth" && r.key.hard)
            .collect(),
    ));
    groups.push((
        "silent".into(),
        faults.iter().copied().filter(|r| r.key.silent).collect(),
    ));
    groups.push((
        "hard_damage".into(),
        faults.iter().copied().filter(|r| r.key.hard).collect(),
    ));
    for s in [11, 23, 37] {
        groups.push((
            format!("seed_{s}"),
            faults.iter().copied().filter(|r| r.key.seed == s).collect(),
        ));
    }
    for j in 0..2 {
        groups.push((
            format!("wave_{}", j + 1),
            faults.iter().copied().filter(|r| r.key.wave == j).collect(),
        ));
    }
    for b in ["located", "random"] {
        groups.push((
            format!("branch_{b}"),
            faults
                .iter()
                .copied()
                .filter(|r| r.key.branch == b)
                .collect(),
        ));
    }
    for (k, rows) in groups {
        for (name, arm) in &arms {
            out["groups"][&k][*name] = metrics(&rows, arm.clone(), 6);
            if *name != "learned" && rows.first().is_some_and(|r| fault(r)) {
                out["paired"][&k][*name] = paired(&rows, arm.clone());
            }
        }
    }
    for (name, arm) in &arms {
        out["curve"][*name] = Value::Array(
            (0..=6)
                .map(|at| metrics(&faults, arm.clone(), at))
                .collect(),
        );
    }
    for (name, i) in [("learned", 0), ("early", 1)] {
        out["evidence"][name] = json!({"all":evidence(&all,i),"damage":evidence(&faults,i)});
    }
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

#[path = "contrast.rs"]
pub(super) mod contrast;

#[path = "audit.rs"]
pub(super) mod audit;
