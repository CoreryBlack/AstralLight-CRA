//! Offline scoring. The observer has already committed all public transcripts.
use super::*;
use serde_json::Value;
const SEEDS: [u64; 3] = [11, 23, 37];
const GROUPS: [(&str, usize, usize); 3] = [("active", 0, 1), ("open", 1, 2), ("random", 2, 5)];
struct Record {
    t: Private,
    x: Trial,
}
fn read(root: &Path) -> Fallible<Vec<Record>> {
    let mut out: Vec<Record> = vec![];
    let mut blocked: BTreeMap<(u64, String, usize), BTreeMap<String, usize>> = BTreeMap::new();
    for seed in SEEDS {
        let lines = |file: &str| -> Fallible<_> {
            Ok(BufReader::new(fs::File::open(root.join(seed.to_string()).join(file))?).lines())
        };
        let mut keys = lines("key.jsonl")?;
        let mut cases = 0;
        for line in lines("trace.jsonl")? {
            let s = line?;
            let t: Private = serde_json::from_str(&keys.next().ok_or("missing key")??)?;
            let x: Trial = serde_json::from_str(&s)?;
            if t.digest != hash(s.as_bytes())
                || t.seed != seed
                || t.row >= 32
                || t.block >= 32
                || x.methods.len() != 5
                || x.responses.len() != 5
                || x.start.memory.len() != SIZE
            {
                return Err("trial metadata mismatch".into());
            }
            let mut cache = BTreeMap::new();
            for (steps, answers) in x.methods.iter().zip(&x.responses) {
                let mut seen = BTreeSet::from([0, 1]);
                if steps.len() != 4
                    || answers.len() != 3
                    || steps[0].evidence != x.methods[0][0].evidence
                    || steps[3].next.is_some()
                {
                    return Err("unequal start or budget".into());
                }
                for (step, receipts) in steps.iter().zip(answers) {
                    let design = step.next.as_ref().ok_or("missing design")?;
                    for (q, obs) in design.pair.into_iter().zip(receipts) {
                        if q >= SIZE
                            || !seen.insert(q)
                            || cache.insert(q, obs).is_some_and(|r| r != obs)
                        {
                            return Err("different outcome or duplicate test".into());
                        }
                    }
                }
            }
            if blocked
                .entry((seed, t.branch.clone(), t.block))
                .or_default()
                .insert(t.kind.clone(), out.len())
                .is_some()
            {
                return Err("duplicate condition".into());
            }
            cases += 1;
            out.push(Record { t, x });
        }
        if keys.next().is_some() || cases != 480 {
            return Err("incomplete seed".into());
        }
    }
    if blocked.len() != SEEDS.len() * 96 {
        return Err("wrong block count".into());
    }
    for ((_, arm, _), map) in blocked {
        if arm == "focus" && map.contains_key("calibration") && map.len() == 1 {
            continue;
        }
        if map.len() != 7 {
            return Err("missing comparisons".into());
        }
        let n = &out[*map.get("natural").ok_or("no natural control")?];
        for name in [
            "natural", "still", "weak", "strong", "rule", "old", "missing",
        ] {
            let r = &out[*map.get(name).ok_or("missing arm")?];
            if n.t.hard != r.t.hard
                || n.t.op != r.t.op
                || n.t.row != r.t.row
                || n.x.start.lottery != r.x.start.lottery
                || n.x
                    .start
                    .memory
                    .iter()
                    .zip(&r.x.start.memory)
                    .any(|(a, b)| a.input != b.input)
            {
                return Err("control mismatch".into());
            }
            if !matches!(name, "old" | "missing") {
                if serde_json::to_vec(&n.x.start.memory)? != serde_json::to_vec(&r.x.start.memory)?
                {
                    return Err("history varies with damage".into());
                }
                for m in 1..5 {
                    if plan(&r.x, m) != plan(&n.x, m) {
                        return Err("nonadaptive control depends on outcomes".into());
                    }
                }
            }
        }
    }
    Ok(out)
}
fn plan(t: &Trial, m: usize) -> Vec<[usize; 2]> {
    t.methods[m]
        .iter()
        .filter_map(|s| s.next.as_ref().map(|d| d.pair))
        .collect()
}
fn max_score(s: &Step) -> f64 {
    s.evidence[..32]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
}
fn rank(s: &Step, row: usize) -> usize {
    // Use the worst tied rank.
    s.evidence[..32]
        .iter()
        .filter(|&&x| x >= s.evidence[row])
        .count()
}
fn damage(t: &Private) -> bool {
    matches!(t.kind.as_str(), "weak" | "strong")
}
fn rate(k: usize, n: usize) -> Option<f64> {
    (n > 0).then(|| k as f64 / n as f64)
}
fn summarize(rows: &[&Record], lo: usize, hi: usize, i: usize, cuts: &BTreeMap<u64, f64>) -> Value {
    let mut hits = [0; 6];
    let mut n = 0;
    let mut d = 0;
    for r in rows {
        for m in lo..hi {
            let s = &r.x.methods[m][i];
            let alarm = max_score(s) > cuts[&r.t.seed];
            n += 1;
            hits[0] += alarm as usize;
            hits[5] += (s.evidence[33] > max_score(s).max(s.evidence[32])) as usize;
            if damage(&r.t) {
                d += 1;
                let k = rank(s, r.t.row);
                hits[1] += (k == 1) as usize;
                hits[2] += (k <= 3) as usize;
                hits[3] += (alarm && k == 1) as usize;
                hits[4] += (alarm && k <= 3) as usize;
            }
        }
    }
    json!({"windows":rows.len(),"draws":n,"alarms":hits[0],"alarm":rate(hits[0],n),"top1":rate(hits[1],d),"top3":rate(hits[2],d),
        "flag_and_find":rate(hits[3],d),"flag_and_top3":rate(hits[4],d),"feedback_highest":rate(hits[5],n),
        "top1_count":hits[1],"flag_and_find_count":hits[3]})
}
fn selected(r: &Record, part: &str) -> bool {
    let t = &r.t;
    match part {
        "damage" => damage(t),
        "silent" => damage(t) && t.silent,
        "visible" => damage(t) && !t.silent,
        "growth" => t.kind == "natural" && t.now > t.before,
        "decline" => t.kind == "natural" && t.now < t.before,
        "hard_normal" => t.kind == "natural" && t.hard,
        "near_normal" => t.kind == "natural" && !t.hard,
        "hard_only" => t.kind == "still" && t.hard,
        "hard_fault" => damage(t) && t.hard,
        "near_fault" => damage(t) && !t.hard,
        "located_damage" => damage(t) && t.branch == "located",
        "random_damage" => damage(t) && t.branch == "random",
        _ => t.kind == part,
    }
}
fn measure(rows: &[Record], lo: usize, hi: usize, i: usize) -> Value {
    let mut cuts = BTreeMap::new();
    for seed in SEEDS {
        let mut clean = vec![];
        for r in rows
            .iter()
            .filter(|r| r.t.seed == seed && r.t.kind == "calibration")
        {
            for m in lo..hi {
                clean.push(max_score(&r.x.methods[m][i]));
            }
        }
        clean.sort_by(f64::total_cmp);
        cuts.insert(seed, clean[(clean.len() * 95).div_ceil(100) - 1]);
    }
    let mut result = json!({"cuts":cuts});
    for part in [
        "natural",
        "weak",
        "strong",
        "still",
        "old",
        "missing",
        "rule",
        "growth",
        "decline",
        "hard_normal",
        "near_normal",
        "hard_only",
        "damage",
        "hard_fault",
        "near_fault",
        "silent",
        "visible",
        "located_damage",
        "random_damage",
    ] {
        let subset: Vec<_> = rows.iter().filter(|r| selected(r, part)).collect();
        result[part] = summarize(&subset, lo, hi, i, &cuts);
        if matches!(part, "damage" | "natural") {
            for seed in SEEDS {
                let each = subset
                    .iter()
                    .copied()
                    .filter(|r| r.t.seed == seed)
                    .collect::<Vec<_>>();
                result["seeds"][seed.to_string()][part] = summarize(&each, lo, hi, i, &cuts);
            }
        }
    }
    result
}
fn paired(rows: &[Record], lo: usize, hi: usize) -> Value {
    let mut w = 0;
    let mut l = 0;
    let mut n = 0;
    for r in rows.iter().filter(|v| damage(&v.t)) {
        for m in lo..hi {
            let hit = |s: usize| rank(&r.x.methods[s][3], r.t.row) == 1;
            w += usize::from(hit(0) && !hit(m));
            l += usize::from(!hit(0) && hit(m));
            n += 1;
        }
    }
    json!({"n":n,"active_only":w,"control_only":l,"net":(w as f64-l as f64)/n as f64})
}
fn audit(rows: &[Record]) -> Value {
    let mut counter = BTreeMap::new();
    for r in rows.iter().filter(|r| r.t.kind == "natural") {
        counter.insert((r.t.seed, &r.t.branch, r.t.block), &r.x);
    }
    let mut result = json!({});
    for part in ["weak", "strong", "rule", "natural", "still"] {
        let mut changed = [0; 3];
        let mut adapts = [0; 3];
        let mut n = 0;
        for r in rows.iter().filter(|r| r.t.kind == part) {
            let ctrl = counter[&(r.t.seed, &r.t.branch, r.t.block)];
            let h = plan(&r.x, 0);
            let base = plan(ctrl, 0);
            let prior = plan(&r.x, 1);
            for j in 0..3 {
                changed[j] += usize::from(h[j] != base[j]);
                adapts[j] += usize::from(h[j] != prior[j]);
            }
            n += 1;
        }
        result[part] = json!({"n":n,"different_from_natural":changed,"different_from_open":adapts});
    }
    result
}
pub(super) fn score(p: &Path) -> Fallible<()> {
    let rows = read(p)?;
    let mut result = json!({"trials":rows.len(),"initial":measure(&rows,0,1,0),
        "selected":audit(&rows),"vs_random":paired(&rows,2,5),"vs_open":paired(&rows,1,2)});
    for (name, lo, hi) in GROUPS {
        for i in 1..4 {
            result[name][(2 * i + 2).to_string()] = measure(&rows, lo, hi, i);
        }
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
pub(super) fn views(p: &Path) -> Fallible<()> {
    let mut rows = read(p)?;
    let mut obs = vec![];
    for seed in SEEDS {
        let reader = BufReader::new(fs::File::open(
            p.join(seed.to_string()).join("views.jsonl"),
        )?);
        for line in reader.lines() {
            obs.push(serde_json::from_str::<views::Extra>(&line?)?);
        }
    }
    if rows.len() != obs.len() {
        return Err("unmatched observations".into());
    }
    let mut result = json!({});
    for (i, label) in ["q8", "mean", "slots", "projection", "peers", "share"]
        .iter()
        .enumerate()
    {
        if i >= obs[0].evidence[0][0].len() {
            break;
        }
        for (r, o) in rows.iter_mut().zip(&obs) {
            if o.digest != r.t.digest {
                return Err("unmatched trace".into());
            }
            for (j, steps) in r.x.methods.iter_mut().enumerate() {
                for (k, step) in steps.iter_mut().enumerate() {
                    step.evidence[..32].copy_from_slice(&o.evidence[j][k][i]);
                    // These scores are write-only; don't compare to the original receipt evidence.
                    step.evidence[32] = f64::NEG_INFINITY;
                    step.evidence[33] = f64::NEG_INFINITY;
                }
            }
        }
        result[*label] = json!({"initial":measure(&rows,0,1,0),"vs_random":paired(&rows,2,5),"vs_open":paired(&rows,1,2)});
        for (name, lo, hi) in GROUPS {
            for q in 1..4 {
                result[*label][name][(q * 2 + 2).to_string()] = measure(&rows, lo, hi, q);
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tied_scores_do_not_localize() {
        let mut s = Step {
            evidence: vec![0.; 34],
            next: None,
        };
        assert_eq!(rank(&s, 0), 32);
        s.evidence[32] = 999.;
        s.evidence[33] = 999.;
        assert_eq!(max_score(&s), 0.);
        s.evidence[21] = 1.;
        assert_eq!(rank(&s, 21), 1);
    }
}

fn lead(x: &[f64]) -> f64 {
    let mut pair = [0.0f64; 2];
    for &v in &x[..32] {
        if v > pair[0] {
            pair = [v, pair[0]];
        } else if v > pair[1] {
            pair[1] = v;
        }
    }
    pair[0] / pair[1].max(1e-15)
}
pub(super) fn risk(root: &Path) -> Fallible<()> {
    let mut rows = read(root)?;
    let mut idx = 0;
    let mut samples = vec![];
    for seed in SEEDS {
        let reader = BufReader::new(fs::File::open(
            root.join(seed.to_string()).join("views.jsonl"),
        )?);
        for line in reader.lines() {
            let o: views::Extra = serde_json::from_str(&line?)?;
            let r = rows.get_mut(idx).ok_or("extra scores")?;
            if r.t.digest != o.digest || o.evidence[0][3].len() != 6 {
                return Err("need matched fresh observation".into());
            }
            let proposals = r.x.methods[0].clone();
            for (m, steps) in r.x.methods.iter_mut().enumerate() {
                for (k, s) in steps.iter_mut().enumerate() {
                    let x = &o.evidence[m][k][4];
                    let mut v = x.to_vec();
                    v.sort_by(|a, b| b.total_cmp(a));
                    for (i, &a) in x.iter().enumerate() {
                        s.evidence[i] = a / v[1].max(1e-15);
                    }
                    s.evidence[32] = f64::NEG_INFINITY;
                    s.evidence[33] = f64::NEG_INFINITY;
                    if m == 0
                        && k == 3
                        && damage(&r.t)
                        && rank(s, r.t.row) == 1
                        && r.t.silent
                        && samples.len() < 3
                    {
                        samples.push(json!({"seed":seed,"row":r.t.row,"branch":r.t.branch,"block":r.t.block,
                            "digest":r.t.digest,"strength":r.t.kind,"first_over_second":lead(x),
                            "input":r.x.start.memory[..2].iter().map(|h|h.input).collect::<Vec<_>>(),
                            "steps":proposals.iter().take(3).map(|p|{
                                let d=p.next.as_ref().unwrap();json!({"pair":d.pair.map(|id|r.x.start.memory[id].input),"proposed_by_coordinate":d.witness,"utility":d.utility})
                            }).collect::<Vec<_>>() }));
                    }
                }
            }
            idx += 1;
        }
    }
    if idx != rows.len() {
        return Err("missing views".into());
    }
    let mut report = json!({"examples":samples});
    for (label, lo, hi) in GROUPS {
        report["calibrated"][label] = measure(&rows, lo, hi, 3);
        for t in [1.25, 1.5, 2., 3., 4., 8., 16.] {
            let cuts = SEEDS.map(|s| (s, t)).into_iter().collect();
            for part in [
                "natural",
                "damage",
                "weak",
                "strong",
                "growth",
                "hard_only",
                "old",
                "rule",
                "missing",
                "silent",
            ] {
                let subset: Vec<_> = rows.iter().filter(|r| selected(r, part)).collect();
                report["curve"][label][t.to_string()][part] = summarize(&subset, lo, hi, 3, &cuts);
            }
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
