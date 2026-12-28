//! V5.1 observational replay. The score function only receives the first
//! forward and a prior memory. Current receipts only reach the evaluator.
use super::*;
use serde_json::Value;
const FEATURES: [&str; 7] = [
    "current_boundary",
    "history_boundary",
    "old_integer",
    "raw_drift",
    "write_drift",
    "mismatched_raw",
    "mismatched_write",
];
const N: usize = FEATURES.len();
type Metrics = [f64; N];
#[derive(Clone)]
struct Signal {
    raw: f64,
    write: [f64; 32],
}
impl Signal {
    fn from_first(frame: &Frame) -> Self {
        let mut write = [0.; 32];
        for (x, y) in write.iter_mut().zip(frame.state.channels.values()) {
            *x = y;
        }
        Self {
            raw: frame.output,
            write,
        }
    }
}
struct Previous {
    signal: Signal,
    integer: i64,
}
fn scores(cur: &Signal, prev: &Previous, other: &Previous) -> Metrics {
    let boundary = |x: f64| (x - x.round()).abs();
    let distance = |v: &Signal| {
        cur.write
            .iter()
            .zip(&v.write)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    [
        boundary(cur.raw),
        boundary(prev.signal.raw),
        (cur.raw - prev.integer as f64).abs(),
        (cur.raw - prev.signal.raw).abs(),
        distance(&prev.signal),
        (cur.raw - other.signal.raw).abs(),
        distance(&other.signal),
    ]
}
#[derive(Default)]
struct MemoryCost {
    events: usize,
    frames: usize,
    rich: usize,
    bytes: u64,
    index: u64,
    times: Vec<u128>,
    open_ns: u128,
    on: u128,
    off: u128,
    err: f64,
    energy: f64,
}
struct Entry {
    review: prefix::Review,
    part: String,
    signal: Signal,
    emitted: Option<i64>,
    verified: bool,
    rich: bool,
}
impl MemoryCost {
    fn load(
        &mut self,
        root: &Path,
        s: &str,
        arm: &str,
        parent: Option<&str>,
    ) -> Fallible<(String, BTreeMap<Key, Entry>)> {
        let start = Instant::now();
        let mut reader = store::Reader::open(&root.join(s).join(arm))?;
        self.open_ns += start.elapsed().as_nanos();
        let meta = &reader.meta;
        if meta.seed != s
            || meta.arm != arm
            || meta.parent.as_deref() != parent
            || meta.events != meta.on_off_exact
            || meta.events != meta.v4_exact
        {
            return Err("invalid snapshot lineage".into());
        }
        self.events += meta.events;
        self.frames += meta.frames;
        self.rich += meta.rich;
        self.bytes += meta.bytes;
        self.index += meta.index_bytes;
        self.err += meta.quant_error;
        self.energy += meta.energy;
        self.on += meta.trace_ns;
        self.off += meta.control_ns;
        let mut keys: Vec<_> = reader.positions.keys().copied().collect();
        shuffle(&mut keys, &mut SplitMix64::new(77));
        let mut entries = BTreeMap::new();
        let mut rich = 0;
        let mut frames = 0;
        for q in keys {
            let start = Instant::now();
            let e = reader.get(q)?;
            self.times.push(start.elapsed().as_nanos());
            let first = &e.action.steps[0].frame;
            let full = first.state.slot_write.is_some();
            if e.forecast.to_bits() != first.output.to_bits()
                || first.input != (Input::Query { task: q, start: 0 })
            {
                return Err("invalid initial frame".into());
            }
            for (i, step) in e.action.steps.iter().enumerate() {
                if step.source.is_some_and(|v| v >= i)
                    || step.frame.state.slot_write.is_some() != full
                {
                    return Err("invalid prior reference or sample membership".into());
                }
                if let Role::Relation { link, .. } = step.role {
                    if link >= reader.meta.policy.links.len() {
                        return Err("bad relation index".into());
                    }
                }
            }
            rich += usize::from(full);
            frames += e.action.steps.len();
            let review = prefix::read(&e);
            let y = e.feedback.ok_or("missing benchmark receipt")?;
            if y.correct != (e.action.emitted == Some(y.observed))
                || y.source != "v4.arithmetic_environment"
            {
                return Err("receipt mismatch".into());
            }
            entries.insert(
                q,
                Entry {
                    review,
                    part: e.part,
                    signal: Signal::from_first(first),
                    emitted: e.action.emitted,
                    verified: y.correct,
                    rich: full,
                },
            );
        }
        if rich != reader.meta.rich || frames != reader.meta.frames {
            return Err("manifest count mismatch".into());
        }
        Ok((reader.meta.version, entries))
    }
    fn metrics(mut self) -> Value {
        self.times.sort_unstable();
        json!({"events":self.events,"frames":self.frames,"rich":self.rich,"jsonl_bytes":self.bytes,"index_bytes":self.index,
            "dense_state_bytes_reference":self.frames*(3*4*32+8)*8,"channel_relative_l2":(self.err/self.energy).sqrt(),
            "recorded_s":self.on as f64*1e-9,"plain_s":self.off as f64*1e-9,
            "open_and_verify_s":self.open_ns as f64*1e-9,"read_median_us":self.times[self.times.len()/2] as f64/1000.,
            "read_p95_us":self.times[self.times.len()*95/100] as f64/1000.})
    }
}
struct Case {
    seed: usize,
    arm: usize,
    part: String,
    key: Key,
    bad: bool,
    same: bool,
    rich: bool,
    metrics: Metrics,
    alarm: [bool; N],
}
fn cut(points: &[Case]) -> Fallible<Metrics> {
    let healthy: Vec<_> = points
        .iter()
        .filter(|x| x.part == "train" && !x.bad)
        .collect();
    if healthy.is_empty() {
        return Err("no healthy calibration rows".into());
    }
    Ok(std::array::from_fn(|j| {
        let mut v: Vec<_> = healthy.iter().map(|x| x.metrics[j]).collect();
        v.sort_by(f64::total_cmp);
        v[(v.len() * 95).div_ceil(100) - 1]
    }))
}
fn counts(points: &[&Case]) -> Value {
    let bad = points.iter().filter(|v| v.bad).count();
    let good = points.len() - bad;
    let mut value = json!({"n":points.len(),"regressed":bad,"maintained":good,
        "rich_regressions":points.iter().filter(|p|p.rich&&p.bad).count()});
    for (j, feature) in FEATURES.iter().enumerate() {
        let mut v: Vec<_> = points.iter().map(|p| (p.metrics[j], p.bad)).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Mann-Whitney U with half credit for equal scores.
        let (mut i, mut lower, mut twice) = (0, 0, 0);
        while i < v.len() {
            let mut k = i;
            let mut positive = 0;
            while k < v.len() && v[k].0 == v[i].0 {
                positive += usize::from(v[k].1);
                k += 1;
            }
            let negatives = k - i - positive;
            twice += positive * (2 * lower + negatives);
            lower += negatives;
            i = k;
        }
        let auc = (bad * good > 0).then(|| twice as f64 / (2 * bad * good) as f64);
        let tp = points.iter().filter(|p| p.bad && p.alarm[j]).count();
        let fp = points.iter().filter(|p| !p.bad && p.alarm[j]).count();
        value[*feature] = json!({"auc":auc,"tp":tp,"fp":fp,
            "recall":(bad>0).then(||tp as f64/bad as f64),"fpr":(good>0).then(||fp as f64/good as f64)});
    }
    value
}
const ARMS: [&str; 4] = ["uniform", "focus", "located", "random"];
pub(super) fn report(root: &Path, archive: Option<&Path>) -> Fallible<()> {
    let mut transitions = Vec::new();
    let mut cost = MemoryCost::default();
    let mut report = json!({});
    let mut held = vec![];
    let mut same_paths = vec![];
    let (mut previous_failure, mut improvement) = (0, 0);
    let mut random_counts = [0usize; 24];
    let mut coverage = 0;
    for seed in [11, 23, 37] {
        let s = &seed.to_string();
        let (version, parent) = cost.load(root, s, "parent", None)?;
        let mut donors = BTreeMap::<(String, i64), Vec<Key>>::new();
        let mut eligible = BTreeMap::new();
        for (&key, entry) in &parent {
            if entry.verified {
                donors
                    .entry((entry.part.clone(), key[1]))
                    .or_default()
                    .push(key);
                eligible.insert(
                    key,
                    Previous {
                        signal: entry.signal.clone(),
                        integer: entry.emitted.ok_or("missing confirmed action")?,
                    },
                );
            }
        }
        let mut other = BTreeMap::new();
        let mut rng = SplitMix64::new(3201 + seed as u64);
        for cohort in donors.values_mut() {
            shuffle(cohort, &mut rng);
            if cohort.len() > 1 {
                for (i, &key) in cohort.iter().enumerate() {
                    other.insert(key, cohort[(i + 1) % cohort.len()]);
                }
            }
        }
        // If only one known success exists in a split, use a different
        // confirmed training item from the same operation as a control.
        for &key in eligible.keys() {
            if !other.contains_key(&key) {
                let donor = eligible
                    .keys()
                    .copied()
                    .find(|k| k[1] == key[1] && *k != key && parent[k].part == "train")
                    .ok_or("no donor")?;
                other.insert(key, donor);
            }
        }
        let mut draws = vec![];
        let mut ids: Vec<_> = parent.keys().copied().collect();
        for _ in 0..24 {
            shuffle(&mut ids, &mut rng);
            draws.push(
                ids[..ids.len() / 4]
                    .iter()
                    .copied()
                    .collect::<BTreeSet<_>>(),
            );
        }
        // CPU is a numerical control, not another independent update.
        cost.load(root, s, "cpu", Some(&version))?;
        for (arm_index, arm) in ARMS.iter().enumerate() {
            let (_, cur) = cost.load(root, s, arm, Some(&version))?;
            if !parent.keys().eq(cur.keys()) {
                return Err("missing paired inputs".into());
            }
            for (k, past) in parent.iter().filter(|(_, e)| e.part != "train") {
                let now = &cur[k];
                if past.verified != now.verified {
                    transitions.push(json!({"input":k,"seed":seed,"arm":arm,"part":past.part,
                        "previous":past.emitted,"current":now.emitted,"previous_correct":past.verified,
                        "current_correct":now.verified, "same_first":revise(0,past.signal.raw)==revise(0,now.signal.raw)}));
                }
            }
            for (k, _) in parent
                .iter()
                .filter(|(_, e)| e.part != "train" && !e.verified)
            {
                previous_failure += 1;
                improvement += usize::from(cur[k].verified);
            }
            let mut cases = vec![];
            for (&key, past) in &eligible {
                let now = &cur[&key];
                if now.part != parent[&key].part {
                    return Err("cross-split match".into());
                }
                let metrics = scores(&now.signal, past, &eligible[&other[&key]]);
                let same = revise(0, past.signal.raw) == revise(0, now.signal.raw);
                if same && now.part != "train" {
                    if let Some(features) =
                        prefix::distances(&parent[&key].review, &now.review, metrics[3])
                    {
                        same_paths.push((!now.verified, features));
                    }
                }
                cases.push(Case {
                    seed,
                    arm: arm_index,
                    part: now.part.clone(),
                    key,
                    bad: !now.verified,
                    same,
                    rich: parent[&key].rich,
                    metrics,
                    alarm: [false; N],
                });
            }
            let threshold = cut(&cases)?;
            report["calibration"][s][*arm] = json!(threshold);
            for mut c in cases.into_iter().filter(|x| x.part != "train") {
                c.alarm = std::array::from_fn(|i| c.metrics[i] > threshold[i]);
                if c.bad {
                    coverage += usize::from(c.rich);
                    for (j, draw) in draws.iter().enumerate() {
                        random_counts[j] += usize::from(draw.contains(&c.key));
                    }
                }
                held.push(c);
            }
        }
    }
    let group =
        |pred: &dyn Fn(&Case) -> bool| counts(&held.iter().filter(|c| pred(c)).collect::<Vec<_>>());
    let near = |c: &Case| matches!(c.part.as_str(), "dev" | "test");
    report["features"] = json!(FEATURES);
    report["all"] = group(&|_| true);
    report["in_range"] = group(&near);
    report["out_of_range"] = group(&|c| !near(c));
    report["unchanged_first"] = group(&|c| c.same);
    report["supplement"] = json!({"matched_review":prefix::report(&same_paths),"previous_failure":previous_failure,"improved":improvement});
    for s in [11, 23, 37] {
        report["seeds"][s.to_string()] = group(&|c| c.seed == s);
        for (a, arm) in ARMS.iter().enumerate() {
            report["breakdown"][s.to_string()][*arm] = group(&|c| c.seed == s && c.arm == a);
        }
    }
    for part in eval::PARTS.into_iter().filter(|&v| v != "train") {
        report["parts"][part] = group(&|c| c.part == part);
    }
    report["retrieval"] = cost.metrics();
    if let Some(path) = archive {
        let mut file = fs::File::create_new(path)?;
        for v in transitions {
            writeln!(file, "{v}")?;
        }
    }
    report["sampling"] = json!({"priority_covered":coverage,"random_covered":random_counts,"random_mean":random_counts.iter().sum::<usize>() as f64/24.});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_scores_give_chance_and_empty_class_has_no_auc() {
        let case = |bad| Case {
            seed: 0,
            arm: 0,
            part: String::new(),
            key: [0; 3],
            bad,
            same: true,
            rich: false,
            metrics: [0.; N],
            alarm: [false; N],
        };
        let p = case(true);
        let q = case(false);
        assert_eq!(counts(&[&p, &q])["raw_drift"]["auc"], 0.5);
        assert!(counts(&[&q])["raw_drift"]["auc"].is_null());
    }
}
