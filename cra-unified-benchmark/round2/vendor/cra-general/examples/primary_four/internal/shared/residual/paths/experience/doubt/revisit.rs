//! Retrospective evidence and prospective transfer. Only gather has model access.
use super::*;
use world::{Version, World};
#[derive(Serialize, Deserialize)]
struct Later {
    index: usize,
    trial: usize,
    obs: Vec<Observation>,
}
#[derive(Serialize, Deserialize)]
struct KeyRow {
    condition: String,
    row: usize,
}
fn family([a, op, b]: [i64; 3]) -> [i64; 3] {
    let x = match op {
        1 => a - b,
        3 => a / b,
        _ => a,
    };
    [op / 2, x.min(b), x.max(b)]
}
fn gather(confirm: bool, base: &Path, root: &Path, d: &Path, seed: &str) -> Fallible<()> {
    let s = seed.parse::<u64>()?;
    let bank: Vec<Prior> = policy::read(&root.join("history").join(seed).join("bank.json"))?;
    let model: study::Model = policy::read(&root.join("models").join(seed).join("stage4.json"))?;
    let past = root.join("past").join(seed);
    let memory = lines::<Episode>(&past.join("memory.jsonl"))?;
    let mut trials = BufReader::new(fs::File::open(past.join("trials.jsonl"))?)
        .lines()
        .enumerate();
    let mut late = BufWriter::new(fs::File::create_new(d.join("later.jsonl"))?);
    let mut cursor = 0;
    let mut extra = SplitMix64::new(5331000 + s);
    let old = Version::open(base, "parent", s)?;
    let mut anchors = vec![];
    let mut held = [vec![], vec![]];
    let mut families = BTreeSet::new();
    for name in ["train", "transfer"] {
        for x in eval::cases(name)? {
            families.insert(x.group);
        }
    }
    let mut ids = std::collections::BTreeMap::new();
    for (i, p) in bank.iter().enumerate() {
        let [x, op, b] = p.key;
        let (r, h, raw) = world::capture_first(
            &old.m,
            Task {
                a: x,
                op: op as usize,
                b,
            },
        )?;
        if r != p.read || raw != p.base || ids.insert(p.key, i).is_some() {
            return Err("unexpected prior".into());
        }
        anchors.push(h);
    }
    for (i, names) in [
        &["dev", "test"][..],
        &["fresh", "far", "sealed", "novel"][..],
    ]
    .into_iter()
    .enumerate()
    {
        for name in names {
            for x in eval::cases(name)? {
                let j = ids[&[x.a, x.op as i64, x.b]];
                if families.contains(&x.group) || bank[j].feedback != x.answer {
                    return Err("held-out family overlap or wrong answer".into());
                }
                held[i].push(j);
            }
        }
    }
    let waves = [5310211u64, 5310212];
    for schedule in waves {
        let mut rng = SplitMix64::new(schedule * 101 + s);
        for branch in ["located", "random"] {
            let current = Version::open(base, branch, s)?;
            let mut rows = (0..32).collect::<Vec<_>>();
            shuffle(&mut rows, &mut rng);
            for (block, row) in rows.into_iter().enumerate() {
                let hard = (block / 4) % 2 == 1;
                let mut pool = held[usize::from(hard)]
                    .iter()
                    .copied()
                    .filter(|&j| bank[j].key[1] == (block % 4) as i64)
                    .collect::<Vec<_>>();
                shuffle(&mut pool, &mut rng);
                pool.truncate(2);
                let mut other = held
                    .iter()
                    .flatten()
                    .copied()
                    .filter(|j| !pool.contains(j))
                    .collect::<Vec<_>>();
                shuffle(&mut other, &mut rng);
                pool.extend_from_slice(&other[..32]);
                let lottery = rng.next_u64();
                let salt = rng.next_u64();
                let mut labels = [
                    ("weak", 0.18),
                    ("faint", 0.09),
                    ("strong", 0.45),
                    ("growth", 0.),
                    ("still", 0.),
                ];
                shuffle(&mut labels, &mut rng);
                for (label, mag) in labels {
                    let (trial, line) = trials.next().ok_or("missing trial")?;
                    let t: Trial = serde_json::from_str(&line?)?;
                    if t.ids != pool || t.lottery != lottery {
                        return Err("old schedule mismatch".into());
                    }
                    let cue = inputs(&bank, &model, &t.outcomes[..4]);
                    if !cue.conflict {
                        continue;
                    }
                    let index = cursor;
                    cursor += 1;
                    let e = remember(index, cue, &t);
                    if serde_json::to_vec(&e)? != serde_json::to_vec(&memory[index])? {
                        return Err("memory mismatch".into());
                    }
                    if !e.unresolved {
                        continue;
                    }
                    let v = if label == "still" { &old } else { &current };
                    let m = world::noise(&mut SplitMix64::new(salt), row, mag, &v.m);
                    let mut env = World {
                        model: &m,
                        policy: &v.p,
                        bank: &bank,
                        anchors: &anchors,
                        obtained: vec![],
                    };
                    for o in &t.outcomes[..8] {
                        if serde_json::to_vec(&env.query(o.id)?)? != serde_json::to_vec(o)? {
                            return Err("replay mismatch".into());
                        }
                    }
                    let mut unused = held
                        .iter()
                        .flatten()
                        .copied()
                        .filter(|j| !pool.contains(j))
                        .collect::<Vec<_>>();
                    shuffle(&mut unused, &mut extra);
                    let obs = unused[..24]
                        .iter()
                        .map(|&i| env.query(i))
                        .collect::<Fallible<Vec<_>>>()?;
                    send(&mut late, &Later { index, trial, obs })?;
                }
            }
            current.check()?;
        }
    }
    if cursor != memory.len() || trials.next().is_some() {
        return Err("incomplete timeline".into());
    }
    late.flush()?;
    let seen = bank.iter().map(|p| family(p.key)).collect::<BTreeSet<_>>();
    let uniform = Version::open(base, "uniform", s)?;
    let mut fresh = vec![];
    let mut refs = vec![];
    for x in 2..=80 {
        for b in 2..=12 {
            for (op, a, feedback) in [(0, x, x + b), (1, x + b, x), (2, x, x * b), (3, x * b, x)] {
                let key = [a, op, b];
                if a.max(feedback) > 99 || seen.contains(&family(key)) {
                    continue;
                }
                let task = Task {
                    a,
                    op: op as usize,
                    b,
                };
                let (read, h, base) = world::capture_first(&old.m, task)?;
                let (check, u, then) = world::capture_first(&uniform.m, task)?;
                if read != check {
                    return Err("historical reads differ".into());
                }
                refs.push(h);
                fresh.push(Prior {
                    key,
                    read,
                    base,
                    then,
                    feedback,
                    change: std::array::from_fn(|i| std::array::from_fn(|j| u[i][j] - h[i][j])),
                });
            }
        }
    }
    save(&d.join("fresh.json"), &fresh)?;
    let mut obs = BufWriter::new(fs::File::create_new(d.join("observed.jsonl"))?);
    let mut keys = BufWriter::new(fs::File::create_new(d.join("sealed.jsonl"))?);
    for wave in if confirm {
        [5331201u64, 5331202]
    } else {
        [5331101u64, 5331102]
    } {
        let mut rng = SplitMix64::new(wave * 101 + s);
        for branch in ["located", "random"] {
            let v = Version::open(base, branch, s)?;
            let mut rows = (0..32).collect::<Vec<_>>();
            shuffle(&mut rows, &mut rng);
            for row in rows {
                let mut ids = (0..fresh.len()).collect::<Vec<_>>();
                shuffle(&mut ids, &mut rng);
                let mut unique = BTreeSet::new();
                ids.retain(|&i| unique.insert(family(fresh[i].key)));
                let salt = rng.next_u64();
                let mut labels = [
                    ("weak", 0.18),
                    ("faint", 0.09),
                    ("strong", 0.45),
                    ("growth", 0.),
                ];
                shuffle(&mut labels, &mut rng);
                for (label, mag) in labels {
                    let m = world::noise(&mut SplitMix64::new(salt), row, mag, &v.m);
                    let mut env = World {
                        model: &m,
                        policy: &v.p,
                        bank: &fresh,
                        anchors: &refs,
                        obtained: vec![],
                    };
                    for &id in &ids[..8] {
                        env.query(id)?;
                    }
                    send(&mut obs, &env.obtained)?;
                    send(
                        &mut keys,
                        &KeyRow {
                            condition: label.into(),
                            row,
                        },
                    )?;
                }
            }
            v.check()?;
        }
    }
    keys.flush()?;
    obs.flush()?;
    uniform.check()?;
    old.check()
}
pub(super) fn run(args: &[String]) -> Fallible<()> {
    let [cmd, base, root, out, seed] = args else {
        return Err(
            "revisit gather|repeat|predict|reopen|score|sensitivity BASE_OR_LABELS RECALL OUT SEED"
                .into(),
        );
    };
    let d = Path::new(out).join(seed);
    match cmd.as_str() {
        "sensitivity" => sensitivity(&d, seed),
        "score" => score(Path::new(base), Path::new(root), &d, seed),
        "predict" | "reopen" => predict(cmd == "reopen", Path::new(root), &d, seed),
        "gather" | "repeat" => {
            fs::create_dir(&d)?;
            gather(cmd == "repeat", Path::new(base), Path::new(root), &d, seed)
        }
        _ => Err("bad mode".into()),
    }
}

const FEATURES: [&str; 9] = [
    "lead",
    "cross_margin",
    "cross_rank",
    "correct",
    "peer",
    "leave_one_out",
    "joint_margin",
    "joint_peer",
    "concentration",
];
#[derive(Serialize, Deserialize, Clone)]
struct Contest {
    a: usize,
    b: usize,
    joint: usize,
    accept: bool,
    x: [f64; 9],
}
fn contest(reopen: bool, bank: &[Prior], m: &study::Model, o: &[Observation]) -> Contest {
    let read = |p: &[Observation]| m.view.measure(bank, p);
    let (left, right) = o.split_at(4);
    let (l, j) = (read(left), read(o));
    // Reopen all channels with eight observations before proposing an alternative.
    let comparison = if reopen { o } else { right };
    let r = read(comparison);
    let (a, b) = (l.order[0], r.order[0]);
    let correct =
        |p: &[Observation]| p.iter().filter(|q| q.emitted == Some(q.feedback)).count() as f64;
    let stable = |p: &[Observation], k| {
        (0..p.len())
            .filter(|&i| {
                let mut v = p.to_vec();
                v.remove(i);
                read(&v).first() == Some(k)
            })
            .count() as f64
            * 4.
            / p.len() as f64
    };
    let peer = |p: &[Observation]| Reading::from_scores(State::new(bank, p).scores);
    let power = |p: &Reading| p.scores[p.order[0]] / p.scores.iter().sum::<f64>().max(1e-15);
    Contest {
        a,
        b,
        joint: j.order[0],
        accept: j.first().is_some() && j.gap() >= m.cut,
        x: [
            r.gap() - l.gap(),
            r.margin(b, a) + l.margin(b, a),
            r.rank(a) as f64 - l.rank(b) as f64,
            correct(right) - correct(left),
            peer(comparison).margin(b, a) + peer(left).margin(b, a),
            stable(comparison, b) - stable(left, a),
            j.margin(b, a),
            peer(o).margin(b, a),
            power(&r) - power(&l),
        ],
    }
}
#[derive(Serialize, Deserialize)]
struct Review {
    index: usize,
    trial: usize,
    c: Contest,
    old: usize,
    panels: [Option<usize>; 2],
    new: Option<usize>,
    before: f64,
    after: f64,
}
fn agree(p: [Option<usize>; 2]) -> Option<usize> {
    if p[0] == p[1] {
        p[0]
    } else {
        None
    }
}
fn review(
    reopen: bool,
    root: &Path,
    d: &Path,
    seed: &str,
    m: &study::Model,
) -> Fallible<Vec<Review>> {
    let bank: Vec<Prior> = policy::read(&root.join("history").join(seed).join("bank.json"))?;
    let mut result = vec![];
    let mut later = lines::<Later>(&d.join("later.jsonl"))?
        .into_iter()
        .peekable();
    for (trial, line) in BufReader::new(fs::File::open(
        root.join("past").join(seed).join("trials.jsonl"),
    )?)
    .lines()
    .enumerate()
    {
        let line = line?;
        if later.peek().map(|q| q.trial) != Some(trial) {
            continue;
        }
        let e = later.next().unwrap();
        let t: Trial = serde_json::from_str(&line)?;
        if e.obs.len() != 24
            || e.obs.iter().map(|o| o.id).collect::<BTreeSet<_>>().len() != 24
            || e.obs.iter().any(|o| t.ids.contains(&o.id))
        {
            return Err("invalid future panel".into());
        }
        let c = contest(reopen, &bank, m, &t.outcomes[..8]);
        let mut support = [0.; 32];
        for arm in &t.arms[6..9] {
            let rank = &arm.levels[4].rank;
            for (pos, &k) in rank.iter().enumerate() {
                support[k] += 1. / (pos + 1) as f64 / 3.;
            }
        }
        let old = Reading::from_scores(support).order[0];
        let panels =
            std::array::from_fn(|i| m.view.measure(&bank, &e.obs[i * 8..i * 8 + 8]).first());
        let new = agree(panels);
        let before = support[c.b] - support[c.a];
        let after = new.map_or(before, |k| {
            if reopen {
                // Retain relative evidence even if neither candidate ranks first.
                e.obs[..16]
                    .chunks_exact(8)
                    .map(|p| {
                        let v = m.view.measure(&bank, p);
                        (1. / v.rank(c.b) as f64 - 1. / v.rank(c.a) as f64) / 2.
                    })
                    .sum()
            } else {
                f64::from(k == c.b) - f64::from(k == c.a)
            }
        });
        result.push(Review {
            index: e.index,
            trial,
            c,
            old,
            panels,
            new,
            before,
            after,
        });
    }
    if later.next().is_some() || result.is_empty() {
        return Err("incomplete revisit".into());
    }
    Ok(result)
}
#[derive(Serialize, Deserialize, Clone, Copy)]
struct Rule {
    feature: usize,
    sign: f64,
    cut: f64,
}
impl Rule {
    fn pick(self, c: &Contest) -> usize {
        if self.sign * c.x[self.feature] > self.cut {
            c.b
        } else {
            c.a
        }
    }
}
// Equal cost for losing a correct diagnosis and missing an opportunity to change.
// Include constant decisions. Equal scores prefer the simpler zero threshold.
fn fit(ex: &[Review], y: &[f64], width: usize) -> Rule {
    assert_eq!(ex.len(), y.len());
    let mut rule = Rule {
        feature: 0,
        sign: 0.,
        cut: 0.,
    };
    let mut best = 0.;
    for cut_search in [false, true] {
        for feature in 0..width {
            for sign in [1., -1.] {
                let mut cuts = vec![0.];
                if cut_search {
                    cuts = ex.iter().map(|e| sign * e.c.x[feature]).collect();
                    cuts.push(-1e9);
                }
                for cut in cuts {
                    let r = Rule { feature, sign, cut };
                    let gain = ex
                        .iter()
                        .zip(y)
                        .filter(|(e, _)| e.c.a != e.c.b && r.pick(&e.c) == e.c.b)
                        .map(|(_, v)| *v)
                        .sum::<f64>();
                    if gain > best + 1e-10 {
                        best = gain;
                        rule = r;
                    }
                }
            }
        }
    }
    rule
}
const MODES_NEW: [&str; 9] = [
    "revised",
    "frozen",
    "shuffled",
    "omit_joint",
    "keep",
    "switch",
    "lead",
    "joint",
    "joint_pair",
];
#[derive(Serialize, Deserialize)]
struct PredictionRow {
    c: Contest,
    picks: [usize; 9],
}
fn predict(reopen: bool, root: &Path, d: &Path, seed: &str) -> Fallible<()> {
    let m: study::Model = policy::read(&root.join("models").join(seed).join("stage4.json"))?;
    let ex = review(reopen, root, d, seed, &m)?;
    let before = ex.iter().map(|e| e.before).collect::<Vec<_>>();
    let after = ex.iter().map(|e| e.after).collect::<Vec<_>>();
    let mut shuffled = after.clone();
    let ids = ex
        .iter()
        .enumerate()
        .filter(|(_, e)| e.c.a != e.c.b)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    for (i, &k) in ids.iter().enumerate() {
        shuffled[k] = after[ids[(i + ids.len() / 2) % ids.len()]];
    }
    let rules = [
        fit(&ex, &after, 9),
        fit(&ex, &before, 9),
        fit(&ex, &shuffled, 9),
        fit(&ex, &after, 6),
    ];
    save(&d.join("review.json"), &ex)?;
    save(
        &d.join("rules.json"),
        &serde_json::json!({"features":FEATURES,"modes":MODES_NEW,"rules":rules}),
    )?;
    let bank: Vec<Prior> = policy::read(&d.join("fresh.json"))?;
    let mut w = BufWriter::new(fs::File::create_new(d.join("predictions.jsonl"))?);
    for o in lines::<Vec<Observation>>(&d.join("observed.jsonl"))? {
        if o.len() != 8
            || o.iter()
                .map(|x| family(bank[x.id].key))
                .collect::<BTreeSet<_>>()
                .len()
                != 8
        {
            return Err("invalid transfer".into());
        }
        let c = contest(reopen, &bank, &m, &o);
        let [a, b, g, h] = rules.map(|r| r.pick(&c));
        let picks = [
            a,
            b,
            g,
            h,
            c.a,
            c.b,
            if c.x[0] > 0. { c.b } else { c.a },
            c.joint,
            if c.x[6] > 0. { c.b } else { c.a },
        ];
        send(&mut w, &PredictionRow { c, picks })?;
    }
    w.flush()?;
    Ok(())
}

#[derive(Default, Serialize)]
struct Counts {
    n: usize,
    hit: usize,
    won: usize,
    lost: usize,
    changed: usize,
    accepted: usize,
    accepted_hit: usize,
}
impl Counts {
    fn add(&mut self, old: usize, new: usize, k: Option<usize>, accept: bool) {
        self.n += 1;
        self.hit += usize::from(Some(new) == k);
        self.won += usize::from(Some(new) == k && old != new);
        self.lost += usize::from(Some(old) == k && old != new);
        self.changed += usize::from(old != new);
        self.accepted += usize::from(accept);
        self.accepted_hit += usize::from(accept && Some(new) == k);
    }
}
fn score(labels: &Path, root: &Path, d: &Path, seed: &str) -> Fallible<()> {
    let truth = lines::<environment::Truth>(&labels.join("blind").join(seed).join("truth.jsonl"))?;
    let bank: Vec<Prior> = policy::read(&root.join("history").join(seed).join("bank.json"))?;
    let m: study::Model = policy::read(&root.join("models").join(seed).join("stage4.json"))?;
    let ex: Vec<Review> = policy::read(&d.join("review.json"))?;
    let later = lines::<Later>(&d.join("later.jsonl"))?;
    let mut stats = std::collections::BTreeMap::<String, Counts>::new();
    let mut add = |name: &str, old, new, k, ok| {
        stats
            .entry(name.to_string())
            .or_default()
            .add(old, new, k, ok)
    };
    let trials = BufReader::new(fs::File::open(
        root.join("past").join(seed).join("trials.jsonl"),
    )?)
    .lines()
    .collect::<Result<Vec<_>, _>>()?;
    if trials.len() != truth.len() || ex.len() != later.len() {
        return Err("missing history".into());
    }
    for (e, q) in ex.iter().zip(&later) {
        let k = &truth[e.trial].key;
        if e.trial != q.trial || q.index != e.index || hash(trials[e.trial].as_bytes()) != k.digest
        {
            return Err("wrong historical key".into());
        }
        let new = e.new.unwrap_or(e.old);
        let held = m.view.measure(&bank, &q.obs[16..]).first();
        let key = match k.condition.as_str() {
            "growth" | "still" => None,
            _ => Some(k.row),
        };
        add("audit", e.old, new, held, e.new.is_some());
        add(
            if key.is_some() {
                "past_damage"
            } else {
                "past_normal"
            },
            e.old,
            new,
            key,
            e.new.is_some(),
        );
        if e.c.a != e.c.b {
            let vote = |z| if z > 0. { e.c.b } else { e.c.a };
            add(
                "lesson",
                vote(e.before),
                vote(e.after),
                key,
                e.new.is_some(),
            );
        }
    }
    let rows = lines::<PredictionRow>(&d.join("predictions.jsonl"))?;
    let keys = lines::<KeyRow>(&d.join("sealed.jsonl"))?;
    if rows.len() != 512 || rows.len() != keys.len() {
        return Err("missing transfer".into());
    }
    for (r, k) in rows.iter().zip(&keys) {
        let target = (k.condition != "growth").then_some(k.row);
        for (mode, &pick) in MODES_NEW.iter().zip(&r.picks) {
            let hit = r.c.accept && pick == r.c.joint;
            add(&format!("{}/{mode}", k.condition), r.c.a, pick, target, hit);
            if target.is_some() {
                add(&format!("all/{mode}"), r.c.a, pick, target, hit);
                if r.c.a != r.c.b {
                    add(&format!("conflict/{mode}"), r.c.a, pick, target, hit);
                }
            }
        }
        if target.is_some() {
            add("vs_frozen", r.picks[1], r.picks[0], target, r.c.accept);
        }
    }
    save(&d.join("score.json"), &stats)
}
#[cfg(test)]
mod checks {
    use super::*;
    #[test]
    fn disjoint_families() {
        assert_eq!(family([5, 0, 4]), family([9, 1, 5]));
        assert_eq!(family([4, 2, 5]), family([20, 3, 4]));
        assert_ne!(family([4, 2, 5]), family([4, 0, 5]));
    }
    #[test]
    fn disagreement_does_not_overwrite() {
        assert_eq!(agree([None, None]), None);
        assert_eq!(agree([Some(1), Some(2)]), None);
        assert_eq!(agree([Some(1), Some(1)]), Some(1));
    }
    #[test]
    fn count_harm_separately() {
        let mut c = Counts::default();
        c.add(3, 4, Some(3), false);
        c.add(4, 3, Some(3), true);
        c.add(4, 3, None, true);
        assert_eq!((c.won, c.lost, c.accepted, c.accepted_hit), (1, 1, 2, 1));
    }
}

// Post-reveal sensitivity analysis. Permute only eligible lessons, keeping the
// original labels of deferred episodes fixed. Fit never receives the keys.
fn sensitivity(d: &Path, seed: &str) -> Fallible<()> {
    let ex: Vec<Review> = policy::read(&d.join("review.json"))?;
    let rows = lines::<PredictionRow>(&d.join("predictions.jsonl"))?;
    let mut rng = SplitMix64::new(5331301 + seed.parse::<u64>()?);
    let ids = ex
        .iter()
        .enumerate()
        .filter(|(_, e)| e.new.is_some() && e.c.a != e.c.b)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    let mut perm = ids.clone();
    let mut rules = vec![];
    for _ in 0..256 {
        shuffle(&mut perm, &mut rng);
        let mut values = ex.iter().map(|e| e.after).collect::<Vec<_>>();
        for (&i, &j) in ids.iter().zip(&perm) {
            values[i] = ex[j].after;
        }
        rules.push(fit(&ex, &values, 9));
    }
    let keys = lines::<KeyRow>(&d.join("sealed.jsonl"))?;
    if keys.len() != rows.len() {
        return Err("mismatched rows".into());
    }
    let hits = rules
        .iter()
        .map(|rule| {
            rows.iter()
                .zip(&keys)
                .filter(|(r, k)| k.condition != "growth" && rule.pick(&r.c) == k.row)
                .count()
        })
        .collect::<Vec<_>>();
    save(&d.join("permutation.json"), &hits)
}
