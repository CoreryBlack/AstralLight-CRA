//! The server is the only process with model and intervention access.
use super::*;
use std::process::{Command, Stdio};
struct Version {
    model: GeneralCraLm,
    policy: Policy,
    prior: store::Reader,
}
impl Version {
    fn open(root: &Path, dir: &Path, seed: u64, name: &str) -> Fallible<Self> {
        let base = root.join("experiments/runs");
        let v4 = base.join("cra-primary-four-v4").join(seed.to_string());
        let file = if name == "parent" {
            base.join(format!("cra-primary-four-v3/{seed}/judges/gate.ckpt"))
        } else {
            v4.join(format!("{name}.ckpt"))
        };
        let cfg = v4.join(format!("{name}.policy.json"));
        let (t, policy) = policy::load_pair(file.to_str().unwrap(), cfg.to_str().unwrap())?;
        let prior = store::Reader::open(&dir.join(seed.to_string()).join(name))?;
        if hash(&fs::read(file)?) != prior.meta.checkpoint_sha256
            || hash(&fs::read(cfg)?) != prior.meta.policy_sha256
            || prior.meta.version != fingerprint(&t)
        {
            return Err("prior digest mismatch".into());
        }
        Ok(Self {
            model: t.model().clone(),
            policy,
            prior,
        })
    }
}
fn reading(e: &Event, y: i64) -> Fallible<Reading> {
    let first = &e.action.steps[0].frame;
    let write = first
        .state
        .channels
        .values()
        .map(|v| v as f32)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    Ok(Reading {
        write,
        raw: first.output,
        feedback: y,
        emitted: e.action.emitted,
    })
}
fn cached(v: &mut Version, k: Key) -> Fallible<Reading> {
    let e = v.prior.get(k)?;
    reading(
        &e,
        e.feedback
            .as_ref()
            .ok_or("missing archive receipt")?
            .observed,
    )
}
fn execute(m: &GeneralCraLm, p: &Policy, k: Key, y: i64) -> Fallible<Reading> {
    let [a, op, b] = k;
    let (_, e, _, _) = capture(
        m,
        p,
        Task {
            a,
            op: op as usize,
            b,
        },
    )?;
    reading(&e, y)
}
fn bind(m: &GeneralCraLm, op: usize, other: Option<usize>, seed: u64) -> Fallible<GeneralCraLm> {
    let mut changed = m.clone();
    let name = "token_embedding.weight";
    let i = (10 + op) * 32;
    let all = m.weights().tensor(name).unwrap().data();
    let values = if let Some(j) = other {
        all[(10 + j) * 32..(11 + j) * 32].to_vec()
    } else {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let w = init_lm(&cfg, seed);
        let row = &w.tensor(name).unwrap().data()[i..i + 32];
        let base = &all[i..i + 32];
        let scale = (dot(base, base) / dot(row, row)).sqrt();
        row.iter().map(|x| x * scale).collect()
    };
    changed.weights_mut().tensor_mut(name).unwrap().data_mut()[i..i + 32].copy_from_slice(&values);
    Ok(changed)
}
fn interact(
    start: Start,
    mut read: impl FnMut(usize) -> Fallible<Reading>,
    writer: &mut impl std::io::Write,
    reader: &mut impl BufRead,
) -> Fallible<Trial> {
    send(writer, &start)?;
    let mut methods = vec![];
    let mut responses = vec![];
    let mut cache: BTreeMap<usize, Reading> = BTreeMap::new();
    for _ in METHODS {
        let mut seen = BTreeSet::from([0, 1]);
        let mut rows = vec![];
        let mut received = vec![];
        loop {
            let step: Step = receive(reader)?;
            let choice = step.next.as_ref().map(|s| s.pair);
            rows.push(step);
            let Some(pair) = choice else {
                break;
            };
            if seen.len() >= LIMIT || pair.iter().any(|&i| i >= SIZE || !seen.insert(i)) {
                return Err("invalid experiment".into());
            }
            for i in pair {
                if let std::collections::btree_map::Entry::Vacant(entry) = cache.entry(i) {
                    entry.insert(read(i)?);
                }
            }
            let result = pair.map(|i| cache[&i].clone());
            send(writer, &result)?;
            received.push(result);
        }
        if seen.len() != LIMIT {
            return Err("inconsistent budget".into());
        }
        methods.push(rows);
        responses.push(received);
    }
    Ok(Trial {
        start,
        methods,
        responses,
    })
}
pub(super) fn simulate(
    root: &Path,
    dir: &Path,
    new: &Path,
    seed: u64,
    new_seed: Option<u64>,
) -> Fallible<()> {
    if ![11, 23, 37].contains(&seed) {
        return Err("unknown baseline seed".into());
    }
    fs::create_dir(new)?;
    let mut public = BufWriter::new(fs::File::create_new(new.join("trace.jsonl"))?);
    let mut extra = BufWriter::new(fs::File::create_new(new.join("views.jsonl"))?);
    let mut hidden = BufWriter::new(fs::File::create_new(new.join("key.jsonl"))?);
    let mut past = Version::open(root, dir, seed, "parent")?;
    let mut other = Version::open(root, dir, seed, "uniform")?;
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "internal", "shared", "residual", "paths", "trace", "inquiry", "stream",
        ])
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut w = BufWriter::new(child.stdin.take().unwrap());
    let mut r = BufReader::new(child.stdout.take().unwrap());
    let all: Vec<Key> = past.prior.positions.keys().copied().collect();
    let mut pool = [vec![], vec![]];
    for (i, names) in [
        &["dev", "test"][..],
        &["fresh", "far", "sealed", "novel"][..],
    ]
    .into_iter()
    .enumerate()
    {
        for name in names {
            for item in eval::cases(name)? {
                pool[i].push(key(Task::from(&item)));
            }
        }
    }
    let mut rng = SplitMix64::new(530721 + seed);
    let mut total = 0;
    for arm in ["focus", "located", "random"] {
        if let Some(next) = new_seed.filter(|_| arm == "located") {
            rng = SplitMix64::new(next + seed);
        }
        let mut current = Version::open(root, dir, seed, arm)?;
        let mut channels: Vec<_> = (0..32).collect();
        shuffle(&mut channels, &mut rng);
        let mut jobs = vec![];
        for (block, &row) in channels.iter().enumerate() {
            let hard = (block / 4) % 2 == 1;
            let op = block % 4;
            let mut incident: Vec<_> = pool[hard as usize]
                .iter()
                .copied()
                .filter(|k| k[1] == op as i64)
                .collect();
            shuffle(&mut incident, &mut rng);
            let mut library: Vec<_> = all
                .iter()
                .copied()
                .filter(|q| !incident[..2].contains(q))
                .collect();
            shuffle(&mut library, &mut rng);
            let mut qs = incident[..2].to_vec();
            qs.extend(&library[..SIZE - 2]);
            let mut reference = vec![];
            for &q in &qs {
                reference.push(Experience {
                    input: q,
                    past: cached(&mut past, q)?,
                    other: cached(&mut other, q)?,
                });
            }
            let original = [cached(&mut current, qs[0])?, cached(&mut current, qs[1])?];
            let lottery = rng.next_u64();
            let init = rng.next_u64();
            let delta: Vec<f64> = (0..32).map(|_| rng.unit() * 2. - 1.).collect();
            let other_op = (op + 1 + (rng.next_u64() as usize % 3)) % 4;
            let conditions: &[&str] = if arm == "focus" {
                &["calibration"]
            } else {
                &[
                    "natural", "still", "weak", "strong", "rule", "old", "missing",
                ]
            };
            for &kind in conditions {
                let mut memory = reference.clone();
                let mut m = current.model.clone();
                let mut policy = &current.policy;
                let mut anchors = None;
                match kind {
                    "still" => {
                        m = past.model.clone();
                        policy = &past.policy;
                    }
                    "weak" | "strong" => {
                        let mut change = [0.; engine::P];
                        let mag = if kind == "weak" { 0.18 } else { 0.45 };
                        for (x, &v) in change[row * 32..row * 32 + 32].iter_mut().zip(&delta) {
                            *x = v * mag;
                        }
                        m = engine::adjusted(&m, &change);
                    }
                    "old" | "missing" => {
                        let alias = (kind == "old").then_some(other_op);
                        let h = bind(&past.model, op, alias, init)?;
                        let b = bind(&other.model, op, alias, init)?;
                        m = bind(&m, op, alias, init)?;
                        for x in &mut memory {
                            let y = x.past.feedback;
                            // Secondary checks can call the changed symbol even on other tasks.
                            x.past = execute(&h, &past.policy, x.input, y)?;
                            x.other = execute(&b, &other.policy, x.input, y)?;
                        }
                        anchors = Some((h, b));
                    }
                    _ => (),
                }
                let query = |i: usize| -> Fallible<Reading> {
                    let y = reference[i].past.feedback;
                    let receipt = if kind == "rule" && qs[i][1] == op as i64 {
                        (y + 3) % 100
                    } else {
                        y
                    };
                    execute(&m, policy, qs[i], receipt)
                };
                let initial = [query(0)?, query(1)?];
                if matches!(kind, "natural" | "calibration") && initial != original {
                    return Err("native output differs from V5.1".into());
                }
                if kind == "still" && (initial[0] != memory[0].past || initial[1] != memory[1].past)
                {
                    return Err("drift in unchanged model".into());
                }
                let ok = |x: &Reading| x.emitted == Some(x.feedback);
                let before = memory[..2].iter().filter(|x| ok(&x.past)).count();
                let now = initial.iter().filter(|x| ok(x)).count();
                let silent = initial
                    .iter()
                    .zip(&original)
                    .all(|(a, b)| a.emitted == b.emitted);
                let trial = interact(
                    Start {
                        memory,
                        initial,
                        lottery,
                    },
                    query,
                    &mut w,
                    &mut r,
                )?;
                let bytes = serde_json::to_vec(&trial)?;
                let key = Private {
                    digest: hash(&bytes),
                    seed,
                    branch: arm.into(),
                    block,
                    kind: kind.into(),
                    row,
                    op,
                    hard,
                    before,
                    now,
                    silent,
                };
                let (m0, m1) = anchors
                    .as_ref()
                    .map(|(h, b)| (h, b))
                    .unwrap_or((&past.model, &other.model));
                let mut views = views::collect(&trial, [m0, m1, &m], key.digest.clone())?;
                // Preserve the original matched capture format on the initial stream.
                if new_seed.is_none() {
                    for v in views.evidence.iter_mut().flatten() {
                        v.truncate(4);
                    }
                }
                jobs.push((bytes, key, views));
                total += 1;
            }
        }
        shuffle(&mut jobs, &mut rng);
        for (bytes, key, views) in jobs {
            send(&mut extra, &views)?;
            public.write_all(&bytes)?;
            public.write_all(b"\n")?;
            send(&mut hidden, &key)?;
        }
        public.flush()?;
        for v in [&past, &other, &current] {
            if format!("{:016x}", policy_fingerprint(&v.model)) != v.policy.model {
                return Err("model changed".into());
            }
        }
        println!("seed {seed} {arm} {total} cumulative trials; source models unchanged");
    }
    drop(w);
    if !child.wait()?.success() {
        return Err("observer failed".into());
    }
    Ok(())
}
