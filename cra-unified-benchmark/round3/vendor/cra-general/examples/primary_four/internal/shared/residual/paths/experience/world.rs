//! Only the environment knows the perturbation, current model or future receipts.
use super::*;
use std::collections::BTreeSet;
use std::process::{Command, Stdio};
pub(super) struct Version {
    pub(super) m: GeneralCraLm,
    pub(super) p: policy::Policy,
}
impl Version {
    pub(super) fn open(root: &Path, name: &str, s: u64) -> Fallible<Self> {
        let d = root.join("experiments/runs");
        let f = d.join(format!("cra-primary-four-v4/{s}"));
        let ckpt = if name == "parent" {
            d.join(format!("cra-primary-four-v3/{s}/judges/gate.ckpt"))
        } else {
            f.join(format!("{name}.ckpt"))
        };
        let (t, p) = policy::load_pair(
            ckpt.to_str().unwrap(),
            f.join(format!("{name}.policy.json")).to_str().unwrap(),
        )?;
        Ok(Self {
            m: t.model().clone(),
            p,
        })
    }
    pub(super) fn check(&self) -> Fallible<()> {
        if format!("{:016x}", policy_fingerprint(&self.m)) != self.p.model {
            return Err("unexpected weight change".into());
        }
        Ok(())
    }
}
pub(super) fn capture_first(m: &GeneralCraLm, q: Task) -> Fallible<(Slots, Slots, f64)> {
    let f = trace(m, &[(q, 0)])?;
    let slot = |k: &str| -> Fallible<Slots> {
        let v = f.value(k).ok_or("missing activation")?.data();
        let a = &v[v.len() - 128..];
        Ok(std::array::from_fn(|j| {
            std::array::from_fn(|i| a[j * 32 + i])
        }))
    };
    Ok((
        slot("core.read")?,
        slot("core.write_projection")?,
        score(f.logits().data()) * SCALE,
    ))
}
fn diff(x: &Slots, y: &Slots) -> Slots {
    std::array::from_fn(|j| std::array::from_fn(|i| x[j][i] - y[j][i]))
}
pub(super) struct World<'a> {
    pub(super) model: &'a GeneralCraLm,
    pub(super) policy: &'a policy::Policy,
    pub(super) bank: &'a [Prior],
    pub(super) anchors: &'a [Slots],
    pub(super) obtained: Vec<Observation>,
}
impl World<'_> {
    pub(super) fn query(&mut self, id: usize) -> Fallible<Observation> {
        if let Some(x) = self.obtained.iter().find(|x| x.id == id) {
            return Ok(x.clone());
        }
        let prior = &self.bank[id];
        let [a, op, b] = prior.key;
        let q = Task {
            a,
            b,
            op: op as usize,
        };
        let result = self.policy.solve(self.model, q)?;
        let (read, projection, raw) = capture_first(self.model, q)?;
        if read != prior.read || raw.to_bits() != result.raw.to_bits() {
            return Err("unmatched first projection".into());
        }
        let o = Observation {
            id,
            raw,
            emitted: result.last,
            feedback: prior.feedback,
            delta: diff(&projection, &self.anchors[id]),
        };
        self.obtained.push(o.clone());
        Ok(o)
    }
}
pub(super) fn noise(
    rng: &mut SplitMix64,
    row: usize,
    mag: f64,
    model: &GeneralCraLm,
) -> GeneralCraLm {
    let mut change = [0.; engine::P];
    for x in &mut change[32 * row..32 * row + 32] {
        *x = (rng.unit() * 2. - 1.) * mag;
    }
    engine::adjusted(model, &change)
}
fn exchange(
    w: &mut impl Write,
    r: &mut impl BufRead,
    world: &mut World,
    ids: &[usize],
    lottery: u64,
    arms: usize,
) -> Fallible<[Observation; 2]> {
    let initial = [world.query(ids[0])?, world.query(ids[1])?];
    send(
        w,
        &Start {
            ids: ids.to_vec(),
            initial: initial.clone(),
            lottery,
        },
    )?;
    for _ in 0..arms {
        let mut used = BTreeSet::from([ids[0], ids[1]]);
        for _ in 0..6 {
            let id: usize = receive(r)?;
            if !ids[2..].contains(&id) || !used.insert(id) {
                return Err("illegal experimental action".into());
            }
            send(w, &world.query(id)?)?;
        }
    }
    Ok(initial)
}
pub(super) fn run(root: &Path, dir: &Path, s: u64, waves: [u64; 2]) -> Fallible<()> {
    if ![11, 23, 37].contains(&s) {
        return Err("unknown seed".into());
    }
    fs::create_dir(dir)?;
    let mut log = BufWriter::new(fs::File::create_new(dir.join("past.jsonl"))?);
    let mut committed = BufWriter::new(fs::File::create_new(dir.join("decisions.jsonl"))?);
    let mut truth = BufWriter::new(fs::File::create_new(dir.join("key.jsonl"))?);
    let past = Version::open(root, "parent", s)?;
    let prior = Version::open(root, "uniform", s)?;
    let experience = Version::open(root, "focus", s)?;
    let mut bank = vec![];
    let mut anchors = vec![];
    let mut ids = [vec![], vec![], vec![]];
    let mut families = BTreeSet::new();
    let mut inputs = BTreeSet::new();
    for (split, parts) in [
        &["train", "transfer"][..],
        &["dev", "test"][..],
        &["fresh", "far", "sealed", "novel"][..],
    ]
    .into_iter()
    .enumerate()
    {
        for name in parts {
            for x in eval::cases(name)? {
                let key = [x.a, x.op as i64, x.b];
                if !inputs.insert(key) {
                    return Err("repeated input".into());
                }
                if split == 0 {
                    families.insert(x.group);
                } else if families.contains(&x.group) {
                    return Err("family crosses split".into());
                }
                let task = Task::from(&x);
                let (read, anchor, base) = capture_first(&past.m, task)?;
                let (check, other, then) = capture_first(&prior.m, task)?;
                if read != check {
                    return Err("different historical read".into());
                }
                ids[split].push(bank.len());
                anchors.push(anchor);
                bank.push(Prior {
                    key,
                    read,
                    change: diff(&other, &anchor),
                    base,
                    then,
                    feedback: x.answer,
                });
            }
        }
    }
    send(&mut fs::File::create_new(dir.join("bank.json"))?, &bank)?;
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "internal",
            "shared",
            "residual",
            "paths",
            "experience",
            "stream",
        ])
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut r = BufReader::new(child.stdout.take().unwrap());
    let mut w = BufWriter::new(child.stdin.take().unwrap());
    send(&mut w, &bank)?;
    let mut rng = SplitMix64::new(5308751 + s);
    let mut pool = ids[0].clone();
    for phase in 1..=4 {
        let mut events: Vec<_> = (0..PHASE)
            .map(|i| (i % 32, [0., 0.18, 0.45][i / 32]))
            .collect();
        shuffle(&mut events, &mut rng);
        for (row, mag) in events {
            shuffle(&mut pool, &mut rng);
            let m = noise(&mut rng, row, mag, &experience.m);
            let mut env = World {
                model: &m,
                policy: &experience.p,
                bank: &bank,
                anchors: &anchors,
                obtained: vec![],
            };
            let lottery = rng.next_u64();
            exchange(&mut w, &mut r, &mut env, &pool[..34], lottery, 1)?;
            let real = env.obtained.clone();
            let later = pool[34..50]
                .iter()
                .map(|&j| env.query(j))
                .collect::<Fallible<Vec<_>>>()?;
            if env.obtained.len() != 24 {
                return Err("budget changed".into());
            }
            send(&mut w, &later)?;
            send(
                &mut log,
                &learn::Past {
                    ids: pool[..34].to_vec(),
                    real,
                    later,
                    lottery,
                },
            )?;
        }
        let params: learn::Model = receive(&mut r)?;
        send(
            &mut fs::File::create_new(dir.join(format!("phase-{phase}.json")))?,
            &params,
        )?;
        println!("seed {s} stage {phase}: {} experiences", phase * PHASE);
    }
    let tests: Vec<_> = ids[1].iter().chain(&ids[2]).copied().collect();
    for (wave, schedule) in waves.into_iter().enumerate() {
        let mut rng = SplitMix64::new(schedule * 101 + s);
        for branch in ["located", "random"] {
            let current = Version::open(root, branch, s)?;
            let mut rows: Vec<_> = (0..32).collect();
            shuffle(&mut rows, &mut rng);
            for (block, row) in rows.into_iter().enumerate() {
                let hard = (block / 4) % 2 == 1;
                let mut prefix: Vec<_> = ids[1 + usize::from(hard)]
                    .iter()
                    .copied()
                    .filter(|&j| bank[j].key[1] == (block % 4) as i64)
                    .collect();
                shuffle(&mut prefix, &mut rng);
                prefix.truncate(2);
                let mut pool: Vec<_> = tests
                    .iter()
                    .copied()
                    .filter(|i| !prefix.contains(i))
                    .collect();
                shuffle(&mut pool, &mut rng);
                prefix.extend_from_slice(&pool[..32]);
                let lottery = rng.next_u64();
                let state = rng.next_u64();
                let mut labels = ["weak", "strong", "growth", "still"];
                shuffle(&mut labels, &mut rng);
                let get = |v: &Version, id: usize| {
                    let [a, op, b] = bank[id].key;
                    v.p.solve(
                        &v.m,
                        Task {
                            a,
                            b,
                            op: op as usize,
                        },
                    )
                    .map(|x| x.last)
                };
                let healthy = [get(&current, prefix[0])?, get(&current, prefix[1])?];
                let previous = [get(&past, prefix[0])?, get(&past, prefix[1])?];
                let right = |z: &[Option<i64>; 2]| {
                    (0..2)
                        .filter(|&i| z[i] == Some(bank[prefix[i]].feedback))
                        .count()
                };
                for label in labels {
                    let v = if label == "still" { &past } else { &current };
                    let m = noise(
                        &mut SplitMix64::new(state),
                        row,
                        match label {
                            "weak" => 0.18,
                            "strong" => 0.45,
                            _ => 0.,
                        },
                        &v.m,
                    );
                    let mut env = World {
                        model: &m,
                        policy: &v.p,
                        bank: &bank,
                        anchors: &anchors,
                        obtained: vec![],
                    };
                    let initial = exchange(&mut w, &mut r, &mut env, &prefix, lottery, ARMS.len())?;
                    let choices: Vec<Prediction> = receive(&mut r)?;
                    if choices.len() != ARMS.len() {
                        return Err("missing policy".into());
                    }
                    let obs = initial.map(|o| o.emitted);
                    if label == "growth" && obs != healthy {
                        return Err("invalid natural case".into());
                    }
                    let c = Commit {
                        lottery,
                        ids: prefix.clone(),
                        choices,
                        outcomes: env.obtained,
                    };
                    let bytes = serde_json::to_vec(&c)?;
                    committed.write_all(&bytes)?;
                    committed.write_all(b"\n")?;
                    send(
                        &mut truth,
                        &Key {
                            digest: hash(&bytes),
                            seed: s,
                            block,
                            wave,
                            branch: branch.into(),
                            condition: label.into(),
                            row,
                            hard,
                            growth: right(&healthy) > right(&previous),
                            silent: obs == healthy,
                        },
                    )?;
                }
            }
            current.check()?;
            committed.flush()?;
            println!("seed {s} wave {wave} {branch} committed");
        }
    }
    drop(w);
    if !child.wait()?.success() {
        return Err("observer failed".into());
    }
    past.check()?;
    prior.check()?;
    experience.check()?;
    Ok(())
}
