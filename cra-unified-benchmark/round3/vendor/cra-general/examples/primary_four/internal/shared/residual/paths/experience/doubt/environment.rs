//! Environment-only native replay. Counterfactual arms share an immutable
//! world and deduplicated receipts but never share their observation streams.
use super::*;
use std::process::{Command, Stdio};
use trial::{Agent, Proposal, Trial, Verdict};
use world::{Version, World};

fn interact(
    env: &mut World<'_>,
    ids: &[usize],
    lottery: u64,
    w: &mut impl Write,
    r: &mut impl BufRead,
) -> Fallible<Trial> {
    let initial = [env.query(ids[0])?, env.query(ids[1])?];
    send(
        w,
        &Start {
            ids: ids.to_vec(),
            initial,
            lottery,
        },
    )?;
    let mut common = BTreeSet::from([ids[0], ids[1]]);
    for _ in 0..2 {
        let p: Proposal = receive(r)?;
        if p.test.is_some() || !ids.contains(&p.id) || !common.insert(p.id) {
            return Err("illegal shared query".into());
        }
        send(w, &env.query(p.id)?)?;
    }
    let mut claims = vec![];
    for _ in trial::ARMS {
        let mut used = common.clone();
        let mut proposals = vec![];
        for _ in 0..4 {
            let p: Proposal = receive(r)?;
            let test = p.test.ok_or("uncommitted prediction")?;
            if test.id != p.id
                || !ids.contains(&p.id)
                || !used.insert(p.id)
                || test.axes[0] == test.axes[1]
                || test.axes.iter().any(|&x| x >= 32)
                || test.slot >= 4
            {
                return Err("invalid experiment".into());
            }
            proposals.push(p);
            send(w, &env.query(test.id)?)?;
        }
        claims.push(proposals);
    }
    let v: Verdict = receive(r)?;
    if v.arms.len() != claims.len() || v.arms.iter().zip(&claims).any(|(a, c)| a.proposals != *c) {
        return Err("forecast changed after seeing response".into());
    }
    Ok(Trial {
        ids: ids.to_vec(),
        lottery,
        outcomes: std::mem::take(&mut env.obtained),
        leaders: v.leaders,
        arms: v.arms,
    })
}
#[derive(Serialize, Deserialize)]
pub(super) struct Truth {
    pub key: Key,
    // Whether the actual row changed even without injection. Scoring only.
    pub active: bool,
}
pub(super) fn run(base: &Path, root: &Path, seed: &str, second: bool) -> Fallible<()> {
    generate(base, root, seed, second, 0)
}
pub(super) fn generate(
    base: &Path,
    root: &Path,
    seed: &str,
    second: bool,
    fresh: u8,
) -> Fallible<()> {
    let s: u64 = seed.parse()?;
    if ![11, 23, 37].contains(&s) {
        return Err("unknown V4 individual".into());
    }
    let a = Agent::open(
        &root.join("history").join(seed),
        &root.join("models").join(seed),
        second,
    )?;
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
    for (i, p) in a.bank.iter().enumerate() {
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
                if families.contains(&x.group) || a.bank[j].feedback != x.answer {
                    return Err("held-out family overlap or wrong answer".into());
                }
                held[i].push(j);
            }
        }
    }
    let dir = root
        .join(if second { "repeat" } else { "blind" })
        .join(seed);
    fs::create_dir(&dir)?;
    let mut log = BufWriter::new(fs::File::create_new(dir.join("trials.jsonl"))?);
    let mut truth = BufWriter::new(fs::File::create_new(dir.join("truth.jsonl"))?);
    let mut child = Command::new(std::env::current_exe()?)
        .args([
            "internal",
            "shared",
            "residual",
            "paths",
            "experience",
            "doubt",
            "stream",
        ])
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut w = BufWriter::new(child.stdin.take().unwrap());
    let mut r = BufReader::new(child.stdout.take().unwrap());
    send(&mut w, &a)?;
    let waves = if fresh == 2 {
        [5323151, 5323152]
    } else if fresh == 1 {
        [5323101, 5323102]
    } else if second {
        [5310241, 5310242]
    } else {
        [5310211u64, 5310212]
    };
    for (wave, schedule) in waves.into_iter().enumerate() {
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
                    .filter(|&j| a.bank[j].key[1] == (block % 4) as i64)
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
                let answers = |v: &Version| -> Fallible<_> {
                    let get = |j: usize| -> Fallible<_> {
                        let [x, op, b] = a.bank[j].key;
                        Ok(v.p
                            .solve(
                                &v.m,
                                Task {
                                    a: x,
                                    op: op as usize,
                                    b,
                                },
                            )?
                            .last)
                    };
                    Ok([get(pool[0])?, get(pool[1])?])
                };
                let healthy = answers(&current)?;
                let previous = answers(&old)?;
                let right = |z: [Option<i64>; 2]| {
                    (0..2)
                        .filter(|&i| z[i] == Some(a.bank[pool[i]].feedback))
                        .count()
                };
                let weights = |v: &Version| {
                    v.m.weights().tensor(engine::MATRIX).unwrap().data()[32 * row..32 * row + 32]
                        .to_vec()
                };
                let active = weights(&old) != weights(&current);
                for (label, mag) in labels {
                    let v = if label == "still" { &old } else { &current };
                    let model = world::noise(&mut SplitMix64::new(salt), row, mag, &v.m);
                    let mut env = World {
                        model: &model,
                        policy: &v.p,
                        bank: &a.bank,
                        anchors: &anchors,
                        obtained: vec![],
                    };
                    let t = interact(&mut env, &pool, lottery, &mut w, &mut r)?;
                    let submitted = [t.outcomes[0].emitted, t.outcomes[1].emitted];
                    if (label == "growth" && submitted != healthy)
                        || (label == "still" && submitted != previous)
                    {
                        return Err("changed control".into());
                    }
                    let bytes = serde_json::to_vec(&t)?;
                    log.write_all(&bytes)?;
                    log.write_all(b"\n")?;
                    send(
                        &mut truth,
                        &Truth {
                            active,
                            key: Key {
                                digest: hash(&bytes),
                                seed: s,
                                block,
                                wave,
                                branch: branch.into(),
                                condition: label.into(),
                                row,
                                hard,
                                growth: right(healthy) > right(previous),
                                silent: submitted == healthy,
                            },
                        },
                    )?;
                }
            }
            current.check()?;
            log.flush()?;
            println!("seed {s} wave {wave} {branch} committed");
        }
    }
    drop(w);
    if !child.wait()?.success() {
        return Err("observer terminated".into());
    }
    old.check()
}
