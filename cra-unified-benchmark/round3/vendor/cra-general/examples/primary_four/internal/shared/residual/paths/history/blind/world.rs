//! Hidden intervention generator. No correction, optimizer or checkpoint writes.
use super::*;
use std::io::{BufWriter, Write as _};

fn pack(p: &Packed) -> Fallible<Write> {
    Ok(Write {
        scale: p.scale,
        codes: p.codes.as_slice().try_into()?,
    })
}
fn observe(
    m: &GeneralCraLm,
    p: &Policy,
    x: &Item,
    archive: Option<&mut store::Reader>,
) -> Fallible<Observation> {
    let q = Task::from(x);
    let (_, e, _, _) = capture(m, p, q)?;
    let first = &e.action.steps[0].frame;
    if let Some(reader) = archive {
        let original = reader.get(key(q))?;
        if e.forecast.to_bits() != original.forecast.to_bits()
            || e.action.emitted != original.action.emitted
            || pack(&first.state.channels)? != pack(&original.action.steps[0].frame.state.channels)?
            || original.feedback.ok_or("missing V5.1 receipt")?.observed != x.answer
        {
            return Err("natural trajectory differs from V5.1".into());
        }
    }
    let mut probes = vec![];
    for op in 0..4 {
        if op != q.op {
            let (_, frames) = recording(|| delta(m, Task { op, ..q }, 0))?;
            let [probe] = frames.as_slice() else {
                return Err("probe forward count".into());
            };
            probes.push(pack(&probe.frame.state.channels)?);
        }
    }
    // Only the completed main action obtains a receipt. Probes never do.
    Ok(Observation {
        raw: e.forecast,
        emitted: e.action.emitted,
        observed: x.answer,
        write: pack(&first.state.channels)?,
        probes: probes.try_into().unwrap(),
    })
}

const EMB: &str = "token_embedding.weight";
fn embedding(m: &GeneralCraLm, op: usize) -> [f64; 32] {
    let i = (op + 10) * 32;
    m.weights().tensor(EMB).unwrap().data()[i..i + 32]
        .try_into()
        .unwrap()
}
fn substitute(m: &GeneralCraLm, op: usize, rep: &[f64; 32]) -> GeneralCraLm {
    let mut tmp = m.clone();
    let i = (op + 10) * 32;
    tmp.weights_mut().tensor_mut(EMB).unwrap().data_mut()[i..i + 32].copy_from_slice(rep);
    tmp
}
fn disrupted(
    m: &GeneralCraLm,
    channel: usize,
    amplitude: f64,
    rng: &mut SplitMix64,
) -> GeneralCraLm {
    let mut d = [0.; engine::P];
    for x in &mut d[channel * 32..(channel + 1) * 32] {
        *x = amplitude * (rng.unit() * 2. - 1.);
    }
    engine::adjusted(m, &d)
}
struct Agent {
    t: Trainer,
    p: Policy,
    archive: store::Reader,
}
impl Agent {
    fn open(root: &Path, snaps: &Path, seed: u64, arm: &str) -> Fallible<Self> {
        let base = root.join("experiments/runs");
        let v4 = base.join("cra-primary-four-v4").join(seed.to_string());
        let model = if arm == "parent" {
            base.join(format!("cra-primary-four-v3/{seed}/judges/gate.ckpt"))
        } else {
            v4.join(format!("{arm}.ckpt"))
        };
        let policy = v4.join(format!("{arm}.policy.json"));
        let (t, p) = policy::load_pair(model.to_str().unwrap(), policy.to_str().unwrap())?;
        let archive = store::Reader::open(&snaps.join(seed.to_string()).join(arm))?;
        if archive.meta.version != p.model
            || archive.meta.checkpoint_sha256 != hash(&fs::read(model)?)
            || archive.meta.policy_sha256 != hash(&fs::read(policy)?)
        {
            return Err("checkpoint/policy mismatch".into());
        }
        Ok(Self { t, p, archive })
    }
    fn check(&self) -> Fallible<()> {
        if fingerprint(&self.t) != self.p.model {
            return Err("source weights mutated".into());
        }
        Ok(())
    }
}

fn block(
    agents: &mut [Agent; 2],
    items: &[Item],
    rep: usize,
    rng: &mut SplitMix64,
) -> Fallible<Vec<(&'static str, Window, serde_json::Value)>> {
    let op = items[0].op;
    let target = embedding(agents[0].t.model(), op);
    if target != embedding(agents[1].t.model(), op) {
        return Err("symbol changed in source".into());
    }
    let other = (op + 1 + rng.next_u64() as usize % 3) % 4;
    let alpha = if rep % 2 == 0 { 1. } else { 0.85 };
    let known = embedding(agents[0].t.model(), other);
    let wrong = std::array::from_fn(|i| target[i] * (1. - alpha) + alpha * known[i]);
    let fresh_seed = rng.next_u64();
    let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
    let fresh = GeneralCraLm::new(cfg, init_lm(&cfg, fresh_seed))?;
    let mut missing = embedding(&fresh, op);
    let norm = (dot(&target, &target) / dot(&missing, &missing)).sqrt();
    for v in &mut missing {
        *v *= norm;
    }
    let channel = rng.next_u64() as usize % 32;
    let magnitude = if rep % 2 == 0 { 0.18 } else { 0.45 };
    let damaged = disrupted(agents[1].t.model(), channel, magnitude, rng);
    let variants =
        [wrong, missing].map(|v| agents.each_ref().map(|a| substitute(a.t.model(), op, &v)));
    let shift = (1 + rng.next_u64() % 4) as i64;
    let partial = rep % 2 == 1;
    let mut results: [Vec<[Observation; 2]>; 5] = Default::default();
    for x in items {
        let mut pair = vec![];
        for a in agents.iter_mut() {
            pair.push(observe(a.t.model(), &a.p, x, Some(&mut a.archive))?);
        }
        let natural: [Observation; 2] = pair.try_into().unwrap();
        let mut damage = natural.clone();
        damage[1] = observe(&damaged, &agents[1].p, x, None)?;
        let mut environment = natural.clone();
        if !partial || (x.a + x.b) % 2 == 0 {
            environment[1].observed = (x.answer + shift) % 100;
        }
        results[0].push(natural);
        results[1].push(damage);
        results[3].push(environment);
        for (id, m) in [2, 4].into_iter().zip(&variants) {
            results[id].push([
                observe(&m[0], &agents[0].p, x, None)?,
                observe(&m[1], &agents[1].p, x, None)?,
            ]);
        }
    }
    let info = [
        ("N", json!({})),
        ("A", json!({"channel":channel,"amplitude":magnitude})),
        ("B", json!({"other":other,"fraction":alpha})),
        ("C", json!({"shift":shift,"partial":partial})),
        ("D", json!({"init":fresh_seed})),
    ];
    Ok(info
        .into_iter()
        .zip(results)
        .map(|((cause, param), v)| {
            (
                cause,
                Window {
                    pairs: v.try_into().unwrap(),
                },
                param,
            )
        })
        .collect())
}

fn collections(held: bool) -> Fallible<Vec<Vec<Item>>> {
    let domains: &[&[&str]] = if held {
        &[&["dev", "test"], &["fresh", "far", "sealed", "novel"]]
    } else {
        &[&["train"], &["transfer"]]
    };
    domains
        .iter()
        .map(|parts| {
            let mut all = vec![];
            for name in *parts {
                all.extend(eval::cases(name)?.into_iter().filter(|x| x.b != 0));
            }
            Ok(all)
        })
        .collect()
}
fn pool_check() -> Fallible<()> {
    let mut old = BTreeSet::new();
    let mut inputs = BTreeSet::new();
    for x in collections(false)?.into_iter().flatten() {
        old.insert(x.group);
        inputs.insert(key(Task::from(&x)));
    }
    for x in collections(true)?.into_iter().flatten() {
        if old.contains(&x.group) || inputs.contains(&key(Task::from(&x))) {
            return Err(format!("family crosses blind split {x:?}").into());
        }
    }
    Ok(())
}
pub(super) fn generate(root: &Path, snaps: &Path, new: &Path, small: usize) -> Fallible<()> {
    if ![0, 4, 6, 8].contains(&small) {
        return Err("unknown comparison".into());
    }
    pool_check()?;
    fs::create_dir(new)?;
    let public = new.join("observations");
    let private = new.join("sealed");
    fs::create_dir(&public)?;
    fs::create_dir(&private)?;
    for seed in SEEDS {
        for held in [false, true] {
            let role = if held { "hold" } else { "learn" };
            let name = format!("{role}-{seed}.jsonl");
            let mut rng = SplitMix64::new(500200 + seed + 100 * u64::from(held));
            let mut data = vec![];
            let mut id = 0;
            let branches = if held {
                ["located", "random"]
            } else {
                ["uniform", "focus"]
            };
            for arm in branches {
                let mut agents = [
                    Agent::open(root, snaps, seed, "parent")?,
                    Agent::open(root, snaps, seed, arm)?,
                ];
                for (di, domain) in collections(held)?.iter().enumerate() {
                    for op in 0..4 {
                        let mut items: Vec<_> =
                            domain.iter().filter(|x| x.op == op).cloned().collect();
                        for rep in 0..8 {
                            shuffle(&mut items, &mut rng);
                            let mut panel =
                                items.get(..WINDOW).ok_or("too few questions")?.to_vec();
                            if held && di == 1 && small > 0 {
                                // Drawing probes must not advance the intervention stream.
                                let mut alternate: Vec<_> = collections(true)?
                                    .remove(0)
                                    .into_iter()
                                    .filter(|x| x.op == op)
                                    .collect();
                                shuffle(
                                    &mut alternate,
                                    &mut SplitMix64::new(905200 + seed * 1000 + id as u64),
                                );
                                panel[WINDOW - small..]
                                    .clone_from_slice(&alternate[WINDOW - small..WINDOW]);
                            }
                            let qs = panel.as_slice();
                            let cases = block(&mut agents, qs, rep, &mut rng)?;
                            let normal = &cases[0].1;
                            for (condition, w, info) in &cases {
                                let line = serde_json::to_vec(&w)?;
                                let correct = [0, 1].map(|i| {
                                    w.pairs
                                        .iter()
                                        .filter(|p| p[i].emitted == Some(p[i].observed))
                                        .count()
                                });
                                let meta = Truth {
                                    digest: hash(&line),
                                    block: id,
                                    seed,
                                    branch: arm.into(),
                                    domain: ["near", "extended"][di].into(),
                                    condition: condition.to_string(),
                                    inputs: qs.iter().map(|x| key(Task::from(x))).collect(),
                                    intervention: info.clone(),
                                    correct,
                                    modified_answers: w
                                        .pairs
                                        .iter()
                                        .zip(&normal.pairs)
                                        .filter(|(a, b)| a[1].emitted != b[1].emitted)
                                        .count(),
                                    changed_receipts: w
                                        .pairs
                                        .iter()
                                        .filter(|p| p[0].observed != p[1].observed)
                                        .count(),
                                };
                                data.push((line, meta));
                            }
                            id += 1;
                        }
                    }
                }
                for a in agents {
                    a.check()?;
                }
            }
            if data.len() != ROWS {
                return Err("unexpected window count".into());
            }
            shuffle(&mut data, &mut rng);
            let mut obs = BufWriter::new(fs::File::create_new(public.join(&name))?);
            let mut key = BufWriter::new(fs::File::create_new(private.join(&name))?);
            for (bytes, t) in data {
                obs.write_all(&bytes)?;
                obs.write_all(b"\n")?;
                serde_json::to_writer(&mut key, &t)?;
                key.write_all(b"\n")?;
            }
            obs.flush()?;
            key.flush()?;
            println!("{name}  {ROWS} blind windows  {id} matched blocks");
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_families_and_sufficient_items() -> Fallible<()> {
        pool_check()?;
        for h in [false, true] {
            for d in collections(h)? {
                for j in 0..4 {
                    assert!(d.iter().filter(|q| q.op == j).count() >= WINDOW);
                }
            }
        }
        Ok(())
    }
    #[test]
    fn injection_is_copy_only_and_local() -> Fallible<()> {
        let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
        let m = GeneralCraLm::new(cfg, init_lm(&cfg, 77))?;
        let fp = policy_fingerprint(&m);
        let tmp = disrupted(&m, 4, 0.18, &mut SplitMix64::new(3));
        let b = substitute(&m, 1, &embedding(&m, 0));
        for (name, t) in m.weights().iter() {
            for (i, v) in t.data().iter().enumerate() {
                assert_eq!(
                    *v != tmp.weights().tensor(name).unwrap().data()[i],
                    name == engine::MATRIX && i / 32 == 4
                );
                assert_eq!(
                    *v != b.weights().tensor(name).unwrap().data()[i],
                    name == EMB && i / 32 == 11
                );
            }
        }
        assert_eq!(fp, policy_fingerprint(&m));
        Ok(())
    }
}
