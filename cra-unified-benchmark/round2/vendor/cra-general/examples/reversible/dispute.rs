use super::*;
use cra_general::reversible::dispute::Probe;

// Additional retention control. Old consistent predictions are constraints
// only. Never insert an imagined observation into the verified archive.
fn constrain(unit: &Unit, old: &GeneralCraLm, m: &mut GeneralCraLm, data: &[Example]) -> R<usize> {
    let symbols: std::collections::BTreeSet<_> = data.iter().flat_map(|x| x.ports).collect();
    let kinds: std::collections::BTreeSet<_> = data.iter().map(|x| x.kind).collect();
    let mut constraints = data.to_vec();
    for kind in kinds {
        for &a in &symbols {
            for &b in &symbols {
                let r = unit.solve(
                    old,
                    &[Edge {
                        kind,
                        nodes: [0, 1, 2],
                    }],
                    &[Some(a), Some(b), None],
                )?;
                if r.status != Outcome::Complete || !r.cross_consistent {
                    continue;
                }
                let ports = [a, b, r.values[2].unwrap()];
                if constraints.iter().any(|x| {
                    x.kind == kind
                        && x.ports.iter().zip(ports).filter(|(u, v)| **u == *v).count() >= 2
                }) {
                    continue;
                }
                constraints.push(Example { kind, ports });
            }
        }
    }
    let mut trial = m.clone();
    let h = unit.fit(&mut trial, &constraints, 3000, 1.)?;
    if h.last() == Some(&0) {
        *m = trial;
        Ok(constraints.len() - data.len())
    } else {
        Ok(0)
    }
}
fn experiment(out: &Path, seed: u64) -> R<()> {
    let src = Path::new("experiments/runs/cra-reversible-v1/paired/strict");
    let parent = Trainer::load_checkpoint(src.join(format!("packed-{seed}.ckpt")))?;
    let layout = format!("layout-{seed}.json");
    let unit: Unit = serde_json::from_slice(&fs::read(src.join(&layout))?)?;
    let (train, test) = pool(seed);
    let (set, groups) = split(&train, seed, false);
    let archive: Vec<_> = set
        .iter()
        .filter(|x| !groups.contains(&key(x.1)))
        .map(|&(kind, ports)| Example { kind, ports })
        .collect();
    assert_eq!(archive.len(), 84);
    let mut reports = vec![];
    for blind in std::iter::once(None).chain(groups.iter().copied().map(Some)) {
        let world: std::collections::BTreeMap<_, _> = train
            .iter()
            .filter(|q| {
                [0, 4]
                    .iter()
                    .all(|&i| Some(key([q[i], q[i + 2], q[i + 4]])) != blind)
            })
            .map(|q| {
                (
                    Probe(q[0], (q[1] - 16) as usize, q[2], (q[5] - 16) as usize, q[6]),
                    [q[4], q[8]],
                )
            })
            .collect();
        let mut budget = 6;
        for arm in ["active", "random", "retained"] {
            let mut m = parent.model().clone();
            let mut data = archive.clone();
            let mut rng = SplitMix64::new(seed + 134);
            let mut requests = [0; 2];
            let log = unit.investigate(
                &mut m,
                &mut data,
                budget,
                |p| world.contains_key(&p),
                |p, i| {
                    requests[i] += 1;
                    world[&p][i]
                },
                (arm == "random").then_some(&mut rng),
            )?;
            budget = log.len();
            assert!(data.iter().all(|x| Some(key(x.ports)) != blind));
            let anchors = if arm == "retained" && !log.is_empty() {
                constrain(&unit, parent.model(), &mut m, &data)?
            } else {
                0
            };
            let mut local = vec![];
            for &(kind, ports) in &set {
                if blind.is_some() && Some(key(ports)) != blind {
                    continue;
                }
                let mut hits = vec![];
                for i in 0..3 {
                    let mut v = ports.map(Some);
                    v[i] = None;
                    let s = unit.solve(
                        &m,
                        &[Edge {
                            kind,
                            nodes: [0, 1, 2],
                        }],
                        &v,
                    )?;
                    hits.push(s.status == Outcome::Complete && s.values == ports.map(Some));
                }
                local.push(json!([kind, ports, hits]));
            }
            reports.push(json!({"anchors":anchors,"arm":arm,"blind":blind,"log":log,"requests":requests,"size":data.len(),"local":local}));
            if blind.is_none() {
                let dir = out.join(arm);
                Trainer::new(m, *parent.config())?
                    .save_checkpoint(dir.join(format!("packed-{seed}.ckpt")))?;
                fs::copy(src.join(&layout), dir.join(&layout))?;
                let checkpoint = Trainer::load_checkpoint(dir.join(format!("packed-{seed}.ckpt")))?;
                let m = checkpoint.model();
                assert_eq!(
                    m.weights().iter().map(|(_, w)| w.numel()).sum::<usize>(),
                    8478
                );
                Trainer::new(unit.shared(m)?, *parent.config())?
                    .save_checkpoint(dir.join(format!("grown-{seed}.ckpt")))?;
                fs::write(
                    dir.join(format!("test-{seed}.json")),
                    serde_json::to_vec(&cases(&unit, m, &test, false)?)?,
                )?;
                fs::write(
                    dir.join(format!("long-{seed}.json")),
                    serde_json::to_vec(&long_test(&unit, m, seed, false)?)?,
                )?;
            }
        }
    }
    fs::write(
        out.join(format!("audit-{seed}.json")),
        serde_json::to_vec(&reports)?,
    )?;
    Ok(())
}
pub fn run(out: &Path) -> R<()> {
    fs::create_dir(out)?;
    for arm in ["active", "random", "retained"] {
        fs::create_dir(out.join(arm))?;
    }
    std::thread::scope(|s| {
        let jobs = [101, 211, 307].map(|seed| s.spawn(move || experiment(out, seed)));
        for j in jobs {
            j.join().unwrap()?;
        }
        Ok(())
    })
}
