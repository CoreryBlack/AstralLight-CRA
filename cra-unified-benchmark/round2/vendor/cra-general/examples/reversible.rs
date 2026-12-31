//! Two opaque relations. Only this generator and the evaluator know arithmetic.
use cra_general::{
    lm::GeneralCraLm,
    reversible::{Edge, Example, Outcome, Unit},
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::json;
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Trace = [u32; 9];
fn pool(seed: u64) -> (Vec<Trace>, Vec<Trace>) {
    let mut rows = vec![];
    let mut rng = SplitMix64::new(seed + 0x92381);
    for a in 0..10i32 {
        for b in 0..10i32 {
            for c in 0..10i32 {
                for i in 0..2 {
                    for j in 0..2 {
                        let d = if i == 0 { a + b } else { a - b };
                        let e = if j == 0 { d + c } else { d - c };
                        if (0..10).contains(&d) && (0..10).contains(&e) {
                            rows.push([a, 16 + i, b, 14, d, 16 + j, c, 14, e].map(|x| x as u32));
                        }
                    }
                }
            }
        }
    }
    for i in (1..rows.len()).rev() {
        rows.swap(i, rng.next_u64() as usize % (i + 1));
    }
    let test = rows.split_off(rows.len() - 128);
    (rows, test)
}
fn key(mut x: [u32; 3]) -> [u32; 3] {
    x.sort();
    x
}
fn cases(unit: &Unit, m: &GeneralCraLm, test: &[Trace], flip: bool) -> R<serde_json::Value> {
    let mut reports = vec![];
    for q in test {
        let edges = [0, 4].map(|i| Edge {
            kind: (q[i + 1] - 16) as usize ^ usize::from(flip),
            nodes: [i / 2, i / 2 + 1, i / 2 + 2],
        });
        let truth = [q[0], q[2], q[4], q[6], q[8]];
        let mut outputs = vec![];
        for hidden in [
            &[2, 4][..],
            &[0, 2],
            &[1, 2],
            &[2, 3],
            &[2],
            &[0],
            &[1],
            &[3],
            &[0, 1, 2],
        ] {
            let mut known = truth.map(Some);
            for &i in hidden {
                known[i] = None;
            }
            outputs.push(unit.solve(m, &edges, &known)?);
        }
        let mut wrong = truth.map(Some);
        wrong[4] = Some((truth[4] + 1) % 10);
        outputs.push(unit.solve(m, &edges, &wrong)?);
        reports.push(json!([q, outputs]));
    }
    Ok(json!(reports))
}
fn run(root: &Path, seed: u64, arm: &str) -> R<()> {
    let parent = Trainer::load_checkpoint(format!(
        "experiments/runs/cra-unified-v1/linked/grown-{seed}.ckpt"
    ))?;
    let (train, test) = pool(seed);
    let flip = arm == "swapped";
    let (set, groups) = split(&train, seed, flip);
    let omitted = if arm == "strict" { &groups[..] } else { &[] };
    let data: Vec<_> = set
        .iter()
        .filter(|x| !omitted.contains(&key(x.1)))
        .map(|&(kind, ports)| Example { kind, ports })
        .collect();
    let mut m = parent.model().clone();
    assert_eq!(
        m.weights().iter().map(|(_, v)| v.numel()).sum::<usize>(),
        8478
    );
    let unit = Unit::allocate(&m, [10, 11], 14)?;
    unit.initialize(&mut m)?;
    let hist = unit.fit(&mut m, &data, 3000, 1.)?;
    if arm == "route" {
        unit.remove_residual(&mut m)?;
    }
    eprintln!(
        "{arm} {seed} {} {:?} {} {} {}",
        data.len(),
        unit.routes(&m)?,
        hist[0],
        hist.len(),
        hist.last().unwrap()
    );
    let packed = root.join(format!("packed-{seed}.ckpt"));
    let meta = root.join(format!("layout-{seed}.json"));
    Trainer::new(m, *parent.config())?.save_checkpoint(&packed)?;
    fs::write(&meta, serde_json::to_vec(&unit)?)?;
    let checkpoint = Trainer::load_checkpoint(packed)?;
    let m = checkpoint.model();
    let unit: Unit = serde_json::from_slice(&fs::read(meta)?)?;
    // Materialise tied parameters only for compatibility with historical tests.
    Trainer::new(unit.shared(m)?, *parent.config())?
        .save_checkpoint(root.join(format!("grown-{seed}.ckpt")))?;
    let traces = cases(&unit, m, &test, flip)?;
    fs::write(
        root.join(format!("long-{seed}.json")),
        serde_json::to_vec(&long_test(&unit, m, seed, flip)?)?,
    )?;
    let mut local = vec![];
    for (kind, ports) in set {
        let edge = Edge {
            kind,
            nodes: [0, 1, 2],
        };
        let mut hits = vec![];
        for i in 0..3 {
            let mut x = ports.map(Some);
            x[i] = None;
            let s = unit.solve(m, &[edge], &x)?;
            hits.push(s.status == Outcome::Complete && s.values == ports.map(Some));
        }
        local.push(json!([kind, ports, omitted.contains(&key(ports)), hits]));
    }
    fs::write(
        root.join(format!("test-{seed}.json")),
        serde_json::to_vec(
            &json!({"arm":arm,"seed":seed,"routes":unit.routes(m)?,"training":data.len(),"errors":hist,"local":local,"traces":traces}),
        )?,
    )?;
    Ok(())
}
type Groups = (std::collections::BTreeSet<(usize, [u32; 3])>, Vec<[u32; 3]>);
fn split(train: &[Trace], seed: u64, flip: bool) -> Groups {
    let set: std::collections::BTreeSet<_> = train
        .iter()
        .flat_map(|q| {
            [0, 4].map(|i| {
                (
                    (q[i + 1] - 16) as usize ^ usize::from(flip),
                    [q[i], q[i + 2], q[i + 4]],
                )
            })
        })
        .collect();
    let mut groups: Vec<_> = set
        .iter()
        .map(|x| key(x.1))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut rng = SplitMix64::new(seed + 81244);
    for i in (1..groups.len()).rev() {
        groups.swap(i, rng.next_u64() as usize % (i + 1));
    }
    groups.truncate(groups.len() / 4);
    (set, groups)
}

#[path = "reversible/dispute.rs"]
mod dispute;
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() == 4 && args[2] == "retest" {
        let root = Path::new(&args[1]);
        let source = Path::new(&args[3]);
        fs::create_dir(root)?;
        for seed in [101, 211, 307] {
            let t = Trainer::load_checkpoint(source.join(format!("packed-{seed}.ckpt")))?;
            let unit: Unit =
                serde_json::from_slice(&fs::read(source.join(format!("layout-{seed}.json")))?)?;
            let (_, test) = pool(seed);
            fs::write(
                root.join(format!("test-{seed}.json")),
                serde_json::to_vec(&cases(&unit, t.model(), &test, false)?)?,
            )?;
            fs::write(
                root.join(format!("long-{seed}.json")),
                serde_json::to_vec(&long_test(&unit, t.model(), seed, false)?)?,
            )?;
        }
        return Ok(());
    }
    if args.len() == 3 && args[2] == "dispute" {
        return dispute::run(Path::new(&args[1]));
    }
    if args.len() != 3 || !matches!(args[2].as_str(), "full" | "strict" | "route" | "swapped") {
        return Err("reversible OUT full|strict|route|swapped".into());
    }
    let root = Path::new(&args[1]);
    fs::create_dir(root)?;
    let arm = args[2].as_str();
    std::thread::scope(|s| {
        let jobs = [101, 211, 307].map(|seed| s.spawn(move || run(root, seed, arm)));
        for j in jobs {
            j.join().unwrap()?;
        }
        Ok(())
    })
}

// A fresh chain world. Labels are constructed here only, never by Unit.
// Reverse edge order to prevent using the supplied order as the schedule.
fn long_test(unit: &Unit, m: &GeneralCraLm, seed: u64, flip: bool) -> R<serde_json::Value> {
    let mut r = SplitMix64::new(seed + 0x712b5);
    let mut cases = vec![];
    for depth in [4, 8, 16] {
        for _ in 0..32 {
            let mut truth = vec![(r.next_u64() % 10) as u32];
            let mut edges = vec![];
            let mut ops = vec![];
            for j in 0..depth {
                let a = truth[2 * j];
                let b = (r.next_u64() % 10) as u32;
                let op = (r.next_u64() % 2) as usize;
                let z = if op == 0 {
                    (a + b) % 10
                } else {
                    (a + 10 - b) % 10
                };
                // Stay in the ordinary single digit domain by changing operand,
                // never by training or testing modular arithmetic.
                let operand = a.abs_diff(z);
                let kind = if a == z { op } else { usize::from(a > z) };
                ops.push(kind);
                edges.push(Edge {
                    kind: kind ^ usize::from(flip),
                    nodes: [2 * j, 2 * j + 1, 2 * j + 2],
                });
                truth.extend([operand, z]);
            }
            edges.reverse();
            let mut results = vec![];
            for keep in [0, 2 * depth] {
                let input: Vec<_> = truth
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i % 2 == 1 || i == keep).then_some(v))
                    .collect();
                results.push(unit.solve(m, &edges, &input)?);
            }
            cases.push(json!([truth, ops, results]));
        }
    }
    Ok(json!(cases))
}
