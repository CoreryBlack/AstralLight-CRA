use cra_general::{
    reversible::fold::{
        Fold, Reader,
        circuit::morph::{Graph, Morph, weave::relay::Arm},
    },
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::json;
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error>>;
fn draw(r: &mut SplitMix64, n: usize, b: u64) -> Vec<f64> {
    (0..n)
        .map(|_| (r.next_u64() % (2 * b + 1)) as f64 - b as f64)
        .collect()
}
fn layout(r: &mut SplitMix64, n: usize) -> Vec<usize> {
    let mut p: Vec<_> = (0..n).collect();
    for j in 1..n {
        p.swap(j, r.next_u64() as usize % (j + 1))
    }
    p
}
use cra_general::reversible::fold::circuit::morph::novelty::{Acquired, Archive, Mode};
const CAP: usize = 98304;
fn world(t: usize, p: &[usize], x: &[f64]) -> f64 {
    let [a, b, c, d, e, f, g, h] = std::array::from_fn(|i| x[p[i]]);
    match t {
        0 => 3. + a * a + b * b + c * c + d * d + e * e,
        1 => (1. + a * a) * (1. + b * b) * (1. + c * c) * (1. + d * d),
        2 => 5. + a * a + a + b * b + b + c * c + c + d * d + d + e * e + e,
        3 => 2. * (1. + a * a) * (1. + b * b) * (1. + c * c),
        4 => 2. + a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h,
        5 => 5. + a * b + c * d + e * f + g * h,
        6 => 1. + a * a + b * c + d * e + f * f + g * h,
        7 => 3. + a * a * a + b * b * b + c * c * c + d * d * d + e * e * e,
        8 => (1. + a * b) * (1. + c * d) * (1. + e * f) * (1. + g * h),
        9 => (1. + a * a) * (1. + b * c) * (1. + d * e) * (1. + f * f),
        10 => 2. * (1. + a * a) * (1. + b * b) * (1. + c * c) * (1. + d * d),
        11 => 3. * (1. + a * b) * (1. + c * d) * (1. + e * f),
        12 => 4. + a * b + a + c * d + c + e * f + e + g * h + g,
        13 => 1. + (a + b) * (a + b) + (c + d) * (c + d) + (e + f) * (e + f),
        14 => 2. + a * b * c + d * e * f + g * h,
        15 => (1. + a * b + c * d) * (1. + e * f + g * h),
        16 => 1. + a * b + b * c + c * d + d * e + e * f + f * g + g * h,
        17 => 1. + a * b * c * d + e * f * g * h,
        18 => 2. + (a - b) * (a - b) + (c - d) * (c - d) + e * f,
        19 => 1. + a * b * c + d * e + f * g + h * h,
        20 => (1. + a * b * c) * (1. + d * e) * (1. + f * g),
        21 => 2. + a.abs() * b + c * d.abs() + e * f.abs() + g.abs() * h,
        22 => 3. + a * b + c * d + e * f + g * h + if a < 0. && c < 0. && e < 0. { 1. } else { 0. },
        23 => 4. + a * b + a * c + a * d + a * e + a * f + a * g + a * h,
        24 => 3. + a * a * b + c * c * d + e * e * f,
        25 => (1. + a * b) * (1. + b * c) * (1. + c * d) * (1. + d * e),
        26 => 1. + (a + b) * (c + d) + (e + f) * (g + h),
        27 => 1. + a * b + b * c + c * d + d * e + e * f + e * g + e * h,
        28 => 2. + (a + b) * (a + b) + c * d * e + f * g + h * h,
        29 => (1. + a * a) * (1. + b * c) * (1. + c * d) * (1. + e * f),
        30 => 3. + a * b * c + d * e * f + g * g + h * h,
        31 => 2. + a * b + b * c + d * e + e * f + g * h,
        32 => (1. + a * b) * (1. + b * c) * (1. + d * e) * (1. + e * f),
        33 => 3. + a * b + b * c + c * d + d * e + f * g * h,
        34 => 1. + a * b + b * c + c * d + d * a + e * f,
        _ => unreachable!(),
    }
}
fn legacy(
    a: &Morph,
    net: &Reader,
    n: usize,
    seed: u64,
    y: impl Fn(&[f64]) -> f64,
    arm: &str,
    trace: &mut Vec<Vec<f64>>,
) -> R<(Graph, usize, usize)> {
    let mut g = Graph::default();
    let mut r = SplitMix64::new(seed);
    let mut cost = 0;
    let mut calls = 0;
    for j in 0..4 {
        let x = draw(&mut r, n, 3);
        let mut probe = SplitMix64::new(seed + 200 + j);
        let mut act = |q: &[f64]| {
            if trace.len() < 1024 {
                trace.push(q.to_vec())
            }
            y(q)
        };
        if arm == "M" {
            let (rep, l) = a.plastic(net, &mut g, &mut probe, &x, y(&x), &mut act, CAP)?;
            cost += l.work;
            calls += rep.calls
        } else {
            let (rep, e) = a.relay(
                net,
                &mut g,
                &mut probe,
                &x,
                y(&x),
                &mut act,
                Arm::Adaptive,
                CAP,
            )?;
            cost += e.log.work;
            calls += rep.calls
        }
    }
    Ok((g, cost, calls))
}
fn train(a: &Morph, net: &Reader, seed: u64, dir: &Path) -> R<()> {
    let mut archive = Archive::default();
    let mut shuffled = Archive::default();
    let mut rng = SplitMix64::new(seed + 501211);
    for episode in 0..16 {
        let t = episode % 4;
        let p = layout(&mut rng, 8);
        let y = |x: &[f64]| world(t, &p, x);
        let mut observations = vec![];
        let key = rng.next_u64() >> 3;
        let (m, _, _) = legacy(a, net, 8, key, y, "M", &mut observations)?;
        let (l, _, _) = legacy(a, net, 8, key, y, "L", &mut observations)?;
        let rows: Vec<_> = (0..12).map(|_| draw(&mut rng, 8, 5)).collect();
        let feedback: Vec<_> = rows
            .into_iter()
            .map(|x| {
                let v = y(&x);
                (x, v)
            })
            .collect();
        let state = rng.next_u64();
        let log = archive.after_failure(
            net,
            &[&m, &l],
            &feedback,
            &observations,
            &mut SplitMix64::new(state),
            y,
            CAP,
            false,
        );
        let control = shuffled.after_failure(
            net,
            &[&m, &l],
            &feedback,
            &observations,
            &mut SplitMix64::new(state),
            y,
            CAP,
            true,
        );
        let failure = log.is_some();
        let stats = log.zip(control);
        println!(
            "{}",
            json!({"seed":seed,"episode":episode,"train":t,"failure":failure,"methods":archive.len(),"shuffled":shuffled.len(),"stats":stats})
        );
    }
    for (name, b) in [("archive", archive), ("shuffled", shuffled)] {
        let bytes = serde_json::to_vec_pretty(&b)?;
        assert_eq!(serde_json::from_slice::<Archive>(&bytes)?, b);
        fs::write(dir.join(format!("{name}-{seed}.json")), bytes)?;
    }
    Ok(())
}
fn test(a: &Morph, net: &Reader, seed: u64, dir: &Path, count: u64, salt: u64) -> R<()> {
    let load = |name: &str| -> R<Archive> {
        Ok(serde_json::from_slice(&fs::read(
            dir.join(format!("{name}-{seed}.json")),
        )?)?)
    };
    let archive = load("archive")?;
    let shuffled = load("shuffled")?;
    for n in [8, 16, 32] {
        for case in 0..count {
            let key = salt + case * 1000 + n as u64;
            let mut rng = SplitMix64::new(key);
            let p = layout(&mut rng, n);
            for t in 4..35 {
                let y = |x: &[f64]| world(t, &p, x);
                let blind: Vec<_> = (0..64).map(|_| draw(&mut rng, n, 8)).collect();
                let probes: Vec<_> = (0..16)
                    .map(|_| {
                        (0..n)
                            .map(|_| (rng.next_u64() % 5 + 1) as f64)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let trial = seed + key * 100 + t as u64;
                for name in ["M", "L"] {
                    let (g, cost, calls) = legacy(a, net, n, trial, y, name, &mut Vec::new())?;
                    let hit = blind
                        .iter()
                        .filter(|x| g.predict(net, x) == Some(y(x)))
                        .count();
                    println!(
                        "{}",
                        json!({"seed":seed,"case":case,"n":n,"t":t,"arm":name,"hit":hit,"work":cost,"calls":calls})
                    );
                }
                for (name, mode, b) in [
                    ("N", Mode::Learned, &archive),
                    ("Flat", Mode::Flat, &archive),
                    ("Raw", Mode::Raw, &archive),
                    ("NoCheck", Mode::NoCheck, &archive),
                    ("Direct", Mode::Direct, &archive),
                    ("Mixed", Mode::Mixed, &archive),
                    ("Disjoint", Mode::Disjoint, &archive),
                    ("Shuffled", Mode::Learned, &shuffled),
                ] {
                    let (mut model, log) =
                        b.acquire(net, n, &mut SplitMix64::new(trial), y, mode, CAP);
                    assert!(log.work <= CAP);
                    let mut hit = 0;
                    let mut correct = 0;
                    let mut rejected = 0;
                    let mut nodes = 0;
                    let mut signed = [0usize; 4];
                    if let Some(ref g) = model {
                        let data = serde_json::to_vec(g)?;
                        model = Some(serde_json::from_slice::<Acquired>(&data)?);
                        let c = model.as_ref().unwrap();
                        nodes = c.nodes();
                        hit = blind
                            .iter()
                            .filter(|x| c.predict(net, x) == Some(y(x)))
                            .count();
                        if name == "N" {
                            for x in &blind {
                                let z = y(x);
                                let good = c.challenge(b, net, x, z, y);
                                let bad = c.challenge(b, net, x, z + 1., y);
                                signed[0] += usize::from(good == Some(true));
                                signed[1] += usize::from(good == Some(false));
                                signed[2] += usize::from(bad == Some(false));
                                signed[3] += usize::from(bad == Some(true));
                            }
                            for x in &probes {
                                let truth = y(x);
                                correct +=
                                    usize::from(c.challenge(b, net, x, truth, y) == Some(true));
                                rejected += usize::from(
                                    c.challenge(b, net, x, truth + 1., y) == Some(false),
                                )
                            }
                        }
                    }
                    println!(
                        "{}",
                        json!({"seed":seed,"case":case,"n":n,"t":t,"arm":name,"hit":hit,"work":log.work,"calls":log.queries,"log":log,"nodes":nodes,"accept":correct,"reject":rejected,"signed":signed})
                    );
                }
            }
        }
    }
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let training = matches!(args.get(1).map(String::as_str),Some("train") if args.len()==3);
    if !training && !matches!(args.get(1).map(String::as_str),Some("test") if args.len()==5) {
        return Err("novelty train DIR | test DIR COUNT SALT".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let src = if training {
        Path::new("experiments/verification/cra-novelty-v1/baseline")
    } else {
        dir
    };
    for seed in [101, 211, 307] {
        let name = format!("fold-{seed}.json");
        let state = format!("state-{seed}.ckpt");
        let f: Fold = serde_json::from_slice(&fs::read(src.join(&name))?)?;
        let t = Trainer::load_checkpoint(src.join(&state))?;
        assert_eq!(
            t.model()
                .weights()
                .iter()
                .map(|(_, v)| v.numel())
                .sum::<usize>(),
            8478
        );
        let (a, m) = Morph::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        if training {
            train(&a, &net, seed, dir)?;
            for file in [name, state, format!("fold-{seed}.ckpt")] {
                fs::copy(src.join(&file), dir.join(&file))?;
            }
        } else {
            test(&a, &net, seed, dir, args[3].parse()?, args[4].parse()?)?;
        }
    }
    Ok(())
}
