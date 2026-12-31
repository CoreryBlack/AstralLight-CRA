use cra_general::{
    reversible::fold::{
        Fold, Reader,
        circuit::morph::{Graph, Morph, weave::recall::Arm},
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
// Hidden simulator only. The learner receives neither stage nor port identities.
fn world(t: usize, p: &[usize], x: &[f64]) -> f64 {
    let [a, b, c, d, e, f, g] = std::array::from_fn(|i| x[p[i]]);
    match t {
        0 => a + b * c,
        1 => a * b + c * d,
        2 => (a + b) * (c - d),
        3 => a * b + (c + d) * e,
        4 => (a - b) * (c + d * e),
        5 => a + b * c + d * e,
        6 => a + b * c + (d - e) * f,
        7 => (a + b * c) * (d - e) + f * g,
        8 => a * b + b * c + c * a + d,
        9 => (a - b * c) * (d + e * f) - g,
        10 => (a * b - c * d) * (e - f) + g,
        11 => a * b + b * c + c * d,
        12 => a * b - b * c + c * d - d * e,
        13 => a * a + b * c - a * d,
        14 => a * b + c * d + b * e - d * f,
        15 => a * b + b * c + c * d + d * e + e * a,
        16 => a * b - b * c + c * a - d * e + e * f,
        17 => a * b + c * d + a * c + b * d + e * f,
        18 => a * b * c + b * c * d + c * d * e + f,
        19 => (a * b + c) * (a * d + e) + b * f,
        20 => a * b + b * c + c * d + d * e + e * f + f * g + g * a,
        21 => a * b + b * c + c * a + d * e + e * f + f * d,
        22 => (a * b + c) * (a * b + d) + e,
        23 => a * b - b * c + c * d + d * a + e * b - f * c + g,
        24 => (a * b + c) * (a * b - e) + f * g,
        25 => (a * c + b) * (a * e + d) + c * f + g,
        26 => a * b * c + a * b * d + b * d * e - f,
        27 => (a + b * c) * (e + b * f) - d,
        32 => a * b + c * d - d * e + e * f + b * g,
        33 => (a * c + d) * (a * c - f) + e * g - b,
        34 => (a * c + d) * (a * f + e) + c * b - g,
        35 => (a * b + c) * (a * b + e) * (a * b - f) - d,
        28 => a * b * c + b * c * d + c * d * e + d * e * f,
        29 => (a * b + c) * (a * b + d) + e * f + g,
        30 => (a * b + c) * (a * d + e) + b * f + g,
        31 => (a * b + c) * (a * b + d) * (a * b + e) + f,
        _ => unreachable!(),
    }
}
const CAP: usize = 65536;
fn fit(a: &Morph, net: &Reader, seed: u64, count: usize) -> R<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut score = 0.;
    for j in 0..count {
        let p = layout(&mut rng, 8);
        let t = [24, 25, 26, 27, 11, 12, 32, 33, 34][j % 9];
        let cap = [CAP / 2, CAP * 3 / 4, CAP, CAP * 2][(j / 9 + seed as usize % 4) % 4];
        let y = |x: &[f64]| world(t, &p, x);
        let mut g = Graph::default();
        let x = draw(&mut rng, 8, 5);
        let (_, z) = a.recall(
            net,
            &mut g,
            &mut SplitMix64::new(rng.next_u64()),
            &x,
            y(&x),
            y,
            Arm::Adaptive,
            cap,
            false,
        )?;
        let mut valid = true;
        for _ in 0..6 {
            let q = draw(&mut rng, 8, 12);
            valid &= g.predict(net, &q) == Some(y(&q))
        }
        if valid {
            score += 1. + 0.05 * z.shared as f64 / z.used.max(1) as f64
        }
        score -= 0.04 * (z.calls + z.ranked * 8 + z.previews * 2) as f64 / cap as f64;
    }
    Ok(score)
}
fn train(a: &mut Morph, net: &Reader, seed: u64) -> R<()> {
    // Keep the address-stage ranker and calibrate only its gate under
    // changing resource limits. Score every trial on the same episodes.
    let mut r = SplitMix64::new(seed + 69691);
    let mut winner = a.w;
    let mut best = f64::NEG_INFINITY;
    let scale = a.w[2..5].iter().map(|v| v.abs()).sum::<f64>();
    let s = r.next_u64();
    for trial in 1..=16 {
        a.w[5] = scale * trial as f64 / 40.;
        let score = fit(a, net, s, 144)?;
        eprintln!("{seed} {trial} {score:.3} {:?}", a.w);
        if score > best {
            best = score;
            winner = a.w
        }
    }
    a.w = winner;
    eprintln!("{seed} final {best:.3} {winner:?}");
    Ok(())
}
fn test(
    a: &Morph,
    net: &Reader,
    seed: u64,
    n: usize,
    case: u64,
    dir: &Path,
    key: u64,
    cap: usize,
    metered: bool,
) -> R<()> {
    let mut rng = SplitMix64::new(key);
    let p = layout(&mut rng, n);
    let mut graphs: [Graph; 4] = Default::default();
    for (step, t) in [0, 8, 18, 19, 22, 7, 23, 28, 29, 30, 31, 0]
        .into_iter()
        .enumerate()
    {
        let y = |q: &[f64]| world(t, &p, q);
        let stream: Vec<_> = (0..4).map(|_| draw(&mut rng, n, 5)).collect();
        let blind: Vec<_> = (0..32).map(|_| draw(&mut rng, n, 15)).collect();
        let chain: Vec<_> = (0..32).map(|_| draw(&mut rng, n, 2)).collect();
        for (g, arm) in graphs
            .iter_mut()
            .zip([Arm::Adaptive, Arm::Keep, Arm::NoWake, Arm::Direct])
        {
            let mut stats = [0usize; 15];
            let mut before = 0;
            let mut probe = None;
            for (j, x) in stream.iter().enumerate() {
                before += usize::from(g.predict(net, x) == Some(y(x)));
                let old = g.clone();
                let mut pr = SplitMix64::new(seed + key * 100 + step as u64 * 5 + j as u64);
                let (r, z) = a.recall(net, g, &mut pr, x, y(x), y, arm, cap, metered)?;
                assert!(
                    z.calls
                        + if metered {
                            2 * z.previews + 8 * z.ranked
                        } else {
                            0
                        }
                        <= cap
                );
                if !r.accepted {
                    assert_eq!(&old, g)
                } else {
                    probe = z.probe
                }
                for (s, v) in stats.iter_mut().zip([
                    r.calls,
                    r.pairs,
                    z.calls,
                    z.ranked,
                    z.rounds,
                    z.sleeps,
                    z.wakes,
                    z.used,
                    z.late,
                    z.recalled,
                    z.shared,
                    z.weak_wake,
                    z.exhausted as usize,
                    r.accepted as usize,
                    z.previews,
                ]) {
                    *s += v
                }
            }
            let bytes = serde_json::to_vec(g)?;
            *g = serde_json::from_slice(&bytes)?;
            if arm == Arm::Adaptive && case == 0 {
                fs::write(dir.join(format!("graph-{seed}-{n}-{t}.json")), bytes)?
            }
            let hit = blind
                .iter()
                .filter(|x| g.predict(net, x) == Some(y(x)))
                .count();
            let mut cut = None;
            if let Some(id) = probe {
                let mut state = serde_json::to_value(&*g)?;
                for node in state["nodes"].as_array_mut().unwrap() {
                    for slot in 1..=2 {
                        if node[slot] == id {
                            node[slot] = json!(p[7])
                        }
                    }
                }
                let damaged: Graph = serde_json::from_value(state)?;
                cut = Some(
                    blind
                        .iter()
                        .filter(|x| damaged.predict(net, x) == Some(y(x)))
                        .count(),
                );
            }
            let mut seq = 0;
            let mut ticks = 0;
            for chunk in chain.chunks(4) {
                let mut pred = Some(1.);
                let mut real = 1.;
                let mut ok = true;
                for x in chunk {
                    let mut q = x.clone();
                    q[p[if t == 31 { 5 } else { 0 }]] = real;
                    real = y(&q);
                    assert!(real.abs() <= 9007199254740991.);
                    pred = pred.and_then(|v| {
                        q[p[if t == 31 { 5 } else { 0 }]] = v;
                        g.predict(net, &q)
                    });
                    ok &= pred == Some(real);
                    ticks += usize::from(pred == Some(real))
                }
                seq += usize::from(ok)
            }
            println!(
                "{}",
                json!({"seed":seed,"n":n,"case":case,"step":step,"t":t,"arm":format!("{arm:?}"),"cap":cap,"stats":stats,"before":before,"hit":hit,"ticks":ticks,"seq":seq,"cut":cut,"shape":g.structure()})
            );
        }
    }
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3
        || matches!(args[1].as_str(), "test" | "meter") && args.len() != 6
        || args[1] == "reload" && args.len() != 4
    {
        return Err("recall train|test|meter|reload DIR [cases key cap]".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let src = if args[1] == "train" {
        Path::new(args.get(3).ok_or("train requires previous directory")?)
    } else {
        dir
    };
    for seed in [101, 211, 307] {
        let layout_name = format!("fold-{seed}.json");
        let state = format!("state-{seed}.ckpt");
        let f: Fold = serde_json::from_slice(&fs::read(src.join(&layout_name))?)?;
        let t = Trainer::load_checkpoint(src.join(&state))?;
        let (mut a, m) = Morph::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        match args[1].as_str() {
            "train" => {
                train(&mut a, &net, seed)?;
                let packed = a.pack(&f, &m)?;
                assert_eq!(
                    packed
                        .weights()
                        .iter()
                        .map(|(_, w)| w.numel())
                        .sum::<usize>(),
                    8478
                );
                assert_eq!(Morph::unpack(&f, &packed)?.0.w, a.w);
                Trainer::new(packed, *t.config())?.save_checkpoint(dir.join(state))?;
                fs::copy(src.join(&layout_name), dir.join(layout_name))?;
            }
            "test" | "meter" => {
                Trainer::new(m, *t.config())?
                    .save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
                for n in [8, 32, 128] {
                    for case in 0..args[3].parse()? {
                        test(
                            &a,
                            &net,
                            seed,
                            n,
                            case,
                            dir,
                            args[4].parse::<u64>()? + case * 1000 + n as u64,
                            args[5].parse()?,
                            args[1] == "meter",
                        )?
                    }
                }
            }
            "reload" => {
                let mut r = SplitMix64::new(seed + 451987);
                for t in [18, 19, 22, 28, 29, 30] {
                    let mut hits = 0;
                    for n in [8, 32, 128] {
                        let p = layout(&mut SplitMix64::new(args[3].parse::<u64>()? + n as u64), n);
                        let g: Graph = serde_json::from_slice(&fs::read(
                            dir.join(format!("graph-{seed}-{n}-{t}.json")),
                        )?)?;
                        for _ in 0..256 {
                            let x = draw(&mut r, n, 25);
                            hits += usize::from(g.predict(&net, &x) == Some(world(t, &p, &x)))
                        }
                    }
                    println!("{seed} {t} {hits}/768")
                }
            }
            _ => return Err("unknown mode".into()),
        }
    }
    Ok(())
}
