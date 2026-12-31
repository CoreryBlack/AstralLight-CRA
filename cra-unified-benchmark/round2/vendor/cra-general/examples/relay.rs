use cra_general::{
    reversible::fold::{
        Fold, Reader,
        circuit::morph::{
            Graph, Morph,
            weave::relay::{Arm, Lesson},
        },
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
        36 => (a * b + c) * (a * b + d) * (a * b + e) * (a * b + g) + f,
        37 => (a * b + c) * (a * b + d) * (a * b + e) * (a * b + g) * (a * b + f),
        38 => (a + b + c) * (a + b + d) * (a + b + e) + f,
        39 => (a * b + c) * (a * b + d) * (a * b + e) + f * g,
        40 => (a * b + c) * (a * b + d) * (a * b + e) + a * f,
        41 => (a * b + c) * (a * b + d) * (a * b + e) * (a * b + g) - f,
        42 => (a * b + c) * (a * b + d) * (a * b + e) - f,
        43 => (a + b + c) * (a + b + d) * (a + b + e) - f,
        44 => (a * b - c) * (a * b + d) * (a * b + e) + f,
        45 => ((a + b) * c + d) * ((a + b) * c + e) * ((a + b) * c + g) + f,
        46 => {
            (a * b + c) * (a * b + d) * (a * b + e) * (a * b + g) * (a * b + f) * (a * b + x[p[7]])
        }
        _ => unreachable!(),
    }
}
fn train(a: &mut Morph, net: &Reader, seed: u64, lesson: Lesson) -> R<()> {
    let mut r = SplitMix64::new(seed + 52337);
    let mut control = SplitMix64::new(seed + 247);
    let mut g = Graph::default();
    let mut sums = [0; 5];
    for epoch in 0..6 {
        for _ in 0..4 {
            for t in [11, 12, 24, 25, 26, 27, 33, 34, 35, 42, 43] {
                let p = layout(&mut r, 8);
                let y = |q: &[f64]| world(t, &p, q);
                let x = draw(&mut r, 8, 4);
                let mut trial = SplitMix64::new(r.next_u64());
                let (_, e) =
                    a.relay(net, &mut g, &mut trial, &x, y(&x), y, Arm::Adaptive, 110000)?;
                let rows: Vec<_> = (0..12)
                    .map(|_| {
                        let q = draw(&mut r, 8, 8);
                        let z = y(&q);
                        (q, z)
                    })
                    .collect();
                let c = e.settle(a, net, &g, &rows, lesson, &mut control);
                for (v, n) in sums.iter_mut().zip([
                    e.log.verified as usize,
                    c.positive,
                    c.null,
                    c.deep,
                    c.far,
                ]) {
                    *v += n
                }
            }
        }
        eprintln!("{seed} {epoch} {sums:?} {:?}", &a.old.w[4..8])
    }
    Ok(())
}
fn test(
    models: &[Morph],
    net: &Reader,
    seed: u64,
    n: usize,
    case: u64,
    key: u64,
    cap: usize,
    dir: &Path,
) -> R<()> {
    let mut rng = SplitMix64::new(key);
    let p = layout(&mut rng, n);
    let arms = [
        ("L", 0, Arm::Adaptive),
        ("Keep", 0, Arm::Keep),
        ("Lazy", 0, Arm::Lazy),
        ("NoWake", 0, Arm::NoWake),
        ("NoHiddenWake", 0, Arm::NoHiddenWake),
        ("Single", 0, Arm::Single),
        ("Frozen", 1, Arm::Adaptive),
        ("Local", 2, Arm::Adaptive),
        ("Shuffled", 3, Arm::Adaptive),
    ];
    let mut graphs: Vec<_> = arms.iter().map(|_| Graph::default()).collect();
    for (step, t) in [
        0, 8, 18, 19, 22, 31, 36, 37, 38, 39, 40, 41, 7, 23, 0, 44, 45, 46,
    ]
    .into_iter()
    .enumerate()
    {
        let y = |q: &[f64]| world(t, &p, q);
        let stream: Vec<_> = (0..4).map(|_| draw(&mut rng, n, 4)).collect();
        let blind: Vec<_> = (0..32)
            .map(|_| {
                let q = draw(&mut rng, n, 12);
                let z = y(&q);
                (q, z)
            })
            .collect();
        let chain: Vec<_> = (0..32)
            .map(|_| draw(&mut rng, n, if t == 46 { 1 } else { 2 }))
            .collect();
        for (g, (name, ix, arm)) in graphs.iter_mut().zip(arms) {
            let a = &models[ix];
            let mut before = 0;
            let mut stats = [0usize; 14];
            let mut c = Default::default();
            for (j, x) in stream.iter().enumerate() {
                let mut r = SplitMix64::new(seed + key * 100 + step as u64 * 5 + j as u64);
                let old = g.clone();
                before += usize::from(g.predict(net, x) == Some(y(x)));
                let (report, e) = a.relay(net, g, &mut r, x, y(x), y, arm, cap)?;
                let l = &e.log;
                assert!(l.work <= cap);
                if !report.accepted {
                    assert_eq!(&old, g)
                } else {
                    let mut copy = a.clone();
                    c = e.settle(&mut copy, net, g, &blind, Lesson::Audit, &mut r);
                    assert_eq!(copy.old.w, a.old.w);
                }
                for (v, num) in stats.iter_mut().zip([
                    report.calls,
                    report.pairs,
                    l.work,
                    l.queries,
                    l.rounds,
                    l.slept,
                    l.wakes,
                    l.chosen,
                    l.full,
                    l.comparisons,
                    l.verified as usize,
                    l.exhausted as usize,
                    report.created,
                    report.reused,
                ]) {
                    *v += num
                }
            }
            let bytes = serde_json::to_vec(g)?;
            *g = serde_json::from_slice(&bytes)?;
            if case == 0 && name == "L" {
                fs::write(dir.join(format!("graph-{seed}-{n}-{t}.json")), bytes)?
            }
            let hit = blind
                .iter()
                .filter(|(x, z)| g.predict(net, x) == Some(*z))
                .count();
            let mut seq = 0;
            let mut ticks = 0;
            for chunk in chain.chunks(4) {
                let mut real = 1.;
                let mut pred = Some(1.);
                let mut ok = true;
                for q in chunk {
                    let mut x = q.clone();
                    x[p[5]] = real;
                    real = y(&x);
                    assert!(real.abs() <= 9007199254740991.);
                    pred = pred.and_then(|v| {
                        x[p[5]] = v;
                        g.predict(net, &x)
                    });
                    ticks += usize::from(pred == Some(real));
                    ok &= pred == Some(real)
                }
                seq += usize::from(ok)
            }
            println!(
                "{}",
                json!({"seed":seed,"n":n,"case":case,"t":t,"step":step,"arm":name,"before":before,"hit":hit,"ticks":ticks,"seq":seq,"stats":stats,"credit":c,"shape":g.structure(),"cap":cap})
            );
        }
    }
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3 {
        return Err("relay train DIR | test DIR CASES KEY CAP | reload DIR KEY".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let src = Path::new("experiments/runs/cra-recall-v1/scale/K");
    for seed in [101, 211, 307] {
        let file = format!("fold-{seed}.json");
        let state = format!("state-{seed}.ckpt");
        let f: Fold = serde_json::from_slice(&fs::read(
            if args[1] == "train" { src } else { dir }.join(&file),
        )?)?;
        let t = Trainer::load_checkpoint(if args[1] == "train" { src } else { dir }.join(&state))?;
        let (a, m) = Morph::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        match args[1].as_str() {
            "train" => {
                fs::copy(src.join(&file), dir.join(&file))?;
                for (prefix, lesson) in [
                    ("", Lesson::All),
                    ("local-", Lesson::Local),
                    ("shuffled-", Lesson::Shuffled),
                ] {
                    let mut b = a.clone();
                    b.old.w[4..8].copy_from_slice(&a.w[2..]);
                    eprintln!("{prefix} training");
                    train(&mut b, &net, seed, lesson)?;
                    let packed = b.pack(&f, &m)?;
                    assert_eq!(
                        packed
                            .weights()
                            .iter()
                            .map(|(_, v)| v.numel())
                            .sum::<usize>(),
                        8478
                    );
                    assert_eq!(Morph::unpack(&f, &packed)?.0.old.w, b.old.w);
                    assert_eq!(b.w, a.w);
                    Trainer::new(packed, *t.config())?
                        .save_checkpoint(dir.join(format!("{prefix}{state}")))?;
                }
            }
            "test" if args.len() == 6 => {
                let mut models = vec![a];
                for name in [
                    src.join(&state),
                    dir.join(format!("local-{state}")),
                    dir.join(format!("shuffled-{state}")),
                ] {
                    let t = Trainer::load_checkpoint(name)?;
                    let mut model = Morph::unpack(&f, t.model())?.0;
                    if models.len() == 1 {
                        model.old.w[4..8].copy_from_slice(&model.w[2..]);
                    }
                    models.push(model)
                }
                Trainer::new(m, *t.config())?
                    .save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
                for n in [8, 32, 128] {
                    for case in 0..args[3].parse()? {
                        test(
                            &models,
                            &net,
                            seed,
                            n,
                            case,
                            args[4].parse::<u64>()? + case * 1000 + n as u64,
                            args[5].parse()?,
                            dir,
                        )?
                    }
                }
            }
            "reload" if args.len() == 4 => {
                let mut r = SplitMix64::new(seed + 541);
                for t in [31, 36, 37, 38, 39, 40, 41] {
                    let mut hits = 0;
                    for n in [8, 32, 128] {
                        let p = layout(&mut SplitMix64::new(args[3].parse::<u64>()? + n as u64), n);
                        let g: Graph = serde_json::from_slice(&fs::read(
                            dir.join(format!("graph-{seed}-{n}-{t}.json")),
                        )?)?;
                        for _ in 0..128 {
                            let q = draw(&mut r, n, 9);
                            hits += usize::from(g.predict(&net, &q) == Some(world(t, &p, &q)))
                        }
                    }
                    println!("{seed} {t} {hits}/384")
                }
            }
            _ => return Err("bad command".into()),
        }
    }
    Ok(())
}
