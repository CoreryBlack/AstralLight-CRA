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
        47..=54 => {
            let s = match t {
                47 => (a - b) * c,
                48 => a * b + c,
                49 => a * b - c,
                50 => a * b * c,
                51 => a - (b + c),
                52 => a * (b + c),
                53 => (a + b) * (c - x[p[7]]),
                _ => a * b + c * x[p[7]],
            };
            (s + d) * (s + e) * (s + g) + f
        }
        55 => (a + b - c) * (a + b + d) * (a + b + e) - f,
        56 => (a * b + c + d) * (a * b + c + e) - f,
        57 => (a * b * c + d) * (a * b * c - e) + f,
        58 => (a * b - c) * (a * b - d) * (a * b + e) + g,
        59 => (a + b + c) * (a + b + d) * (a + b + e) * (a + b + f),
        60..=63 => {
            let h = x[p[7]];
            let s = match t {
                60 => (a - b) * (c + h),
                61 => a * b - c * h,
                62 => (a + b + c) * h,
                _ => a * (b + c * h),
            };
            (s + d) * (s + e) * (s + g) - f
        }
        64..=68 => {
            let h = x[p[7]];
            let s = match t {
                64 => a + (b - c) * h,
                65 => a * (b - c * h),
                66 => (a * b + c) * h,
                67 => a * b - (c + h),
                _ => a - (b + c) * h,
            };
            if t == 68 {
                (s - d) * (s + e) * (s + g) + f
            } else {
                (s + d) * (s + e) * (s + g) + f
            }
        }
        _ => unreachable!(),
    }
}
const CAP: usize = 98304;
fn train(a: &mut Morph, net: &Reader, seed: u64) -> R<()> {
    let mut random = SplitMix64::new(seed + 318500);
    a.evolve_generator(&mut random, |a, epoch, stream| -> R<(usize, usize)> {
        let mut r = SplitMix64::new(stream);
        let mut g = Graph::default();
        let mut ok = 0;
        let mut cost = 0;
        let repeats = if epoch == 7 { 6 } else { 3 };
        for _ in 0..repeats {
            let lessons = match epoch {
                7 => [35, 42, 43, 55, 58, 59, 64, 64, 64],
                5 => [64; 9],
                6 => [11, 12, 25, 26, 27, 32, 33, 34, 35],
                _ => [24, 35, 42, 43, 55, 56, 57, 58, 59],
            };
            for t in lessons {
                let p = layout(&mut r, 8);
                let y = |x: &[f64]| world(t, &p, x);
                let x = draw(&mut r, 8, 4);
                let mut sr = SplitMix64::new(r.next_u64());
                let (_, log) = a.plastic(net, &mut g, &mut sr, &x, y(&x), y, CAP)?;
                cost += log.work;
                let mut good = true;
                for _ in 0..12 {
                    let q = draw(&mut r, 8, 10);
                    good &= g.predict(net, &q) == Some(y(&q))
                }
                ok += usize::from(good)
            }
        }

        eprintln!("{seed} {epoch} {:?} {ok} {cost}", &a.old.w[8..16]);
        Ok((9 * repeats - ok, cost))
    })?;
    eprintln!("winner {seed} {:?}", &a.old.w[8..16]);
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if !matches!(args.get(1).map(String::as_str),Some("train") if args.len()==3)
        && !matches!(args.get(1).map(String::as_str),Some("test") if args.len()==5)
    {
        return Err("genesis train DIR | test DIR CASES KEY".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    for seed in [101, 211, 307] {
        let src = if args[1] == "train" {
            Path::new("experiments/runs/cra-relay-v1/main/L")
        } else {
            dir
        };
        let file = format!("fold-{seed}.json");
        let state = format!("state-{seed}.ckpt");
        let f: Fold = serde_json::from_slice(&fs::read(src.join(&file))?)?;
        let t = Trainer::load_checkpoint(src.join(&state))?;
        let (mut a, m) = Morph::unpack(&f, t.model())?;
        let net = f.compile(&m)?;
        if args[1] == "train" {
            train(&mut a, &net, seed)?;
            let packed = a.pack(&f, &m)?;
            assert_eq!(
                packed
                    .weights()
                    .iter()
                    .map(|(_, v)| v.numel())
                    .sum::<usize>(),
                8478
            );
            assert_eq!(Morph::unpack(&f, &packed)?.0.old.w, a.old.w);
            Trainer::new(packed, *t.config())?.save_checkpoint(dir.join(&state))?;
            Trainer::new(m, *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
            fs::copy(src.join(&file), dir.join(&file))?;
        } else {
            for n in [8, 32, 128] {
                for case in 0..args[3].parse::<u64>()? {
                    let key = args[4].parse::<u64>()? + case * 1000 + n as u64;
                    test(&a, &net, seed, n, case, key, dir)?;
                }
            }
        }
    }
    Ok(())
}
fn test(a: &Morph, net: &Reader, seed: u64, n: usize, case: u64, key: u64, dir: &Path) -> R<()> {
    let mut rng = SplitMix64::new(key);
    let p = layout(&mut rng, n);
    let arms = [
        "M", "L", "Sense", "Compose", "Polarity", "Short", "Pure", "Shallow", "Static",
    ];
    let mut graphs: Vec<_> = arms.iter().map(|_| Graph::default()).collect();
    for (step, t) in [
        0, 8, 18, 19, 22, 31, 36, 37, 38, 39, 40, 41, 7, 23, 0, 44, 45, 46, 47, 48, 49, 50, 51, 52,
        53, 54, 60, 61, 62, 63, 65, 66, 67, 68,
    ]
    .into_iter()
    .enumerate()
    {
        let y = |x: &[f64]| world(t, &p, x);
        let stream: Vec<_> = (0..4).map(|_| draw(&mut rng, n, 4)).collect();
        let blind: Vec<_> = (0..32).map(|_| draw(&mut rng, n, 12)).collect();
        let chain: Vec<_> = (0..32)
            .map(|_| draw(&mut rng, n, if t == 46 { 1 } else { 2 }))
            .collect();
        for (g, name) in graphs.iter_mut().zip(arms) {
            let mut model = a.clone();
            if name != "M" {
                model.old.w[14] = 0.;
            }
            if matches!(name, "Shallow" | "Static") {
                model.old.w[15] = 0.;
            }
            let w = &mut model.old.w[8..14];
            match name {
                "Sense" => w[0] = (w[0] + 1.) % 4.,
                "Compose" => w[1] = (w[1] + 1.) % 4.,
                "Polarity" => w[2] = 0.,
                "Static" => w.copy_from_slice(&[1., 1., 1., 5., 0., 1.]),
                "Short" => w[3] = 1.,
                _ => (),
            }
            let mut before = 0;
            let mut stats = [0usize; 10];
            for (j, x) in stream.iter().enumerate() {
                let mut r = SplitMix64::new(seed + key * 100 + step as u64 * 5 + j as u64);
                let old = g.clone();
                before += usize::from(g.predict(net, x) == Some(y(x)));
                if name == "L" {
                    let (report, e) = a.relay(net, g, &mut r, x, y(x), y, Arm::Adaptive, CAP)?;
                    stats[0] += e.log.work;
                    stats[1] += report.calls;
                    stats[2] += report.accepted as usize;
                    stats[3] += e.log.exhausted as usize;
                    if !report.accepted {
                        assert_eq!(g, &old)
                    }
                } else {
                    let (report, l) = model.plastic(net, g, &mut r, x, y(x), y, CAP)?;
                    for (v, u) in stats.iter_mut().zip([
                        l.work,
                        report.calls,
                        report.accepted as usize,
                        l.exhausted as usize,
                        l.signals,
                        l.bridges,
                        l.tests,
                        l.candidates,
                        l.axes,
                        l.fallback as usize,
                    ]) {
                        *v += u
                    }
                    if !report.accepted {
                        assert_eq!(g, &old);
                    }
                }
            }
            assert!(stats[0] <= 4 * CAP);
            let bytes = serde_json::to_vec(g)?;
            *g = serde_json::from_slice(&bytes)?;
            if case == 0 && name == "M" {
                fs::write(dir.join(format!("graph-{seed}-{n}-{t}.json")), bytes)?;
            }
            let hit = blind
                .iter()
                .filter(|q| g.predict(net, q) == Some(y(q)))
                .count();
            let mut ticks = 0;
            let mut seq = 0;
            for chunk in chain.chunks(4) {
                let mut pred = Some(1.);
                let mut real = 1.;
                let mut ok = true;
                for q in chunk {
                    let mut x = q.clone();
                    x[p[5]] = real;
                    real = y(&x);
                    assert!(real.abs() <= 9007199254740991.);
                    pred = pred.and_then(|z| {
                        x[p[5]] = z;
                        g.predict(net, &x)
                    });
                    ticks += usize::from(pred == Some(real));
                    ok &= pred == Some(real)
                }
                seq += usize::from(ok)
            }
            println!(
                "{}",
                json!({"arm":name,"case":case,"seed":seed,"n":n,"step":step,"t":t,"hit":hit,"seq":seq,"ticks":ticks,"before":before,"stats":stats,"branch":g.max_consumers()})
            );
        }
    }
    Ok(())
}
