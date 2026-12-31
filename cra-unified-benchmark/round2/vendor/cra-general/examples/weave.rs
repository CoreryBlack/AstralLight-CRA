use cra_general::{
    reversible::fold::{
        Fold, Reader,
        circuit::morph::{Graph, Morph, weave::Mode},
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
        _ => unreachable!(),
    }
}
fn fit(a: &Morph, net: &Reader, s: u64) -> R<f64> {
    let mut r = SplitMix64::new(s);
    let mut score = 0.;
    for i in 0..12 {
        let p = layout(&mut r, 8);
        let y = |x: &[f64]| world(11 + i % 4, &p, x);
        let mut g = Graph::default();
        let x = draw(&mut r, 8, 5);
        let (_, z) = a.revise(
            net,
            &mut g,
            &mut SplitMix64::new(r.next_u64()),
            &x,
            y(&x),
            y,
            Mode::Learned,
        )?;
        for _ in 0..4 {
            let q = draw(&mut r, 8, 10);
            score += f64::from(g.predict(net, &q) == Some(y(&q)))
        }
        score -= z.proposals as f64 / 10000.;
    }
    Ok(score)
}
fn train(a: &mut Morph, net: &Reader, seed: u64) -> R<()> {
    assert_eq!(a.w[2..], [0.; 4]);
    let mut r = SplitMix64::new(seed + 2000);
    for epoch in 0..6 {
        let s = r.next_u64();
        let base = a.w;
        let mut winner = base;
        let mut best = fit(a, net, s)?;
        let init = best;
        for _ in 0..16 {
            a.w = base;
            for w in &mut a.w[2..] {
                *w += (r.next_u64() as f64 / u64::MAX as f64 * 2. - 1.) / (1. + epoch as f64 * 0.35)
            }
            let score = fit(a, net, s)?;
            if score > best {
                best = score;
                winner = a.w
            }
        }
        a.w = winner;
        eprintln!("{seed} {epoch} {init:.4} -> {best:.4} {winner:?}");
    }
    // Re-open the two gate coordinates independently of the ranker.
    // Candidate policies see identical environments, including all draws.
    let trials: Vec<_> = (0..6).map(|_| r.next_u64()).collect();
    let evaluate = |a: &Morph| -> R<f64> {
        let mut score = 0.;
        for &s in &trials {
            score += fit(a, net, s)?
        }
        Ok(score)
    };
    let mut best = evaluate(a)?;
    let mut winner = a.w;
    for _ in 0..48 {
        for w in &mut a.w[4..] {
            *w = r.next_u64() as f64 / u64::MAX as f64 * 2. - 1.
        }
        let score = evaluate(a)?;
        if score > best {
            best = score;
            winner = a.w
        }
    }
    a.w = winner;
    eprintln!("{seed} gate {best:.4} {winner:?}");
    Ok(())
}
fn test(a: &Morph, net: &Reader, seed: u64, n: usize, case: u64, dir: &Path, audit: bool) -> R<()> {
    let key = 81726354 + (case + 2) * 1000 + n as u64;
    let mut rng = SplitMix64::new(key);
    let p = layout(&mut rng, n);
    let mut graphs: [Graph; 5] = Default::default();
    let mut old = a.clone();
    old.w[2..].fill(0.);
    for (step, t) in [
        0, 5, 6, 7, 9, 8, 7, 0, 10, 15, 16, 17, 18, 19, 20, 21, 0, 22, 23,
    ]
    .into_iter()
    .enumerate()
    {
        let y = |x: &[f64]| world(t, &p, x);
        let stream: Vec<_> = (0..4).map(|_| draw(&mut rng, n, 5)).collect();
        let blind: Vec<_> = (0..32).map(|_| draw(&mut rng, n, 15)).collect();
        for (arm, g) in graphs.iter_mut().enumerate() {
            if audit && arm > 0 {
                break;
            }
            let mut pr = SplitMix64::new(seed + key * 10 + step as u64);
            let mut before = 0;
            let mut stats = [0usize; 10];
            for x in &stream {
                before += usize::from(g.predict(net, x) == Some(y(x)));
                let prev = g.clone();
                let (r, z) = if arm == 1 {
                    (
                        old.observe(net, g, &mut pr, x, y(x), y)?,
                        Default::default(),
                    )
                } else {
                    a.revise(
                        net,
                        g,
                        &mut pr,
                        x,
                        y(x),
                        y,
                        [
                            Mode::Learned,
                            Mode::Learned,
                            Mode::Consume,
                            Mode::Keep,
                            Mode::Flat,
                        ][arm],
                    )?
                };
                if !r.accepted {
                    assert_eq!(&prev, g)
                }
                for (s, v) in stats.iter_mut().zip([
                    r.calls,
                    r.pairs,
                    z.attempts,
                    z.proposals,
                    z.rounds,
                    z.kept,
                    z.dropped,
                    r.accepted as usize,
                    r.created,
                    r.reused,
                ]) {
                    *s += v
                }
            }
            let bytes = serde_json::to_vec(g)?;
            *g = serde_json::from_slice(&bytes)?;
            if !audit && case == 0 && arm == 0 {
                fs::write(dir.join(format!("graph-{seed}-{n}-{step}.json")), bytes)?
            }
            let hit = blind
                .iter()
                .filter(|q| g.predict(net, q) == Some(y(q)))
                .count();
            if audit {
                let mut small = 0;
                let mut overflow = 0;
                let mut separate = SplitMix64::new(key + step as u64 * 1000000 + 731);
                for chunk in blind.chunks(4) {
                    let mut high = 1.;
                    let mut low = 1.;
                    let mut pred = Some(1.);
                    let mut ok = true;
                    let mut wide = false;
                    for x in chunk {
                        let mut q = x.clone();
                        q[p[0]] = high;
                        high = y(&q);
                        wide |= high.abs() > 9007199254740991.;
                        let mut q = draw(&mut separate, n, 2);
                        q[p[0]] = low;
                        low = y(&q);
                        assert!(low.abs() <= 9007199254740991.);
                        pred = pred.and_then(|v| {
                            q[p[0]] = v;
                            g.predict(net, &q)
                        });
                        ok &= pred == Some(low);
                    }
                    small += usize::from(ok);
                    overflow += usize::from(wide)
                }
                let mut cut = [None; 2];
                if hit == 32 {
                    // Audit only. Replace one consumer of a shared address with
                    // an unrelated port. Never write the corrupted graph back.
                    let state = serde_json::to_value(&*g)?;
                    let nodes = state["nodes"].as_array().unwrap();
                    let mut used = vec![0; n + nodes.len()];
                    used[state["root"].as_u64().unwrap() as usize] = 1;
                    for (k, node) in nodes.iter().enumerate().rev() {
                        if used[n + k] == 0 {
                            continue;
                        }
                        for slot in 1..=2 {
                            if slot == 2 && node[1] == node[2] {
                                continue;
                            }
                            let id = node[slot].as_u64().unwrap() as usize;
                            let group = usize::from(id >= n);
                            used[id] += 1;
                            if used[id] == 2 && cut[group].is_none() {
                                let mut altered = state.clone();
                                altered["nodes"][k][slot] = json!(p[7]);
                                let changed: Graph = serde_json::from_value(altered)?;
                                cut[group] = Some(
                                    blind
                                        .iter()
                                        .filter(|q| changed.predict(net, q) == Some(y(q)))
                                        .count(),
                                )
                            }
                        }
                    }
                }
                println!(
                    "{}",
                    json!({"seed":seed,"case":case,"n":n,"step":step,"hit":hit,"small":small,"overflow":overflow,"cut":cut})
                );
                continue;
            }
            let mut ticks = 0;
            let mut seq = 0;
            let mut last = 0;
            for chunk in blind.chunks(4) {
                let mut real = 1.;
                let mut pred = Some(real);
                let mut ok = true;
                for x in chunk {
                    let mut q = x.clone();
                    q[p[0]] = real;
                    real = y(&q);
                    pred = pred.and_then(|v| {
                        q[p[0]] = v;
                        g.predict(net, &q)
                    });
                    ticks += usize::from(pred == Some(real));
                    ok &= pred == Some(real);
                }
                last += usize::from(pred == Some(real));
                seq += usize::from(ok);
            }
            let name = ["J", "I", "consume", "keep", "flat"][arm];
            println!(
                "{}",
                json!({"seed":seed,"n":n,"case":case,"step":step,"t":t,"arm":name,"before":before,"stats":stats,"hit":hit,"ticks":ticks,"seq":seq,"last":last,"graph":g.structure()})
            );
        }
    }
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3 {
        return Err("weave train|test|audit|reload DIR [cases]".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let src = if args[1] == "train" {
        Path::new("experiments/runs/cra-morph-v1/pruned/I")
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
            "test" | "audit" => {
                if args[1] == "test" {
                    Trainer::new(m, *t.config())?
                        .save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
                }
                for n in [8, 32, 128] {
                    for case in 0..args[3].parse()? {
                        test(&a, &net, seed, n, case, dir, args[1] == "audit")?
                    }
                }
            }
            "reload" => {
                let mut r = SplitMix64::new(seed + 451987);
                for (step, t) in [(5, 8), (9, 15), (10, 16), (11, 17), (14, 20), (15, 21)] {
                    let mut hits = 0;
                    for n in [8, 32, 128] {
                        let p = layout(&mut SplitMix64::new(81728354 + n as u64), n);
                        let g: Graph = serde_json::from_slice(&fs::read(
                            dir.join(format!("graph-{seed}-{n}-{step}.json")),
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
