use cra_general::{
    reversible::fold::{
        Fold, Reader,
        circuit::{
            flux::{Flux, Mode},
            morph::{Graph, Morph},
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
        _ => unreachable!(),
    }
}
fn fit(model: &Morph, net: &Reader, seed: u64) -> R<f64> {
    let mut r = SplitMix64::new(seed);
    let mut score = 0.;
    for i in 0..16 {
        let p = layout(&mut r, 10);
        let x = draw(&mut r, 10, 5);
        let y = |q: &[f64]| world(1 + i % 4, &p, q);
        let mut g = Graph::default();
        let a = model.observe(
            net,
            &mut g,
            &mut SplitMix64::new(r.next_u64()),
            &x,
            y(&x),
            y,
        )?;
        for _ in 0..4 {
            let q = draw(&mut r, 10, 10);
            score += f64::from(g.predict(net, &q) == Some(y(&q)))
        }
        score -= a.expanded as f64 / 100.;
    }
    Ok(score)
}
fn train(model: &mut Morph, net: &Reader, seed: u64) -> R<()> {
    let mut rng = SplitMix64::new(seed + 77);
    for epoch in 0..5 {
        let s = rng.next_u64();
        let base = model.w;
        let mut best = fit(model, net, s)?;
        let init = best;
        let mut winner = base;
        for _ in 0..12 {
            model.w = base.map(|v| {
                v + (rng.next_u64() as f64 / u64::MAX as f64 * 2. - 1.) / (epoch + 1) as f64
            });
            let score = fit(model, net, s)?;
            if score > best {
                best = score;
                winner = model.w
            }
        }
        model.w = winner;
        eprintln!("{seed} {epoch} {init:.3} -> {best:.3} {winner:?}")
    }
    // Drop coordinates only when subsequent end-to-end use does not suffer.
    let trials: Vec<_> = (0..8).map(|_| rng.next_u64()).collect();
    let assess = |m: &Morph| -> R<f64> {
        let mut total = 0.;
        for &s in &trials {
            total += fit(m, net, s)?
        }
        Ok(total)
    };
    let mut best = assess(model)?;
    for j in (0..6).rev() {
        let prev = model.w[j];
        model.w[j] = 0.;
        let now = assess(model)?;
        if now >= best {
            best = now
        } else {
            model.w[j] = prev
        }
    }
    eprintln!("{seed} pruned {best:.3} {:?}", model.w);
    Ok(())
}
fn test(model: &Morph, net: &Reader, seed: u64, n: usize, case: u64, dir: &Path) -> R<()> {
    let key = 81726354 + case * 1000 + n as u64;
    let mut rng = SplitMix64::new(key);
    let p = layout(&mut rng, n);
    let mut h = model.old.start(n.min(32), seed + key)?;
    let mut models = [model.clone(), model.clone(), model.clone()];
    models[1].w = [0.; 6];
    models[2].w = [-1., 0., 0., 0., 0., 0.];
    let mut graphs: [Graph; 3] = Default::default();
    for (step, t) in [0, 5, 6, 7, 9, 8, 7, 0, 10].into_iter().enumerate() {
        let y = |q: &[f64]| world(t, &p, q);
        let stream: Vec<_> = (0..4).map(|_| draw(&mut rng, n, 5)).collect();
        let blind: Vec<_> = (0..32).map(|_| draw(&mut rng, n, 15)).collect();
        for arm in 0..if n == 8 { 4 } else { 3 } {
            let mut stats = [0usize; 9];
            let mut before = 0;
            let mut pr = SplitMix64::new(seed + key * 10 + step as u64);
            let hpred = |m: &cra_general::reversible::fold::circuit::flux::Mind, q: &[f64]| {
                model
                    .old
                    .tick(
                        net,
                        &m.binding(),
                        0,
                        &q.iter().map(|&v| Some([v, 1.])).collect::<Vec<_>>(),
                    )
                    .map(|[u, v]| u / v)
            };
            for x in &stream {
                if arm == 3 {
                    before += usize::from(hpred(&h, x) == Some(y(x)));
                    let a = model
                        .old
                        .observe(net, &mut h, 0, x, y(x), Mode::Full, |cue, q| match cue {
                            0 => y(q),
                            1 => q[p[0]] + q[p[1]],
                            _ => q[p[0]] + (q[p[2]] - q[p[0]]) * q[p[1]],
                        })?;
                    stats[0] += a.queries;
                    stats[1] += a.internal;
                    stats[2] += a.opened as usize;
                    stats[3] += a.changed as usize
                } else {
                    let g = &mut graphs[arm];
                    before += usize::from(g.predict(net, x) == Some(y(x)));
                    let old = g.clone();
                    let a = models[arm].observe(net, g, &mut pr, x, y(x), y)?;
                    if !a.accepted {
                        assert_eq!(old, *g)
                    }
                    for (s, v) in stats.iter_mut().zip([
                        a.calls,
                        a.pairs,
                        a.opened as usize,
                        a.accepted as usize,
                        a.created,
                        a.reused,
                        a.expanded,
                        a.active,
                        0,
                    ]) {
                        *s += v
                    }
                }
            }
            let predict = |q: &[f64]| {
                if arm == 3 {
                    hpred(&h, q)
                } else {
                    graphs[arm].predict(net, q)
                }
            };
            let hit = blind.iter().filter(|q| predict(q) == Some(y(q))).count();
            let mut seq = 0;
            let mut ticks = 0;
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
                        predict(&q)
                    });
                    ok &= pred == Some(real);
                    ticks += usize::from(pred == Some(real))
                }
                seq += usize::from(ok)
            }
            if arm < 3 {
                let bytes = serde_json::to_vec(&graphs[arm])?;
                stats[8] = bytes.len();
                graphs[arm] = serde_json::from_slice(&bytes)?;
                if case == 0 && arm == 0 {
                    fs::write(dir.join(format!("memory-{seed}-{n}-{step}.json")), bytes)?
                }
            }
            println!(
                "{}",
                json!({"seed":seed,"n":n,"case":case,"step":step,"world":t,"arm":(["I","flat","fixed","H"][arm]),"before":before,"hit":hit,"seq":seq,"ticks":ticks,"stats":stats})
            );
        }
    }
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3
        || !matches!(args[1].as_str(), "train" | "test" | "reload")
        || args[1] == "test" && args.len() != 4
    {
        return Err("morph train DIR | test DIR CASES | reload DIR".into());
    }
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir)?;
    let prev = Path::new("experiments/runs/cra-flux-v1/robust/H");
    for seed in [101, 211, 307] {
        let layout = format!("fold-{seed}.json");
        let state = format!("state-{seed}.ckpt");
        if args[1] == "reload" {
            let f: Fold = serde_json::from_slice(&fs::read(dir.join(layout))?)?;
            let t = Trainer::load_checkpoint(dir.join(state))?;
            let (_, m) = Morph::unpack(&f, t.model())?;
            let net = f.compile(&m)?;
            let mut rng = SplitMix64::new(seed + 998877);
            let mut hits = 0;
            for n in [8, 32, 128] {
                let p = crate::layout(&mut SplitMix64::new(81726354 + n as u64), n);
                let g: Graph = serde_json::from_slice(&fs::read(
                    dir.join(format!("memory-{seed}-{n}-8.json")),
                )?)?;
                for _ in 0..256 {
                    let q = draw(&mut rng, n, 24);
                    hits += usize::from(g.predict(&net, &q) == Some(world(10, &p, &q)))
                }
            }
            println!("{seed} {hits}/768");
            continue;
        }
        let f: Fold = serde_json::from_slice(&fs::read(prev.join(&layout))?)?;
        let t = Trainer::load_checkpoint(prev.join(&state))?;
        let (old, m) = Flux::unpack(&f, t.model())?;
        if args[1] == "train" {
            let mut a = Morph { old, w: [0.; 6] };
            train(&mut a, &f.compile(&m)?, seed)?;
            let packed = a.pack(&f, &m)?;
            assert_eq!(
                packed
                    .weights()
                    .iter()
                    .map(|(_, w)| w.numel())
                    .sum::<usize>(),
                8478
            );
            Trainer::new(packed, *t.config())?.save_checkpoint(dir.join(state))?;
            fs::copy(prev.join(&layout), dir.join(layout))?;
        } else {
            let t = Trainer::load_checkpoint(dir.join(state))?;
            let (a, m) = Morph::unpack(&f, t.model())?;
            assert_eq!(a.old, old);
            let net = f.compile(&m)?;
            Trainer::new(m, *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
            for n in [8, 32, 128] {
                for case in 0..args[3].parse()? {
                    test(&a, &net, seed, n, case, dir)?
                }
            }
        }
    }
    Ok(())
}
