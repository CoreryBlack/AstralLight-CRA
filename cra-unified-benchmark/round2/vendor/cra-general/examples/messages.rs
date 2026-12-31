//! Frozen-trace comparison on the same V2 question stream and two new worlds.
#[allow(dead_code)]
#[path = "paired_n.rs"]
mod prior;
#[allow(dead_code)]
#[path = "working_memory.rs"]
mod wm;
use cra_general::{
    NativeCra,
    rng::SplitMix64,
    train::{
        Trainer,
        native::{Experiment, Feedback, messages::Route},
    },
};
use prior::{draw, encode, init, key, label, transformer, world};
use serde_json::json;
use std::{collections::HashSet, fs, path::PathBuf, time::Instant};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const B: usize = 16;
const WARM: usize = 192;
const STEPS: usize = 768;
fn env(t: usize, x: &[f64]) -> f64 {
    match t {
        0 | 1 => world(t, x),
        2 => 2. + x[0] * x[0] + x[1] * x[2] + x[3] * x[4] + x[5] * x[5],
        3 => 4. + x[0] * x[1] + x[1] * x[2] + x[3] * x[4] + x[4] * x[5],
        _ => unreachable!(),
    }
}
fn predict(m: &mut NativeCra, x: &[Vec<f64>], route: Route) -> R<Vec<usize>> {
    let o = if route == Route::Learned {
        m.step::<2>(x, encode, |_| panic!("unexpected numeric read"), 29, None)?
    } else {
        m.message_step::<2>(x, encode, 29, None, route)?
    };
    assert!(o.features.iter().all(|f| *f == [29; 2]));
    Ok(o.logits.chunks_exact(30).map(best).collect())
}
fn best(p: &[f64]) -> usize {
    (0..8).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap()
}
fn tokens(x: &[f64]) -> Vec<usize> {
    key(x)
        .into_iter()
        .map(|v| v as usize)
        .chain([29, 29])
        .collect()
}
fn main() -> R<()> {
    let args: Vec<_> = std::env::args().collect();
    let seed: u64 = args[1].parse()?;
    let out = PathBuf::from(&args[2]);
    fs::create_dir_all(&out)?;
    let mode = args.get(3).map(String::as_str).unwrap_or("main");
    assert!(matches!(
        mode,
        "main" | "restricted" | "blind" | "no_teacher" | "end_only" | "warm_only" | "matched"
    ));
    let pilot = mode != "main";
    let mut lessons_data = vec![];
    let mut tables = vec![];
    let mut local_stats = vec![];
    let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let old = Trainer::load_checkpoint(repo.join(format!(
        "experiments/runs/cra-native-training-v2/run-02/paired-{seed}.ckpt"
    )))?;
    let mut m = init(seed)?.with_messages(old.model(), 8)?;
    let count: usize = m.model().weights().iter().map(|(_, w)| w.numel()).sum();
    assert_eq!(count, 8478);
    let original = wm::score::retention(old.model())?;
    let tied = wm::score::retention(&m.retained_model()?)?;
    eprintln!(
        "{seed} before {} {} tied {} {}",
        original["old_event_math"], original["gap32"], tied["old_event_math"], tied["gap32"]
    );
    let mut tr = [transformer::<2>(0, seed)?, transformer::<2>(1, seed)?];
    let mut timed = tr.clone();
    let mut seen = HashSet::new();
    let mut tasks = vec![];
    let mut old_questions = vec![];
    for t in 0..4 {
        let mut rng = SplitMix64::new(210000 + seed + t as u64 * 3000);
        let initial: Vec<_> = (0..B).map(|_| draw(&mut rng, 3)).collect();
        let values: Vec<_> = initial.iter().map(|x| env(t, x)).collect();
        let mut probes = vec![];
        let start = Instant::now();
        let change = m.investigate(
            &initial,
            Experiment {
                outcomes: &values,
                query: &mut |x| {
                    probes.push(x.to_vec());
                    env(t, x)
                },
                queries: 8192,
                fuel: 1_000_000,
            },
        )?;
        let acquisition = start.elapsed().as_secs_f64();
        eprintln!("{seed} {t} {change:?}");
        if m.nodes() == 0 {
            return Err("no graph".into());
        }
        assert_eq!(m.remember()?, t);
        let mut train = initial;
        train.extend(probes);
        let steps = if t < 2 {
            STEPS
        } else {
            train.len().div_ceil(B)
        };
        while train.len() < steps * B {
            train.push(draw(&mut rng, 3))
        }
        for x in &train {
            seen.insert(key(x));
        }
        let ys: Vec<_> = train.iter().map(|x| env(t, x)).collect();
        let labels: Vec<_> = ys.iter().copied().map(label).collect();
        let mut stages = vec![];
        let start = Instant::now();
        if t < 2 {
            // One finite teacher window on the first task only. No whole-graph values
            // enter the computation. The remaining steps see only final class labels.
            let warm = if t == 0 && !matches!(mode, "no_teacher" | "end_only") {
                WARM
            } else {
                0
            };
            if warm > 0 {
                let prefix = warm * B;
                let observed: Vec<_> = ys[..prefix]
                    .iter()
                    .zip(&labels)
                    .map(|(&v, &y)| (v, y as usize))
                    .collect();
                let mut symbols: Vec<_> = train[..prefix].iter().flatten().copied().collect();
                if mode == "restricted" {
                    symbols.retain(|x| x.abs() <= 6.)
                }
                symbols.sort_by(f64::total_cmp);
                symbols.dedup();
                let lessons = m.lessons(
                    &observed,
                    &symbols,
                    |z| {
                        mode != "blind"
                            && z.fract() == 0.
                            && z.abs() <= if mode == "restricted" { 6. } else { 14. }
                    },
                    encode,
                )?;
                lessons_data = lessons.entries().collect();
                for i in 0..warm {
                    let loss = m.rehearse(&lessons, 0.003)?;
                    if i == 0 || i + 1 == warm {
                        stages.push(json!([i, loss, lessons.supervised(), lessons.probes]))
                    }
                }
            }
            for i in warm..if matches!(mode, "warm_only" | "matched") {
                warm
            } else {
                steps
            } {
                let rows = &train[i * B..(i + 1) * B];
                let o = m.step(
                    rows,
                    encode,
                    |_| -> [u32; 2] { panic!("numeric graph read") },
                    29,
                    Some(Feedback {
                        labels: &labels[i * B..(i + 1) * B],
                        lr: if mode == "end_only" { 0.003 } else { 0.000005 },
                        experiment: None,
                    }),
                )?;
                if i == warm || i + 1 == steps {
                    stages.push(json!([i, o.change.loss, o.change.grad_norm]))
                }
            }
        }
        let seconds = start.elapsed().as_secs_f64() + acquisition;
        let mut t_steps = [0; 2];
        let mut costs = [0.; 4];
        if !pilot {
            for j in 0..4 {
                let clock = Instant::now();
                let mut i = 0;
                let mut random = SplitMix64::new(seed + t as u64);
                let learner = if j < 2 { &mut tr[j] } else { &mut timed[j - 2] };
                while if j < 2 {
                    i < steps
                } else {
                    clock.elapsed().as_secs_f64() < seconds
                } {
                    let k = if i < steps {
                        i
                    } else {
                        random.next_u64() as usize % steps
                    };
                    let x: Vec<_> = train[k * B..(k + 1) * B]
                        .iter()
                        .map(|v| tokens(v))
                        .collect();
                    let y: Vec<_> = labels[k * B..(k + 1) * B]
                        .iter()
                        .map(|&z| z as usize)
                        .collect();
                    learner.train_batch(&x, &[7; B], &y, 0.003)?;
                    i += 1;
                }
                costs[j] = clock.elapsed().as_secs_f64();
                if j >= 2 {
                    t_steps[j - 2] = i
                }
            }
        }
        if !pilot && t == 0 {
            for j in 0..2 {
                let (pred, stats) = local_control(seed, j, &lessons_data, seconds)?;
                tables.extend(pred);
                local_stats.push(stats)
            }
            let mut direct = vec![usize::MAX; 286];
            for &(i, y) in &lessons_data {
                direct[i] = y
            }
            tables.push(direct);
        }
        if mode == "matched" && t == 0 {
            for arm in 0..2 {
                let mut net = transformer::<2>(arm, seed)?;
                let x: Vec<_> = lessons_data.iter().map(|&(i, _)| prompt(i)).collect();
                let y: Vec<_> = lessons_data.iter().map(|&(_, y)| y).collect();
                let positions = vec![2; y.len()];
                let start = Instant::now();
                for _ in 0..WARM {
                    net.train_batch(&x, &positions, &y, 0.003)?;
                }
                let elapsed = start.elapsed().as_secs_f64();
                let mut table = vec![];
                for id in 0..286 {
                    table.push(best(&net.predict(&prompt(id), 2)?));
                }
                let correct = lessons_data.iter().filter(|&&(i, y)| table[i] == y).count();
                local_stats.push(json!([elapsed, correct]));
                tables.push(table);
            }
        }
        let snap = m.snapshot()?;
        fs::write(out.join(format!("{seed}-{t}.ckpt")), &snap)?;
        m = NativeCra::restore(&snap)?;
        let mut rows = vec![];
        let mut unique = HashSet::new();
        for bound in [3, 6, 12] {
            for _ in 0..512 {
                loop {
                    let x = draw(&mut rng, bound);
                    if bound > 3 && x.iter().all(|v| v.abs() <= bound as f64 / 2.) {
                        continue;
                    }
                    if !seen.contains(&key(&x)) && unique.insert(key(&x)) {
                        rows.push(x);
                        break;
                    }
                }
            }
        }
        let mut hits = [[0; 14]; 3];
        let mut records = vec![];
        for batch in rows.chunks(B) {
            let a = predict(&mut m, batch, Route::Learned)?;
            let b = predict(&mut m, batch, Route::RotateChannels)?;
            let c = predict(&mut m, batch, Route::RotateInputs)?;
            for (i, x) in batch.iter().enumerate() {
                let mut preds = vec![a[i], b[i], c[i]];
                if !pilot {
                    for net in tr.iter().chain(&timed) {
                        preds.push(best(&net.predict(&tokens(x), 7)?));
                    }
                }
                for table in &tables {
                    preds.push(m.classify_nodes(x, encode, |k| table[k])?);
                }
                let y = label(env(t, x)) as usize;
                for (j, &z) in preds.iter().enumerate() {
                    hits[records.len() / 512][j] += usize::from(z == y)
                }
                records.push(json!([x, y, preds]));
            }
        }
        assert_eq!(snap, m.snapshot()?);
        eprintln!("{seed} {t} {hits:?} {stages:?} {seconds:.3}s");
        old_questions.push(rows);
        tasks.push(json!({"task":t,"change":change,"hits":hits,"seconds":seconds,"transformer_seconds":costs,"timed_steps":t_steps,"training":train,"labels":labels,"stages":stages,"records":records,"structure_bytes":m.structure_bytes()}));
    }
    let mut recall = vec![];
    for (t, rows) in old_questions.iter().enumerate() {
        m.recall(t)?;
        let mut hits = [0; 3];
        for (i, batch) in rows.chunks(B).enumerate() {
            for (p, x) in predict(&mut m, batch, Route::Learned)?.iter().zip(batch) {
                hits[i * B / 512] += usize::from(*p == label(env(t, x)) as usize)
            }
        }
        recall.push(hits);
    }
    let retained = wm::score::retention(&m.retained_model()?)?;
    assert_eq!(retained, tied);
    fs::write(
        out.join(format!("{seed}.json")),
        serde_json::to_vec(
            &json!({"mode":mode,"local_stats":local_stats,"local_targets":lessons_data,"seed":seed,"params":[count,tr[0].parameter_count(),tr[1].parameter_count()],"before":original,"tied":tied,"after":retained,"tasks":tasks,"recall":recall}),
        )?,
    )?;
    Ok(())
}

// Same graph, same teacher, same local prediction problem for the Transformer.
// The model never receives a target in its input. Cache its finite-domain
// predictions only for evaluation, equivalent to repeated greedy decoding.
fn local_control(
    seed: u64,
    arm: usize,
    data: &[(usize, usize)],
    budget: f64,
) -> R<(Vec<Vec<usize>>, serde_json::Value)> {
    let mut net = transformer::<2>(arm, seed)?;
    let mut order = data.to_vec();
    let mut rng = SplitMix64::new(seed);
    let mut cursor = order.len();
    let mut times = vec![];
    let mut predictions = vec![];
    let mut steps = 0;
    let mut elapsed = 0.;
    let max = data.len() * WARM / B;
    let mut timed = false;
    while steps < max || !timed {
        let start = Instant::now();
        let mut x = vec![];
        let mut y = vec![];
        for _ in 0..B {
            if cursor == order.len() {
                for i in (1..order.len()).rev() {
                    order.swap(i, rng.next_u64() as usize % (i + 1));
                }
                cursor = 0;
            }
            let (id, target) = order[cursor];
            cursor += 1;
            x.push(prompt(id));
            y.push(target);
        }
        net.train_batch(&x, &[2; B], &y, 0.003)?;
        elapsed += start.elapsed().as_secs_f64();
        steps += 1;
        for kind in 0..3 {
            if !match kind {
                0 => !timed && elapsed >= budget,
                1 => steps == STEPS,
                _ => steps == max,
            } {
                continue;
            }
            if kind == 0 {
                timed = true
            }
            let mut table = vec![];
            for id in 0..286 {
                table.push(best(&net.predict(&prompt(id), 2)?));
            }
            let correct = data.iter().filter(|&&(i, y)| table[i] == y).count();
            times.push((kind, steps, elapsed, correct));
            predictions.push((kind, table));
        }
    }
    predictions.sort_by_key(|v| v.0);
    Ok((predictions.into_iter().map(|v| v.1).collect(), json!(times)))
}

fn prompt(id: usize) -> Vec<usize> {
    if id < 30 {
        vec![29, id, 29]
    } else {
        let k = id - 30;
        vec![k / 64, k / 8 % 8, k % 8]
    }
}

#[test]
fn feedback_changes_message_logits_without_numeric_emission() -> R<()> {
    let base = init(101)?;
    let mut m = init(101)?.with_messages(base.model(), 8)?;
    let mut r = SplitMix64::new(210101);
    let rows: Vec<_> = (0..B).map(|_| draw(&mut r, 3)).collect();
    let ys: Vec<_> = rows.iter().map(|x| env(0, x)).collect();
    let labels: Vec<_> = ys.iter().copied().map(label).collect();
    m.investigate(
        &rows,
        Experiment {
            outcomes: &ys,
            query: &mut |x| env(0, x),
            queries: 8192,
            fuel: 1_000_000,
        },
    )?;
    let forbidden = |_| -> [u32; 2] { panic!("scalar readout") };
    let snap = m.snapshot()?;
    let before = m.step(&rows, encode, forbidden, 29, None)?;
    assert_eq!(snap, m.snapshot()?);
    let mut replay = NativeCra::restore(&snap)?;
    for net in [&mut m, &mut replay] {
        let update = net.step(
            &rows,
            encode,
            forbidden,
            29,
            Some(Feedback {
                labels: &labels,
                lr: 0.000005,
                experiment: None,
            }),
        )?;
        assert_eq!(before.logits, update.logits);
        assert!(update.change.grad_norm.unwrap() > 0.);
        assert_ne!(
            before.logits,
            net.step(&rows, encode, forbidden, 29, None)?.logits
        );
    }
    assert_eq!(m.snapshot()?, replay.snapshot()?);
    Ok(())
}
