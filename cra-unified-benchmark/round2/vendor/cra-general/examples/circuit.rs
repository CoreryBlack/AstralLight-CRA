//! Same checkpoint and interaction stream per seed. No task equations in the learner.
use cra_general::{
    reversible::fold::{
        Fold, Point, Reader,
        circuit::{Arm, Circuit, Learner, Receipt},
    },
    rng::SplitMix64,
    train::Trainer,
};
use serde_json::{Value, json};
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const BASE: &str = "experiments/runs/cra-fold-v1/final/model";
const SEEDS: [u64; 3] = [101, 211, 307];
const BUDGET: usize = 30000;
fn p(x: i64) -> Point {
    [x as f64, 1.]
}
fn same(x: Option<Point>, v: i64) -> bool {
    x.is_some_and(|[a, b]| a == v as f64 * b)
}
fn draw(r: &mut SplitMix64, lo: i64, n: u64) -> i64 {
    lo + (r.next_u64() % n) as i64
}
fn cues(seed: u64) -> [usize; 3] {
    let k = (seed % 3) as usize;
    [k, (k + 1) % 3, (k + 2) % 3]
}
fn result(task: usize, [h, a, b]: [i64; 3]) -> i64 {
    match task {
        0 => h + a,
        1 => h + a * b,
        2 => h + (b - h) * a,
        _ => unreachable!(),
    }
}
fn base(seed: u64) -> R<(Fold, Trainer)> {
    let f = serde_json::from_slice(&fs::read(format!("{BASE}/fold-{seed}.json"))?)?;
    let t = Trainer::load_checkpoint(format!("{BASE}/fold-{seed}.ckpt"))?;
    Ok((f, t))
}
fn save(path: &Path, x: Value) -> R<()> {
    fs::write(path, serde_json::to_vec(&x)?)?;
    Ok(())
}
fn train(dir: &Path, seed: u64, arm: Arm, limits: Option<[usize; 3]>) -> R<()> {
    let (f, t) = base(seed)?;
    let net = f.compile(t.model())?;
    let mut learn = match limits {
        Some(l) => Learner::fixed(seed + 313, l)?,
        None => Learner::new(arm, seed + 313),
    };
    let mut world = SplitMix64::new(seed + 491);
    let mut log = vec![];
    let labels = cues(seed);
    for round in 0..24 {
        for task in 0..3 {
            let mut x = std::array::from_fn(|_| draw(&mut world, -6, 13));
            if task == 2 && round < 4 {
                x[1] = 1;
            }
            let feedback = result(task, x);
            let cue = labels[task];
            let report = learn.observe(
                &net,
                cue,
                Receipt {
                    input: x.map(p),
                    observed: p(feedback),
                },
                BUDGET,
            )?;
            log.push(json!({"round":round,"cue":cue,"input":x,"feedback":feedback,"update":report,"structure":learn.circuit}));
        }
    }
    let initial = learn.circuit.pack(&f, t.model())?;
    assert_eq!(
        initial
            .weights()
            .iter()
            .map(|(_, w)| w.numel())
            .sum::<usize>(),
        8478
    );
    Trainer::new(initial, *t.config())?.save_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
    fs::copy(
        format!("{BASE}/fold-{seed}.json"),
        dir.join(format!("fold-{seed}.json")),
    )?;
    save(&dir.join(format!("log-{seed}.json")), json!(log))
}
// No numeric correspondence given. Only the consequences of these small probes.
fn align(c: &Circuit, net: &Reader, rows: &[[i64; 4]]) -> Option<usize> {
    let examples: Vec<_> = rows
        .iter()
        .map(|&[h, a, b, y]| Receipt {
            input: [p(h), p(a), p(b)],
            observed: p(y),
        })
        .collect();
    c.identify(net, &examples)
}
fn evaluate(dir: &Path, seed: u64) -> R<()> {
    let t = Trainer::load_checkpoint(dir.join(format!("state-{seed}.ckpt")))?;
    let f: Fold = serde_json::from_slice(&fs::read(dir.join(format!("fold-{seed}.json")))?)?;
    let (c, model) = Circuit::unpack(&f, t.model())?;
    let net = f.compile(&model)?;
    Trainer::new(model, *t.config())?.save_checkpoint(dir.join(format!("fold-{seed}.ckpt")))?;
    let labels = cues(seed);
    let mut rng = SplitMix64::new(412041 + seed);
    let mut eval = vec![];
    for task in 0..4 {
        for n in [4, 12] {
            for _ in 0..48 {
                let initial = draw(&mut rng, 13, 31);
                let mut h = initial;
                let mut events = vec![];
                let mut gold = vec![];
                for i in 0..n {
                    let k = if task == 3 { i % 3 } else { task };
                    let a = if k == 2 {
                        draw(&mut rng, -1, 4)
                    } else {
                        draw(&mut rng, -16, 33)
                    };
                    let b = draw(&mut rng, 11, 29);
                    events.push((labels[k], p(a), p(b)));
                    h = result(k, [h, a, b]);
                    gold.push(h);
                }
                let got = c.stream(&net, p(initial), &events);
                let reset: Vec<_> = events
                    .iter()
                    .map(|&(k, a, b)| c.tick(&net, k, [p(initial), a, b]))
                    .collect();
                eval.push(json!([task, initial, events, gold, got, reset]));
            }
        }
    }
    // Constant velocity motor: ticks executed one by one by the environment.
    let motor = align(&c, &net, &[[2, 3, 4, 14], [-1, 4, 2, 7], [7, -2, 2, 3]]);
    let mut motion = vec![];
    for _ in 0..96 {
        let start = draw(&mut rng, 50, 200);
        let mut pos = start;
        let mut commands = vec![];
        let mut truth = vec![];
        for _ in 0..10 {
            let speed = draw(&mut rng, -23, 47);
            let ticks = draw(&mut rng, 7, 15);
            for _ in 0..ticks {
                pos += speed;
            }
            commands.push((p(speed), p(ticks)));
            truth.push(pos);
        }
        let run = |id| {
            c.stream(
                &net,
                p(start),
                &commands
                    .iter()
                    .map(|&(a, b)| (id, a, b))
                    .collect::<Vec<_>>(),
            )
        };
        motion.push(json!([
            start,
            commands,
            truth,
            run(labels[1]),
            motor.map(run)
        ]));
    }
    // Binary symbol board. Unlike motor calibration the teacher discloses
    // single-lane examples only. Test boards contain independent new masks.
    let symbol = align(
        &c,
        &net,
        &[[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 1], [0, 0, 1, 0]],
    );
    let mut boards = vec![];
    for _ in 0..96 {
        let start = rng.next_u64() as u8;
        let mut state = start;
        let mut rotated = start;
        let mut truth = vec![];
        let mut contrast = vec![];
        let mut frames = vec![];
        for _ in 0..8 {
            let mask = rng.next_u64() as u8;
            let ink = rng.next_u64() as u8;
            state = (state & !mask) | (ink & mask);
            rotated = (rotated.rotate_left(1) & !mask) | (ink & mask);
            frames.push((mask, ink));
            truth.push(state);
            contrast.push(rotated);
        }
        let run = |cue| {
            let bit = |x: u8, i: usize| p(((x >> i) & 1) as i64);
            let mut pred = [0u8; 8];
            for lane in 0..8 {
                let events: Vec<_> = frames
                    .iter()
                    .map(|&(m, v)| (cue, bit(m, lane), bit(v, lane)))
                    .collect();
                let outputs = c.stream(&net, bit(start, lane), &events);
                for j in 0..8 {
                    let x = outputs.get(j).copied();
                    if same(x, 1) {
                        pred[j] |= 1 << lane
                    } else if !same(x, 0) {
                        return pred[..j].to_vec();
                    }
                }
            }
            pred.to_vec()
        };
        boards.push(json!([
            start,
            frames,
            truth,
            run(labels[2]),
            symbol.map(run),
            contrast
        ]));
    }
    save(
        &dir.join(format!("eval-{seed}.json")),
        json!({"labels":labels,"structure":c,"math":eval,"motor":motion,"boards":boards,"motor_cue":motor,"symbol_cue":symbol}),
    )
}
#[path = "circuit/address.rs"]
mod address;
#[path = "circuit/flux.rs"]
mod flux;
#[path = "circuit/inquiry.rs"]
mod inquiry;
#[path = "circuit/meta.rs"]
mod meta;
#[path = "circuit/retain.rs"]
mod retain;
#[path = "circuit/stress.rs"]
mod stress;
fn main() -> R<()> {
    let argv: Vec<_> = env::args().collect();
    if argv.len() != 3 {
        return Err(
            "circuit RUN flux-train|flux-test|flux-adapt|flux-stress|flux-calibrate|flux-fresh|train|eval|stress|meta|retain|address|inquiry-train|inquiry-eval|inquiry-recall|inquiry-renew"
                .into(),
        );
    }
    let root = Path::new(&argv[1]);
    if argv[2].starts_with("flux-") {
        return flux::run(root, &argv[2]);
    }
    if argv[2].starts_with("inquiry-") {
        return inquiry::run(root, &argv[2]);
    }
    if argv[2] == "address" {
        return address::run(root);
    }
    if argv[2] == "retain" {
        return retain::run(root);
    }
    if argv[2] == "meta" {
        return meta::run(root);
    }
    if argv[2] == "stress" {
        return stress::run(root);
    }
    let mut configs = vec![(Arm::A, None), (Arm::B, None), (Arm::C, None)];
    for l in [
        [1, 2, 3],
        [1, 3, 2],
        [2, 1, 3],
        [2, 3, 1],
        [3, 1, 2],
        [3, 2, 1],
    ] {
        configs.push((Arm::B, Some(l)))
    }
    for (arm, limits) in configs {
        let dir = root.join(match limits {
            Some([a, b, c]) => format!("fixed-{a}{b}{c}"),
            None => format!("{arm:?}"),
        });
        if argv[2] == "train" {
            fs::create_dir(&dir)?;
        }
        for seed in SEEDS {
            match argv[2].as_str() {
                "train" => train(&dir, seed, arm, limits)?,
                "eval" => evaluate(&dir, seed)?,
                _ => return Err("expected train or eval".into()),
            }
        }
    }
    Ok(())
}
