// Two anonymous buttons. Only the world knows which devices change.
use super::*;
use cra_general::lm::working::EventBatch;
use sha2::{Digest, Sha256};
const A: [u32; 2] = [6, 7];
fn devices(seed: u64) -> [u32; 8] {
    let mut r = SplitMix64::new(0x215477 + seed);
    let mut ids = [16, 17, 18, 19, 20, 21, 22, 23];
    for i in (1..8).rev() {
        ids.swap(i, pick(&mut r, i + 1));
    }
    ids
}
fn attempt(x: &mut Vec<u32>, k: u32, action: u32, target: u32) {
    x.extend([k, action, if target == action { 28 } else { 29 }]);
}
fn distract(r: &mut SplitMix64, n: usize) -> Vec<u32> {
    (0..n).map(|_| pick(r, 6) as u32).collect()
}
fn batch(m: &GeneralCraLm, x: &[Vec<u32>]) -> R<EventBatch> {
    if x.is_empty() || x.iter().any(|v| v.len() != x[0].len()) {
        return Err("ragged stream".into());
    }
    stream(m, x)
}
// First four devices have persistent outcomes. Others can change between
// trials. One more observed trial may concern a different device.
fn draw(
    r: &mut SplitMix64,
    ids: &[u32; 8],
    gap: usize,
    without: bool,
    j: usize,
) -> (Vec<u32>, u32) {
    let mut x = vec![25];
    let mut target = A[if j < 4 { j % 2 } else { pick(r, 2) }];
    if !without {
        attempt(&mut x, ids[j], A[pick(r, 2)], target);
        if pick(r, 2) == 0 {
            if j >= 4 {
                target = A[pick(r, 2)]
            }
            attempt(&mut x, ids[j], A[pick(r, 2)], target);
        } else {
            let other = (j + 1 + pick(r, 7)) % 8;
            let y = A[if other < 4 { other % 2 } else { pick(r, 2) }];
            attempt(&mut x, ids[other], A[pick(r, 2)], y);
        }
    }
    x.extend(distract(r, gap));
    x.push(ids[j]);
    (x, target)
}
use cra_general::reuse::{Allocation, Eligibility, Reuse};
pub fn fit(out: &Path, seed: u64, n: usize, arm: &str) -> R<()> {
    let parent = Trainer::load_checkpoint(inherited(seed))?;
    let mut m = parent.model().clone();
    let mixed = matches!(arm, "mixed" | "invert_old");
    let mut extra = SplitMix64::new(0x7aaa3300 + seed);
    let mut visits = vec![];
    let fork = mixed || matches!(arm, "fork" | "cross" | "reverse" | "probe");
    let sparse = fork
        || matches!(
            arm,
            "select" | "random" | "misroute" | "outcome" | "wrong" | "static"
        );
    let mut policy = SplitMix64::new(0x31080 + seed);
    let allocation = match arm {
        "select" | "random" | "misroute" | "outcome" | "wrong" | "static" => Allocation::Select {
            draw: 0.,
            learn: arm != "random",
        },
        _ if fork => Allocation::Fork {
            draw: 0.,
            reverse: false,
        },
        "uniform" => Allocation::Uniform,
        "state" => Allocation::StateOnly,
        "credit" | "shuffle" => Allocation::Delayed,
        _ => return Err("unknown arm".into()),
    };
    let mut opt = Reuse {
        actions: A,
        allocation,
        rate: if fork {
            0.0003
        } else if sparse {
            0.003
        } else {
            0.0003
        },
        meta_rate: match arm {
            "static" | "probe" => 0.,
            _ if fork => 0.015,
            "outcome" | "wrong" => 0.003,
            _ if sparse => 0.025,
            _ => 0.015,
        },
    };
    let mut tickets: [Option<Eligibility>; 8] = std::array::from_fn(|_| None);
    let mut r = SplitMix64::new(seed + 0xa1877);
    let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
    let mut history = vec![];
    let mut hash = Sha256::new();
    let mut ids = devices(seed);
    let names = m
        .weights()
        .iter()
        .map(|(k, _)| k.clone())
        .collect::<Vec<_>>();
    let mut lag = [None; 8];
    for i in 0..n {
        if i % 8 == 0 {
            for j in (1..8).rev() {
                order.swap(j, pick(&mut r, j + 1));
            }
        }
        if i == 1600 {
            ids = ids.map(|v| v - 8);
            tickets = std::array::from_fn(|_| None);
            lag = [None; 8];
        }
        let j = order[i % 8];
        let gap = pick(&mut r, 6);
        let without = j < 4 && pick(&mut r, 2) == 0;
        let (x, y): (Vec<_>, Vec<_>) = (0..16).map(|_| draw(&mut r, &ids, gap, without, j)).unzip();
        let u = (0..16).map(|_| r.unit()).collect::<Vec<_>>();
        for row in &x {
            hash.update(row.iter().map(|&v| v as u8).collect::<Vec<_>>());
        }
        hash.update(y.iter().map(|&v| v as u8).collect::<Vec<_>>());
        let b = batch(&m, &x)?;
        let source = if matches!(arm, "shuffle" | "misroute" | "wrong" | "cross") {
            (j + 3) % 8
        } else {
            j
        };
        if fork {
            opt.allocation = Allocation::Fork {
                draw: policy.unit(),
                reverse: arm == "reverse",
            };
        } else if matches!(arm, "outcome" | "wrong") {
            opt.allocation = Allocation::Outcome {
                draw: policy.unit(),
            };
        } else if sparse {
            opt.allocation = Allocation::Select {
                draw: policy.unit(),
                learn: arm != "random",
            };
        }
        let result = opt.step(&mut m, &b, &u, tickets[source].as_ref(), |actions| {
            actions
                .iter()
                .zip(&y)
                .map(|(a, b)| if a == b { 1. } else { -1. })
                .collect()
        })?;
        let success = result
            .actions
            .iter()
            .zip(&y)
            .filter(|(a, b)| a == b)
            .count();
        history.push(json!([
            j,
            success,
            result.gain,
            result.alignment,
            result.norm,
            lag[source],
            without,
            result.selected
        ]));
        if mixed && pick(&mut extra, 8) == 0 {
            // Random independent activity immediately following a write.
            let key = extra.next_u64();
            let memory = pick(&mut extra, 2) == 0;
            let (support, events, labels) = if memory {
                let (world, b, y) = earlier::train(key, 10, true)?;
                (world.support, b, y)
            } else {
                // First output digit on new two-digit sums, with no target in input.
                let mut rows = vec![];
                let mut y = vec![];
                for _ in 0..10 {
                    let a = 10 + pick(&mut extra, 90) as u32;
                    let b = 10 + pick(&mut extra, 90) as u32;
                    rows.push(vec![a / 10, a % 10, 10, b / 10, b % 10, 14]);
                    y.push(((a + b).to_string().as_bytes()[0] - b'0') as i64);
                }
                (
                    vec![],
                    {
                        let mut task = stream(&m, &rows)?;
                        task.steps.pop();
                        task
                    },
                    y,
                )
            };
            let draws = (0..10).map(|_| extra.unit()).collect::<Vec<_>>();
            let mut aux = Reuse {
                allocation: opt.allocation,
                ..opt
            };
            if arm == "invert_old" {
                aux.allocation = Allocation::Fork {
                    draw: 0.,
                    reverse: true,
                };
            }
            let (effects, hits) = aux.revisit(
                &mut m,
                &result.ticket,
                &draws,
                |model| {
                    let mut copy = model.clone();
                    for (x, y) in &support {
                        copy.observe(copy.forward_low_memory(x)?, *y)?;
                    }
                    Ok(copy
                        .forward_events(
                            &events,
                            cra_general::core::evolution::ReadMode::Full,
                            WorkingMode::Adaptive,
                        )?
                        .logits()
                        .data()
                        .to_vec())
                },
                |actions| {
                    actions
                        .iter()
                        .zip(&labels)
                        .map(|(a, b)| *a as i64 == *b)
                        .collect()
                },
            )?;
            visits.push(json!([i, memory, hits, effects]));
        }
        tickets[j] = Some(result.ticket);
        lag[j] = Some(i);
        if (i + 1) % 400 == 0 || i + 1 == n {
            let model = Trainer::new(m.clone(), *parent.config())?;
            assert_eq!(weights(&model), 8478);
            let tag = if i + 1 == n {
                "grown".into()
            } else {
                format!("mid-{}", i + 1)
            };
            model.save_checkpoint(out.join(format!("{tag}-{seed}.ckpt")))?;
            eprintln!("{arm} {seed} {}", i + 1);
        }
    }
    save(
        &out.join(format!("reuse-{seed}.json")),
        &json!({"visits":visits,"history":history,"seed":seed,"groups":names,"hash":format!("{:x}",hash.finalize()),"arm":arm,"initial":parent.step_count(),"n":n,"parameters":8478}),
    )
}

/// Read each frozen checkpoint with an empty episode. Four unique stable
/// devices in A, and four in B. Report margins as well as discrete hits.
pub fn cold(src: &Path, out: &Path, seed: u64) -> R<()> {
    let mut series = vec![];
    for step in [0, 400, 800, 1200, 1600, 2000] {
        let path = match step {
            0 => inherited(seed),
            2000 => src.join(format!("grown-{seed}.ckpt")),
            _ => src.join(format!("mid-{step}-{seed}.ckpt")),
        };
        let t = Trainer::load_checkpoint(path)?;
        let m = t.model();
        let ids = devices(seed);
        let mut rows = vec![];
        for offset in [0, 8] {
            for &id in &ids[..4] {
                rows.push(vec![25, id - offset]);
            }
        }
        let f = m.forward_events(
            &batch(m, &rows)?,
            cra_general::core::evolution::ReadMode::Full,
            WorkingMode::Adaptive,
        )?;
        let mut hits = vec![];
        let mut margins = vec![];
        for (j, row) in f
            .logits()
            .data()
            .chunks_exact(m.config().vocab_size)
            .enumerate()
        {
            let prediction = usize::from(row[6] < row[7]);
            hits.push(usize::from(prediction == j % 2));
            margins.push(row[6 + j % 2] - row[7 - j % 2]);
        }
        series.push(json!({"step":step,"hits":hits,"margins":margins}));
    }
    save(&out.join(format!("cold-{seed}.json")), &json!(series))
}
