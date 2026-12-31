//! Four single-operation tasks. All model decisions use the whole vocabulary.
//! See research/cra-primary-four-v1/README.md for the split and the protocol.
use cra_general::{
    LmConfig, init_lm,
    lm::{GeneralCraLm, TokenBatch},
    policy_gradient::{
        PolicyEpisode, PolicyGradientConfig, SampledToken, masked_log_probability,
        masked_probabilities, policy_fingerprint,
    },
    rng::SplitMix64,
    train::{MaskedSupervisedEpisode, MaskedSupervisedTarget, TrainConfig, Trainer},
};
use serde::Serialize;
use serde_json::json;
use std::{error::Error, fs, path::Path, time::Instant};
type Fallible<T> = Result<T, Box<dyn Error>>;
#[path = "primary_four/internal.rs"]
mod internal;
#[path = "primary_four/relations.rs"]
mod relations;
const V: usize = 14;
const OPS: [&str; 4] = ["+", "-", "×", "÷"];
const SEED: u64 = 11;
const BATCH: usize = 16;
#[derive(Clone, Debug, Serialize)]
struct Item {
    op: usize,
    a: i64,
    b: i64,
    answer: i64,
    group: (u8, i64, i64),
    part: &'static str,
}
fn data() -> Vec<Item> {
    let mut rows = Vec::new();
    for kind in 0..2u8 {
        for i in 0..=10i64 {
            for j in 0..=10i64 {
                if (kind == 0 && i + j > 10) || (kind == 1 && (i > 9 || j > 9)) {
                    continue;
                }
                let group = (kind, i.min(j), i.max(j));
                let part = match group {
                    (0, 0, 4)
                    | (0, 1, 5)
                    | (0, 2, 7)
                    | (0, 3, 4)
                    | (1, 0, 4)
                    | (1, 1, 6)
                    | (1, 2, 8)
                    | (1, 3, 8)
                    | (1, 4, 9)
                    | (1, 6, 7) => "dev",
                    (0, 0, 8)
                    | (0, 1, 4)
                    | (0, 2, 6)
                    | (0, 3, 6)
                    | (0, 4, 5)
                    | (1, 0, 7)
                    | (1, 1, 8)
                    | (1, 2, 6)
                    | (1, 3, 6)
                    | (1, 4, 5)
                    | (1, 5, 8)
                    | (1, 7, 9) => "test",
                    _ => "train",
                };
                let z = if kind == 0 { i + j } else { i * j };
                rows.push(Item {
                    op: kind as usize * 2,
                    a: i,
                    b: j,
                    answer: z,
                    group,
                    part,
                });
                if kind == 0 || j > 0 {
                    rows.push(Item {
                        op: kind as usize * 2 + 1,
                        a: z,
                        b: j,
                        answer: i,
                        group,
                        part,
                    });
                }
            }
        }
    }
    rows
}
fn subset(part: &str) -> Vec<Item> {
    if part == "transfer" {
        let mut v = Vec::new();
        for a in 10..20 {
            for b in 1..=5 {
                for (op, z) in [(0, a + b), (2, a * b)] {
                    let group = ((op / 2) as u8, b, a);
                    v.push(Item {
                        op,
                        a,
                        b,
                        answer: z,
                        part: "transfer",
                        group,
                    });
                    v.push(Item {
                        op: op + 1,
                        a: z,
                        b,
                        answer: a,
                        part: "transfer",
                        group,
                    });
                }
            }
        }
        return v;
    }
    data().into_iter().filter(|x| x.part == part).collect()
}
fn prompt(a: i64, op: usize, b: i64) -> Vec<i64> {
    vec![a / 10, a % 10, b / 10, b % 10, 10 + op as i64]
}
fn digits(n: i64) -> [i64; 2] {
    [n / 10, n % 10]
}
fn vocab() -> Vec<i64> {
    (0..V as i64).collect()
}
fn demo(x: &Item) -> MaskedSupervisedEpisode {
    let mut ids = prompt(x.a, x.op, x.b);
    let mut targets = Vec::new();
    for id in digits(x.answer) {
        targets.push(MaskedSupervisedTarget {
            token_position: ids.len(),
            target_token_id: id,
            allowed_token_ids: vocab(),
        });
        ids.push(id);
    }
    MaskedSupervisedEpisode {
        token_ids: ids,
        targets,
        candidate_memory: None,
        feedback_seen: None,
    }
}
fn logits(model: &GeneralCraLm, prefix: &[i64]) -> Fallible<Vec<f64>> {
    let batch = TokenBatch::from_i64(vec![1, prefix.len()], prefix.to_vec(), None)?;
    let out = model.forward_low_memory(&batch)?;
    let last = out.logits().data()[(prefix.len() - 1) * V..].to_vec();
    if last.len() != V || !last.iter().all(|n| n.is_finite()) {
        return Err("invalid logits".into());
    }
    Ok(last)
}
fn predict(model: &GeneralCraLm, a: i64, op: usize, b: i64) -> Fallible<[i64; 2]> {
    let mut p = prompt(a, op, b);
    for _ in 0..2 {
        let z = logits(model, &p)?;
        let token = (0..V).max_by(|i, j| z[*i].total_cmp(&z[*j])).unwrap() as i64;
        p.push(token);
    }
    Ok([p[5], p[6]])
}
fn number(y: [i64; 2]) -> Option<i64> {
    y.iter()
        .all(|n| (0..10).contains(n))
        .then_some(y[0] * 10 + y[1])
}
fn fingerprint(t: &Trainer) -> String {
    format!("{:016x}", policy_fingerprint(t.model()))
}
fn audit(t: &Trainer, part: &str, detail: bool) -> Fallible<serde_json::Value> {
    let fp = fingerprint(t);
    let mut total = [0; 4];
    let mut hit = [0; 4];
    let mut invalid = 0;
    let mut examples = Vec::new();
    for x in subset(part) {
        let y = predict(t.model(), x.a, x.op, x.b)?;
        let answer = number(y);
        total[x.op] += 1;
        hit[x.op] += i32::from(answer == Some(x.answer));
        invalid += i32::from(answer.is_none());
        if detail {
            examples.push(json!({"item":x,"prediction":answer,"generated":y}));
        }
    }
    assert_eq!(fp, fingerprint(t));
    Ok(
        json!({"part":part,"step":t.step_count(),"fingerprint":fp,"total":total,"hit":hit,"correct":hit.iter().sum::<i32>(),"n":total.iter().sum::<i32>(),"invalid":invalid,"examples":examples}),
    )
}
fn shuffle<T>(rows: &mut [T], r: &mut SplitMix64) {
    for j in (1..rows.len()).rev() {
        rows.swap(j, r.next_u64() as usize % (j + 1))
    }
}
fn save(t: &Trainer, path: &Path) -> Fallible<()> {
    t.save_checkpoint(path)?;
    let m = Trainer::load_checkpoint(path)?;
    assert_eq!(
        (fingerprint(t), t.step_count()),
        (fingerprint(&m), m.step_count())
    );
    Ok(())
}
fn train(dir: &Path, epochs: usize, seed: u64) -> Fallible<()> {
    if epochs == 0 {
        return Err("positive epoch count required".into());
    }
    fs::create_dir(dir)?;
    let mut r = SplitMix64::new(seed.wrapping_add(101));
    let cfg = LmConfig::new(V, 32, 4, 4, 7)?;
    let model = GeneralCraLm::new(cfg, init_lm(&cfg, seed))?;
    let mut t = Trainer::new(
        model,
        TrainConfig {
            lr: 0.003,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.,
        },
    )?;
    let mut ds: Vec<_> = subset("train").iter().map(demo).collect();
    let started = Instant::now();
    save(&t, &dir.join("initial.ckpt"))?;
    println!(
        "{}",
        json!({"seed":seed,"epochs":epochs,"batch":BATCH,"params":t.model().weights().iter().map(|(_,w)|w.numel()).sum::<usize>(),"train":ds.len()})
    );
    for epoch in 0..=epochs {
        if epoch > 0 {
            shuffle(&mut ds, &mut r);
            let lr = if epoch * 5 <= epochs * 3 {
                0.003
            } else if epoch * 10 <= epochs * 9 {
                0.001
            } else {
                0.0003
            };
            for b in ds.chunks(BATCH) {
                let report = t.train_masked_supervised_batch(b, lr)?;
                assert!(report.grad_norm.is_finite());
            }
        }
        if epoch <= 1 || epoch % 10 == 0 || epoch == epochs {
            println!(
                "{}",
                json!({"epoch":epoch,"train":audit(&t,"train",false)?,"dev":audit(&t,"dev",false)?,"seconds":started.elapsed().as_secs_f64()})
            );
            if epoch != 0 {
                save(&t, &dir.join("sft.ckpt"))?;
            }
        }
    }
    Ok(())
}

fn sample(t: &Trainer, x: &Item, r: &mut SplitMix64, fp: u64) -> Fallible<(PolicyEpisode, f64)> {
    let mut ids = prompt(x.a, x.op, x.b);
    let mut sampled_tokens = Vec::new();
    for _ in 0..2 {
        let scores = logits(t.model(), &ids)?;
        let allowed = vocab();
        let probs = masked_probabilities(&scores, &allowed, 1.0)?;
        let mut coin = r.unit();
        let mut chosen = V as i64 - 1;
        for (i, p) in probs.iter().enumerate() {
            coin -= p;
            if coin <= 0. {
                chosen = i as i64;
                break;
            }
        }
        sampled_tokens.push(SampledToken {
            token_position: ids.len(),
            allowed_token_ids: allowed,
            chosen_token_id: chosen,
            temperature: 1.,
            behavior_log_probability: Some(masked_log_probability(&scores, &vocab(), chosen, 1.)?),
        });
        ids.push(chosen);
    }
    let reward = f64::from(ids[5..] == digits(x.answer));
    Ok((
        PolicyEpisode {
            token_ids: ids,
            sampled_tokens,
            advantage: 0.,
            behavior_policy_fingerprint: fp,
        },
        reward,
    ))
}
// Keep the same number of distinct prompts per step in both arms.
// No test/dev items, no example-specific masking or numeric rewards per digit.
fn post(ckpt: &str, out: &Path, epochs: usize, rl: bool) -> Fallible<()> {
    if epochs == 0 {
        return Err("positive epoch count required".into());
    }
    let mut t = load(ckpt)?;
    fs::create_dir(out)?;
    let mut order = SplitMix64::new(456);
    let mut r = SplitMix64::new(2002);
    let mut rows = subset("train");
    let start = Instant::now();
    println!(
        "{}",
        json!({"rl":rl,"parent":fingerprint(&t),"step":t.step_count(),"epochs":epochs})
    );
    for epoch in 1..=epochs {
        shuffle(&mut rows, &mut order);
        let mut correct = 0;
        let mut contrasts = 0;
        let lr = 0.0003;
        for batch in rows.chunks(BATCH) {
            if rl {
                let fp = policy_fingerprint(t.model());
                let mut episodes = Vec::new();
                for x in batch {
                    const N: usize = 4;
                    let mut group = Vec::new();
                    let mut sum = 0.;
                    for _ in 0..N {
                        let (ep, reward) = sample(&t, x, &mut r, fp)?;
                        group.push((ep, reward));
                        sum += reward;
                    }
                    correct += sum as u64;
                    contrasts += usize::from(sum > 0. && sum < N as f64);
                    for (mut ep, reward) in group {
                        ep.advantage = reward - (sum - reward) / (N - 1) as f64;
                        episodes.push(ep);
                    }
                }
                let report =
                    t.train_policy_gradient_batch(&episodes, lr, PolicyGradientConfig::default())?;
                assert!(report.grad_norm.is_finite());
            } else {
                let demos = batch.iter().map(demo).collect::<Vec<_>>();
                t.train_masked_supervised_batch(&demos, lr)?;
            }
        }
        let sampled = if rl {
            Some(json!({"n":rows.len()*4,"correct":correct,"mixed_prompts":contrasts}))
        } else {
            None
        };
        println!(
            "{}",
            json!({"epoch":epoch,"samples":sampled,"train":audit(&t,"train",false)?,"dev":audit(&t,"dev",false)?,"seconds":start.elapsed().as_secs_f64()})
        );
        if epoch % 10 == 0 || epoch == epochs {
            save(&t, &out.join("end.ckpt"))?;
        }
    }
    Ok(())
}

fn load(c: &str) -> Fallible<Trainer> {
    let t = Trainer::load_checkpoint(c)?;
    if *t.model().config() != LmConfig::new(V, 32, 4, 4, 7)?
        || t.model().layer_count() != 1
        || t.model().round_count() != 1
    {
        return Err("wrong profile".into());
    }
    Ok(t)
}
fn main() -> Fallible<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let valid_part = |part: &String| matches!(part.as_str(), "train" | "dev" | "test" | "transfer");
    match args.as_slice() {
        [cmd, rest @ ..] if cmd == "internal" => internal::run(rest)?,
        [cmd, file] if cmd == "fit-relations" => relations::fit(file)?,
        [cmd, c, file, part] if cmd == "review" && valid_part(part) => {
            relations::review(&load(c)?, file, part)?;
        }
        [cmd, mode, c, d, n] if cmd == "post" && matches!(mode.as_str(), "rl" | "demo") => {
            post(c, Path::new(d), n.parse()?, mode == "rl")?;
        }
        [cmd, d, n] if cmd == "train" => train(Path::new(d), n.parse()?, SEED)?,
        [cmd, d, n, seed] if cmd == "train" => train(Path::new(d), n.parse()?, seed.parse()?)?,
        [cmd, c, part] if cmd == "eval" && valid_part(part) => {
            println!("{}", audit(&load(c)?, part, true)?);
        }
        [cmd, c, rest @ ..]
            if (cmd == "ask" && rest.len() == 3) || (cmd == "solve" && rest.len() == 4) =>
        {
            let [a, op, b] = &rest[rest.len() - 3..] else {
                unreachable!()
            };
            let t = load(c)?;
            let i = OPS.iter().position(|s| *s == op).ok_or("use + - × ÷")?;
            let (a, b): (i64, i64) = (a.parse()?, b.parse()?);
            if !(0..=99).contains(&a) || !(0..=99).contains(&b) || (i == 3 && b == 0) {
                return Err("two unsigned digits required, divisor must be positive".into());
            }
            if cmd == "solve" {
                return relations::solve(&t, &rest[0], a, i, b);
            }
            let y = predict(t.model(), a, i, b)?;
            println!(
                "{}",
                json!({"expression":format!("{a} {op} {b}"),"generated":y,"prediction":number(y)})
            );
        }
        _ => {
            return Err(concat!(
                "train DIR EPOCHS [SEED] | post rl|demo CHECKPOINT NEW_DIR EPOCHS | ",
                "eval CHECKPOINT train|dev|test|transfer | ask CHECKPOINT A OP B | ",
                "fit-relations FILE | review CHECKPOINT FILE PART | solve CHECKPOINT FILE A OP B"
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    #[test]
    fn disjoint_families_and_labels() {
        let mut by_group = BTreeMap::new();
        let mut prompts = BTreeSet::new();
        for (part, count) in [("train", 236), ("dev", 39), ("test", 47), ("transfer", 200)] {
            let rows = subset(part);
            assert_eq!(rows.len(), count);
            for x in rows {
                let Item {
                    op,
                    a,
                    b,
                    answer: y,
                    group,
                    ..
                } = x;
                assert_eq!(*by_group.entry(group).or_insert(part), part);
                assert!(prompts.insert(prompt(a, op, b)));
                assert!((0..=99).contains(&y));
                assert!(match op {
                    0 => a + b == y,
                    1 => a - b == y,
                    2 => a * b == y,
                    3 => b > 0 && a % b == 0 && a / b == y,
                    _ => false,
                });
            }
        }
    }
    #[test]
    fn answers_only_supervision() {
        for x in subset("train") {
            let e = demo(&x);
            assert_eq!(e.token_ids[..5], prompt(x.a, x.op, x.b));
            assert_eq!(e.token_ids[5..], digits(x.answer));
            for (i, g) in e.targets.iter().enumerate() {
                assert_eq!(g.token_position, i + 5);
                assert_eq!(g.allowed_token_ids, vocab());
                assert_eq!(g.target_token_id, e.token_ids[g.token_position]);
            }
        }
        assert!(number([10, 1]).is_none());
    }
    #[test]
    fn ambiguous_relation_abstains_and_names_are_exchangeable() {
        let mut rows = subset("train");
        for x in &mut rows {
            x.op = (x.op + 1) % 4
        }
        let m = relations::Memory::learn(&rows, true);
        for row in rows.iter().take(60) {
            assert_eq!(m.choose(row.a, row.op, row.b, 0..100), Some(row.answer))
        }
        let linear = relations::Memory::learn(&rows, false);
        assert_eq!(linear.choose(3, 3, 4, 0..100), None);
        assert_eq!(m.choose(3, 3, 4, [1, 5, 7]), None);
        assert_eq!(m.choose(3, 3, 4, [1, 12, 7]), Some(12));
    }
    #[test]
    fn only_training_episodes_are_accepted() {
        let mut rows = subset("train");
        rows[0].part = "dev";
        assert!(std::panic::catch_unwind(|| relations::Memory::learn(&rows, true)).is_err());
    }
}
