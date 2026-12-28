//! Same GeneralCRA weights for independent generation and binary judgment.
//! The critic prompt compresses B to one token (valid in this curriculum).
use super::*;
#[path = "internal/field.rs"]
mod field;
#[path = "internal/shared.rs"]
mod shared;
#[path = "internal/summary.rs"]
mod summary;
use std::io::{BufWriter, Write};
const NO: i64 = 12;
const YES: i64 = 13;
fn tag(a: i64, op: usize, b: i64, z: [i64; 2]) -> Vec<i64> {
    assert!(op < 4 && (0..14).contains(&b) && (0..100).contains(&a));
    vec![10 + op as i64, a / 10, a % 10, b, z[0], z[1]]
}
fn receipt(x: &Item, z: [i64; 2], ok: bool) -> MaskedSupervisedEpisode {
    let mut ids = tag(x.a, x.op, x.b, z);
    let id = if ok { YES } else { NO };
    ids.push(id);
    MaskedSupervisedEpisode {
        token_ids: ids,
        targets: vec![MaskedSupervisedTarget {
            token_position: 6,
            target_token_id: id,
            allowed_token_ids: vec![NO, YES],
        }],
        candidate_memory: None,
        feedback_seen: None,
    }
}
fn judge(t: &Trainer, a: i64, op: usize, b: i64, z: [i64; 2]) -> Fallible<f64> {
    let s = logits(t.model(), &tag(a, op, b, z))?;
    Ok(s[YES as usize] - s[NO as usize])
}
fn near(n: i64, up: bool) -> i64 {
    if n == 0 || (up && n < 99) {
        n + 1
    } else {
        n - 1
    }
}
fn train_joint(src: &str, out: &Path, seed: u64) -> Fallible<()> {
    let mut live = load(src)?;
    let mut sham = load(src)?;
    if live.step_count() != 1800 {
        return Err("need V1 supervised checkpoint".into());
    }
    let mut ds = subset("train");
    let mut order = SplitMix64::new(456);
    let mut r = SplitMix64::new(seed + 5500);
    fs::create_dir(out)?;
    let mut history = BufWriter::new(fs::File::create_new(out.join("receipts.jsonl"))?);
    println!(
        "{}",
        json!({"seed":seed,"parent":fingerprint(&live),"step":live.step_count()})
    );
    for epoch in 1..=30 {
        shuffle(&mut ds, &mut order);
        let mut hits = 0;
        let mut flips = 0;
        for batch in ds.chunks(BATCH) {
            let mut real = vec![];
            let mut perm = vec![];
            for x in batch {
                let z = predict(live.model(), x.a, x.op, x.b)?;
                let ok = number(z) == Some(x.answer);
                let up = r.unit() < 0.5;
                let other = if ok {
                    digits(near(x.answer, up))
                } else {
                    digits(x.answer)
                };
                let flip = r.unit() < 0.5;
                hits += usize::from(ok);
                flips += usize::from(flip);
                real.push(demo(x));
                perm.push(demo(x));
                for (v, truth) in [(z, ok), (other, !ok)] {
                    real.push(receipt(x, v, truth));
                    perm.push(receipt(x, v, truth ^ flip));
                }
                writeln!(
                    history,
                    "{}",
                    json!([live.step_count(), x.op, x.a, x.b, z, ok, other, flip])
                )?;
            }
            for (trainer, examples) in [(&mut live, real), (&mut sham, perm)] {
                let report = trainer.train_masked_supervised_batch(&examples, 0.0003)?;
                assert!(report.grad_norm.is_finite());
            }
        }
        println!(
            "{}",
            json!({"epoch":epoch,"step":live.step_count(),"own_correct_before_update":hits,"pairs_flipped":flips,"joint":fingerprint(&live),"sham":fingerprint(&sham)})
        );
    }
    history.flush()?;
    save(&live, &out.join("joint.ckpt"))?;
    save(&sham, &out.join("sham.ckpt"))?;
    Ok(())
}
fn rows(part: &str) -> Fallible<Vec<Item>> {
    match part {
        "train" | "dev" | "test" | "transfer" => Ok(subset(part)),
        "fresh" | "far" => {
            let mut out = vec![];
            let (part, ranges): (&'static str, &[(i64, i64, i64, i64)]) = if part == "far" {
                ("far", &[(24, 33, 2, 3)])
            } else {
                ("fresh", &[(11, 16, 6, 9), (20, 23, 2, 4)])
            };
            for &(lo, hi, start, end) in ranges {
                for a in lo..=hi {
                    for b in start..=end {
                        for (op, z) in [(0, a + b), (2, a * b)] {
                            if z > 99 {
                                continue;
                            }
                            let group = ((op / 2) as u8, b, a);
                            out.push(Item {
                                op,
                                a,
                                b,
                                answer: z,
                                group,
                                part,
                            });
                            out.push(Item {
                                op: op + 1,
                                a: z,
                                b,
                                answer: a,
                                group,
                                part,
                            });
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Err("unknown split".into()),
    }
}
fn audit_joint(c: &str, part: &str) -> Fallible<()> {
    let t = load(c)?;
    let fp = fingerprint(&t);
    let mut results = vec![];
    for (j, x) in rows(part)?.into_iter().enumerate() {
        let (a, k, b) = (x.a, x.op, x.b);
        let y = predict(t.model(), a, k, b)?;
        let own = judge(&t, a, k, b, y)?;
        let wrong = near(x.answer, j % 2 == 0);
        let truth = judge(&t, a, k, b, digits(x.answer))?;
        let falsehood = judge(&t, a, k, b, digits(wrong))?;
        results.push(
            json!({"item":x,"generated":y,"own":own,"true":truth,"foil":wrong,"false":falsehood}),
        );
    }
    assert_eq!(fp, fingerprint(&t));
    println!(
        "{}",
        json!({"part":part,"step":t.step_count(),"fingerprint":fp,"rows":results})
    );
    Ok(())
}
fn control(part: &str) -> Fallible<()> {
    let basis = relations::Memory::learn(&subset("train"), true);
    let mut v = vec![];
    for x in rows(part)? {
        let z = basis.direct_control(x.a, x.op, x.b);
        v.push(json!({"item":x,"prediction":z}));
    }
    println!("{}", json!({"part":part,"rows":v}));
    Ok(())
}

fn ask(src: &str, path: &str, a: i64, op: &str, b: i64) -> Fallible<()> {
    let t = load(src)?;
    let k = OPS.iter().position(|&tag| tag == op).ok_or("use + - × ÷")?;
    if !(0..100).contains(&a) || !(0..14).contains(&b) || (k == 3 && b == 0) {
        return Err("expects left operand 0..99 and right operand 0..13, no zero divisor".into());
    }
    let adapter = field::Field::load_checked(path, &t)?;
    let y = predict(t.model(), a, k, b)?;
    let accept = judge(&t, a, k, b, y)? > 0.;
    let first = number(y);
    let corrected = first.and_then(|z| adapter.infer(a, k, b, z));
    println!(
        "{}",
        json!({"question":format!("{a} {op} {b}"),"first":first,"native_accept":accept,"gated":if accept{first}else{corrected},"one_correction":corrected})
    );
    Ok(())
}

pub(super) fn run(args: &[String]) -> Fallible<()> {
    match args {
        [cmd, rest @ ..] if cmd == "shared" => shared::run(rest)?,
        [cmd, src, path, part] if cmd == "intervene" => intervention(&load(src)?, path, part)?,
        [cmd, root] if cmd == "report" => summary::summarize(Path::new(root))?,
        [cmd, part] if cmd == "legacy-control" => control(part)?,
        [cmd, src, path, a, op, b] if cmd == "ask" => {
            ask(src, path, a.parse()?, op, b.parse()?)?;
        }
        [cmd, src, dir, seed] if cmd == "fit" || cmd == "robust" => {
            let starts = if cmd == "fit" { 1 } else { 6 };
            field::fit(&load(src)?, Path::new(dir), seed.parse()?, starts)?;
        }
        [cmd, src, path, part] if cmd == "score" => field::evaluate(&load(src)?, path, part)?,
        [cmd, src, dir, seed] if cmd == "train" => train_joint(src, Path::new(dir), seed.parse()?)?,
        [cmd, src, part] if cmd == "eval" => audit_joint(src, part)?,
        _ => {
            return Err(concat!(
                "internal train SFT NEW_DIR SEED | eval CHECKPOINT PART | ",
                "fit/robust CHECKPOINT NEW_DIR SEED | score CHECKPOINT FIELD PART | ",
                "ask CHECKPOINT FIELD A OP B | legacy-control PART | report DIR"
            )
            .into());
        }
    }
    Ok(())
}

// Test dependence on the current proposal, without choosing between proposals.
// Each intervention deranges the first answers within an operation. Every
// reassignment is scored separately; the mean has no access to a best case.
fn intervention(t: &Trainer, path: &str, part: &str) -> Fallible<()> {
    let field = field::Field::load_checked(path, t)?;
    let items = rows(part)?;
    let mut first = Vec::new();
    let mut indices: [Vec<usize>; 4] = Default::default();
    let mut main = [0; 4];
    let mut zeros = [0; 4];
    let mut different = [0; 4];
    let mut flipped = [0; 4];
    for (j, x) in items.iter().enumerate() {
        let raw = number(predict(t.model(), x.a, x.op, x.b)?).ok_or("invalid first")?;
        first.push(raw);
        indices[x.op].push(j);
        let corrected = field.infer(x.a, x.op, x.b, raw);
        let cold = field.infer(x.a, x.op, x.b, 0);
        let foil = field.infer(x.a, (x.op + 1) % 4, x.b, raw);
        main[x.op] += usize::from(corrected == Some(x.answer));
        zeros[x.op] += usize::from(cold == Some(x.answer));
        different[x.op] += usize::from(cold != corrected);
        flipped[x.op] += usize::from(foil == Some(x.answer));
    }
    let mut r = SplitMix64::new(4210);
    let mut samples = vec![];
    for _ in 0..24 {
        let mut hits = [0; 4];
        for v in &mut indices {
            if v.len() < 2 {
                return Err("need two examples to permute".into());
            }
            shuffle(v, &mut r);
            for (j, &target) in v.iter().enumerate() {
                let x = &items[target];
                let donor = v[(j + 1) % v.len()];
                let y = field.infer(x.a, x.op, x.b, first[donor]);
                hits[x.op] += usize::from(y == Some(x.answer));
            }
        }
        samples.push(hits);
    }
    println!(
        "{}",
        json!({"part":part,"initial":main,"zero":zeros,"different_from_zero":different,"wrong_op":flipped,"permuted":samples})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    #[test]
    fn no_prompt_or_inverse_family_leaks() -> Fallible<()> {
        let mut seen = BTreeSet::new();
        let mut groups = BTreeMap::new();
        for (part, n) in [
            ("train", 236),
            ("dev", 39),
            ("test", 47),
            ("transfer", 200),
            ("fresh", 122),
            ("far", 80),
        ] {
            let v = rows(part)?;
            assert_eq!(n, v.len());
            for x in v {
                let (a, k, b, z) = (x.a, x.op, x.b, x.answer);
                assert!(seen.insert(prompt(a, k, b)));
                assert!(b < 14 && z <= 99 && a <= 99);
                let base = if k % 2 == 0 { a } else { z };
                let key = ((k / 2) as u8, base.min(b), base.max(b));
                assert_eq!(key, x.group);
                assert_eq!(*groups.entry(key).or_insert(part), part);
                assert!(match k {
                    0 => a + b == z,
                    1 => a - b == z,
                    2 => a * b == z,
                    3 => b > 0 && b * z == a,
                    _ => false,
                });
                assert_eq!(tag(a, k, b, digits(z)).len(), 6);
                for up in [true, false] {
                    assert_eq!((near(z, up) - z).abs(), 1);
                    assert!((0..100).contains(&near(z, up)))
                }
            }
        }
        Ok(())
    }
    #[test]
    fn judgment_label_cannot_leak_into_prefix() {
        for x in subset("train") {
            let z = digits(x.answer);
            let a = receipt(&x, z, true);
            let b = receipt(&x, z, false);
            assert_eq!(&a.token_ids[..6], &b.token_ids[..6]);
            assert_eq!(a.targets[0].token_position, 6);
            assert_eq!(
                a.targets[0].allowed_token_ids,
                b.targets[0].allowed_token_ids
            );
            assert_ne!(a.token_ids[6], b.token_ids[6]);
            assert_ne!(a.token_ids[0], prompt(x.a, x.op, x.b)[0]);
        }
    }
    #[test]
    fn product_control_matches_prior_readout_on_demos() {
        let basis = relations::Memory::learn(&subset("train"), true);
        for x in subset("train") {
            assert_eq!(basis.direct_control(x.a, x.op, x.b), Some(x.answer));
        }
    }
}
