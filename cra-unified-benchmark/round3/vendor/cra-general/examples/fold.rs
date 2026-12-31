//! Distill archived transition and order demonstrations. No classroom modules linked.
use cra_general::{
    reversible::{
        Unit,
        fold::{Control, Demo, Event, Fold, Point},
    },
    train::Trainer,
};
use serde_json::{Value, json};
use std::{env, fs, path::Path};
type R<T> = Result<T, Box<dyn std::error::Error>>;
const ROOT: &str = "experiments/verification/cra-school-v1/paired-v1";
const PRIOR: &str = "experiments/runs/cra-dispute-v1/second/retained";
fn read(p: String) -> R<Value> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
fn point(x: &Value) -> Option<Point> {
    Some([x[0].as_f64()?, x[1].as_f64()?])
}
fn mark(c: u8) -> u32 {
    b"+^-*/"
        .iter()
        .position(|x| *x == c)
        .map(|i| i as u32)
        .unwrap_or(c as u32)
}
// Lexical input adapter only. No expression tree, operand stack or precedence.
fn tokens(text: &str, names: &Value) -> Option<Vec<Event>> {
    let mut s = text.as_bytes();
    let mut out = vec![];
    while let Some(&c) = s.first() {
        if c.is_ascii_digit() {
            let n = s
                .iter()
                .take_while(|b| b.is_ascii_digit() || **b == b'.')
                .count();
            let t = std::str::from_utf8(&s[..n]).ok()?;
            if t.matches('.').count() > 1 || t.ends_with('.') || t.len() > 17 {
                return None;
            }
            let scale = t.split_once('.').map_or(0, |x| x.1.len());
            out.push(Event::Value([
                t.replace('.', "").parse().ok()?,
                10f64.powi(scale.try_into().ok()?),
            ]));
            s = &s[n..];
        } else if c.is_ascii_alphabetic() {
            let n = s.iter().take_while(|b| b.is_ascii_alphabetic()).count();
            out.push(Event::Value(point(
                &names[std::str::from_utf8(&s[..n]).ok()?],
            )?));
            s = &s[n..];
        } else {
            if c.is_ascii_control() && !c.is_ascii_whitespace() {
                return None;
            }
            if !c.is_ascii_whitespace() {
                out.push(Event::Mark(mark(c)))
            }
            s = &s[1..];
        }
    }
    Some(out)
}
fn train(out: &Path, seed: u64, id: u64) -> R<()> {
    let t = Trainer::load_checkpoint(format!("{PRIOR}/packed-{seed}.ckpt"))?;
    let prior: Unit = serde_json::from_slice(&fs::read(format!("{PRIOR}/layout-{seed}.json"))?)?;
    let mut m = t.model().clone();
    let q = read(format!("{ROOT}/s{id}/questions.json"))?;
    let a = read(format!("{ROOT}/s{id}/main-submission.json"))?;
    let mut rows: [Vec<Demo>; 5] = Default::default();
    let mut gap = vec![];
    let mut skills: [Vec<Demo>; 5] = Default::default();
    let mut priority: [Vec<bool>; 5] = Default::default();
    for (x, y) in q
        .as_array()
        .unwrap()
        .iter()
        .zip(a["answers"].as_array().unwrap())
    {
        if let Some(op) = x["Skill"][0].as_str() {
            let k = mark(op.as_bytes()[0]) as usize;
            let args = &x["Skill"][1];
            let target = &y["value"]["Unit"];
            if k < 5 && target[1].is_null() {
                if let Some(z) = target[0].as_i64() {
                    if z.unsigned_abs() <= 9007199254740991 {
                        skills[k].push([
                            [args[0].as_f64().unwrap(), 1.],
                            [args[1].as_f64().unwrap(), 1.],
                            [z as f64, 1.],
                        ]);
                    }
                }
            }
        }
        let x = &x["Expression"];
        let Some(text) = x["text"].as_str() else {
            continue;
        };
        let Some(steps) = y["steps"].as_array() else {
            continue;
        };
        let Some(events) = tokens(text, &x["bindings"]) else {
            continue;
        };
        if let [Event::Value(a), Event::Mark(k), Event::Value(b)] = events.as_slice() {
            if *k < 5 && steps.len() == 1 && a[0] <= 100. && b[0] <= 100. {
                rows[*k as usize].push([*a, *b, point(&steps[0]).unwrap()]);
            }
        }
        // Pairwise order supervision from flat demonstrations.
        if events
            .iter()
            .enumerate()
            .all(|(i, e)| matches!((i % 2, e), (0, Event::Value(_)) | (1, Event::Mark(0..=4))))
        {
            let order = y["order"].as_array().unwrap();
            for (i, e) in events.iter().skip(1).step_by(2).enumerate() {
                if let Event::Mark(k) = e {
                    let rank = |j: usize| order.iter().position(|v| v == &json!(j));
                    for j in [i.checked_sub(1), Some(i + 1)].into_iter().flatten() {
                        if let (Some(u), Some(v)) = (rank(i), rank(j)) {
                            priority[*k as usize].push(u < v)
                        }
                    }
                }
            }
        }
        if text.contains(")(") && steps.len() == 3 && y["order"] == json!([0, 2, 1]) {
            gap.push(std::array::from_fn(|i| point(&steps[i]).unwrap()));
        }
    }
    // One extra, isolated identity demonstration. No arithmetic labels.
    let demo = tokens("(42)", &Value::Null).unwrap();
    let [Event::Mark(a), Event::Value([42., 1.]), Event::Mark(b)] = demo[..] else {
        unreachable!()
    };
    for (row, extra) in rows.iter_mut().zip(skills) {
        if row.len() < 8 {
            *row = extra;
        }
    }
    let layout = Fold::train(prior, &mut m, &rows, &gap, [a, b], &priority)?;
    let n = m.weights().iter().map(|(_, w)| w.numel()).sum::<usize>();
    assert_eq!(n, 8478);
    println!(
        "{seed} {n} {:?} gap {} priority {:?}",
        rows.each_ref().map(Vec::len),
        gap.len(),
        priority.each_ref().map(Vec::len)
    );
    fs::write(
        out.join(format!("fold-{seed}.json")),
        serde_json::to_vec(&layout)?,
    )?;
    Trainer::new(m, *t.config())?.save_checkpoint(out.join(format!("fold-{seed}.ckpt")))?;
    Ok(())
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3
        || !matches!(args[2].as_str(), "predict" | "fit" | "ask" | "stream")
        || (args[2] == "ask" && args.len() < 5)
    {
        return Err("fold DIR fit|predict|stream|ask WORLD TEXT [BINDINGS]".into());
    }
    let out = Path::new(&args[1]);
    if args[2] == "fit" {
        fs::create_dir(out)?;
    }
    for (seed, id) in [(101, 11), (211, 23), (307, 37)] {
        if args[2] == "fit" {
            train(out, seed, id)?;
            continue;
        }
        let t = Trainer::load_checkpoint(out.join(format!("fold-{seed}.ckpt")))?;
        let f: Fold = serde_json::from_slice(&fs::read(out.join(format!("fold-{seed}.json")))?)?;
        let net = f.compile(t.model())?;
        if args[2] == "stream" {
            for line in std::io::stdin().lines() {
                let x: Value = serde_json::from_str(&line?)?;
                let ev = tokens(x["text"].as_str().ok_or("missing text")?, &x["bindings"])
                    .unwrap_or_default();
                println!(
                    "{}",
                    json!(net.run(
                        x["world"].as_u64().ok_or("missing world")? as usize,
                        &ev,
                        Control::Full
                    ))
                );
            }
            break;
        }
        if args[2] == "ask" {
            let names = if args.len() > 5 {
                serde_json::from_str(&args[5])?
            } else {
                Value::Null
            };
            let result = net.run(
                args[3].parse()?,
                &tokens(&args[4], &names).ok_or("invalid input")?,
                Control::Full,
            );
            println!("{}", json!(result));
            break;
        }
        assert_eq!(args[2], "predict");
        let old = f.restore(t.model())?;
        Trainer::new(f.prior.shared(&old)?, *t.config())?
            .save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
        Trainer::new(old, *t.config())?.save_checkpoint(out.join(format!("packed-{seed}.ckpt")))?;
        fs::write(
            out.join(format!("layout-{seed}.json")),
            serde_json::to_vec(&f.prior)?,
        )?;
        let q = read(format!("{ROOT}/later{id}/fresh-paper.json"))?;
        let mut results = vec![];
        for (i, x) in q.as_array().unwrap().iter().enumerate() {
            let Some(x) = x.get("Expression") else {
                continue;
            };
            let world = ["A", "B", "C"]
                .iter()
                .position(|s| x["world"] == *s)
                .unwrap();
            let ev = tokens(x["text"].as_str().unwrap(), &x["bindings"]).unwrap_or_default();
            let arms = [
                Control::Full,
                Control::Serial,
                Control::Permute,
                Control::NoWrap,
                Control::NoContact,
                Control::NoSeries,
                Control::NoTransition,
                Control::Identity,
            ]
            .map(|mode| net.run(world, &ev, mode));
            results.push(json!([i, arms]));
        }
        fs::write(
            out.join(format!("pred-{seed}.json")),
            serde_json::to_vec(&results)?,
        )?;
    }
    Ok(())
}
