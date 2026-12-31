//! Rejoin the Rust evaluations by exact problem, not just by aggregate counts.
use super::*;
use serde_json::Value;

#[derive(Default, Serialize)]
struct Judge {
    raw_correct: usize,
    accept_true: usize,
    reject_foil: usize,
    both: usize,
    rank_true_first: usize,
    accept_own_correct: usize,
    reject_own_wrong: usize,
}
impl Judge {
    fn record(&mut self, row: &Value, item: &Item) -> Fallible<(bool, Option<i64>)> {
        let out: [i64; 2] = serde_json::from_value(row["generated"].clone())?;
        let value = number(out);
        let hit = value == Some(item.answer);
        let accept = score(row, "own")? > 0.;
        let pos = score(row, "true")?;
        let neg = score(row, "false")?;
        self.raw_correct += hit as usize;
        self.accept_true += (pos > 0.) as usize;
        self.reject_foil += (neg <= 0.) as usize;
        self.both += (pos > 0. && neg <= 0.) as usize;
        self.rank_true_first += (pos > neg) as usize;
        self.accept_own_correct += (hit && accept) as usize;
        self.reject_own_wrong += (!hit && !accept) as usize;
        Ok((accept, value))
    }
}
fn score(row: &Value, key: &str) -> Fallible<f64> {
    Ok(row[key].as_f64().ok_or("missing judge score")?)
}
#[derive(Default, Serialize)]
struct Projection {
    correct: [usize; 4],
    zero: usize,
    no_answer: usize,
    paired: usize,
    accept_true: usize,
    reject_foil: usize,
    gate: usize,
    fixed: usize,
    broken: usize,
    slope_good: [usize; 4],
}
impl Projection {
    fn record(&mut self, r: &Value, x: &Item, accept: bool, raw: Option<i64>) -> Fallible<()> {
        let v = serde_json::from_value::<Option<i64>>(r["prediction"].clone())?;
        let ok = v == Some(x.answer);
        let first_ok = raw == Some(x.answer);
        self.correct[x.op] += ok as usize;
        self.no_answer += v.is_none() as usize;
        self.gate += if accept { first_ok } else { ok } as usize;
        self.fixed += (!first_ok && ok) as usize;
        self.broken += (first_ok && !ok) as usize;
        self.zero += (r["zero"] == x.answer) as usize;
        let pos = r["accept_true"].as_bool().ok_or("missing true")?;
        let neg = !r["accept_foil"].as_bool().ok_or("missing foil")?;
        self.paired += (pos && neg) as usize;
        self.accept_true += pos as usize;
        self.reject_foil += neg as usize;
        // Diagnostic only, after all decisions. Not part of any learned update.
        let a = x.a as f64;
        let b = x.b as f64;
        let target = match x.op {
            0 => [1., 1.],
            1 => [1., -1.],
            2 => [b, a],
            3 => [1. / b, -a / (b * b)],
            _ => unreachable!(),
        };
        let slopes: Option<[f64; 2]> = serde_json::from_value(r["diagnostic_slopes"].clone())?;
        let good = slopes.is_some_and(|s| {
            s.iter()
                .zip(target)
                .all(|(v, t)| (v - t).abs() <= 0.1 * t.abs().max(1.))
        });
        self.slope_good[x.op] += good as usize;
        Ok(())
    }
}
fn read(dir: &Path, name: &str, part: &str, items: &[Item]) -> Fallible<Value> {
    let obj: Value = serde_json::from_slice(&fs::read(dir.join(format!("{name}-{part}.json")))?)?;
    let list = obj["rows"].as_array().ok_or("missing rows")?;
    if obj["part"] != part || list.len() != items.len() {
        return Err("part mismatch".into());
    }
    for (j, (row, x)) in list.iter().zip(items).enumerate() {
        if row["item"] != json!(x)
            || (name != "legacy" && row["foil"] != near(x.answer, j % 2 == 0))
        {
            return Err("row mismatch".into());
        }
    }
    Ok(obj)
}
pub(super) fn summarize(root: &Path) -> Fallible<()> {
    let mut result = json!({});
    for part in ["train", "dev", "test", "transfer", "fresh", "far"] {
        let items = rows(part)?;
        let mut ns = [0; 4];
        let control = read(root, "legacy", part, &items)?;
        let mut legacy = 0;
        for (j, item) in items.iter().enumerate() {
            ns[item.op] += 1;
            legacy += usize::from(control["rows"][j]["prediction"] == item.answer);
        }
        let mut report = json!({"total":ns,"n":items.len(),"legacy":legacy});
        for seed in ["11", "23", "37"] {
            let dir = root.join(seed);
            let joint = read(&dir, "joint", part, &items)?;
            let sham = read(&dir, "sham", part, &items)?;
            let mut live = Judge::default();
            let mut random = Judge::default();
            let mut first = vec![];
            for (j, item) in items.iter().enumerate() {
                first.push(live.record(&joint["rows"][j], item)?);
                random.record(&sham["rows"][j], item)?;
            }
            let mut info = json!({"native":live,"sham":random});
            for family in ["single", "robust"] {
                for name in [
                    "affine", "demos", "feedback", "shuffled", "receipts", "guided",
                ] {
                    let proj = read(&dir.join(family), name, part, &items)?;
                    if proj["parent"] != joint["fingerprint"] || proj["setting"] != name {
                        return Err("adapter mismatch".into());
                    }
                    let mut s = Projection::default();
                    for (j, x) in items.iter().enumerate() {
                        let row = &proj["rows"][j];
                        let (accept, raw) = first[j];
                        if row["initial"] != json!(raw) {
                            return Err("initial answer mismatch".into());
                        }
                        s.record(row, x, accept, raw)?;
                    }
                    info[family][name] = json!(s);
                }
            }
            report[seed] = info;
        }
        result[part] = report;
    }
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
