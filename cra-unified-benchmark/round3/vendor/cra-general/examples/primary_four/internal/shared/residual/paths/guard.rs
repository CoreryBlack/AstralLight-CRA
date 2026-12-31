//! Supplemental veto. A replay of the same task is not a second witness.
use super::*;
use policy::{Attempt, Policy};
use std::collections::BTreeSet;
pub fn strict(a: &Attempt, q: Task) -> Option<i64> {
    if a.last == a.first {
        return a.first;
    }
    let Some(after) = &a.after else {
        return a.first;
    };
    let mut seen = BTreeSet::new();
    for check in &after.checks {
        let key = (check.link.to, check.input);
        if key == (q.op, [q.a, q.b]) {
            continue;
        }
        if check.prediction.round() != check.expected as f64 {
            return a.first;
        }
        seen.insert(key);
    }
    if seen.len() >= 2 { a.last } else { a.first }
}
#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    raw: usize,
    normal: usize,
    strict: usize,
    changes: usize,
    fixed: usize,
    harmed: usize,
    both: usize,
}
impl Stats {
    fn add(
        &mut self,
        z: i64,
        raw: Option<i64>,
        a: Option<i64>,
        s: Option<i64>,
        intermediate: bool,
    ) {
        let y = Some(z);
        self.n += 1;
        self.raw += usize::from(raw == y);
        self.normal += usize::from(a == y);
        self.strict += usize::from(s == y);
        self.changes += usize::from(s != raw);
        self.fixed += usize::from(raw != y && s == y);
        self.harmed += usize::from(raw == y && s != y);
        self.both += usize::from(s == y && intermediate);
    }
}
fn chains(m: &GeneralCraLm, p: &Policy, right: bool) -> Fallible<serde_json::Value> {
    let ds = eval::cases("test")?;
    let mut stats = Stats::default();
    let mut records = vec![];
    for x in &ds {
        let q = Task::from(x);
        let first = p.solve(m, q)?;
        for y in &ds {
            if x.group == y.group
                || if right {
                    x.answer != y.b || y.a == y.b
                } else {
                    x.answer != y.a
                }
            {
                continue;
            }
            let stage = [first.first, first.last, strict(&first, q)];
            let mut out = [None; 3];
            for (j, start) in stage.iter().enumerate() {
                if let Some(&v) = start.as_ref() {
                    let (a, b) = if right { (y.a, v) } else { (v, y.b) };
                    let Ok(next) = parse_task(&a.to_string(), OPS[y.op], &b.to_string()) else {
                        continue;
                    };
                    let attempt = p.solve(m, next)?;
                    out[j] = match j {
                        0 => attempt.first,
                        1 => attempt.last,
                        _ => strict(&attempt, next),
                    };
                }
            }
            stats.add(y.answer, out[0], out[1], out[2], stage[2] == Some(x.answer));
            records.push(json!({"first_task":x,"next_op":y.op,"fixed_operand":if right{y.a}else{y.b},"gold":y.answer,"step1":stage,"step2":out}));
        }
    }
    Ok(json!({"counts":stats,"records":records}))
}
pub fn audit(src: &str, path: &str) -> Fallible<()> {
    let (t, p) = policy::load_pair(src, path)?;
    let m = t.model();
    let mut results = json!({"model":p.model});
    for part in [
        "test",
        "transfer",
        "fresh",
        "far",
        "sealed",
        "reverse",
        "novel",
        "extension",
    ] {
        let ds = eval::cases(part)?;
        let mut stats = Stats::default();
        let mut records = vec![];
        for x in ds {
            let q = Task::from(&x);
            let a = p.solve(m, q)?;
            let safe = strict(&a, q);
            stats.add(x.answer, a.first, a.last, safe, true);
            records.push(json!({"item":x,"first":a.first,"normal":a.last,"strict":safe}));
        }
        results[part] = json!({"counts":stats,"records":records});
    }
    results["chains"] = chains(m, &p, false)?;
    results["right"] = chains(m, &p, true)?;
    assert_eq!(fingerprint(&t), p.model);
    println!("{results}");
    Ok(())
}
