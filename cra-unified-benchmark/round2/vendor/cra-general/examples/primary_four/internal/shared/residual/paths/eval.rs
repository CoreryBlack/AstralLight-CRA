//! Truth is used to create the test environment and score committed decisions.
//! Model-facing interfaces only take a Task, never an Item.
use super::*;
use policy::{Attempt, Policy};
pub const PARTS: [&str; 9] = [
    "train", "dev", "test", "transfer", "fresh", "far", "sealed", "reverse", "novel",
];
pub const ARMS: [&str; 6] = ["parent", "cpu", "uniform", "focus", "located", "random"];

pub fn cases(part: &str) -> Fallible<Vec<Item>> {
    let (name, pairs, reverse): (&'static str, Vec<(i64, i64)>, bool) = match part {
        "extension" => (
            "extension",
            (20..=29)
                .flat_map(|a| (6..=9).map(move |b| (a, b)))
                .collect(),
            false,
        ),
        "reverse" => (
            "reverse",
            (11..=16)
                .flat_map(|a| (6..=9).map(move |b| (a, b)))
                .collect(),
            true,
        ),
        "novel" => (
            "novel",
            (17..=19)
                .flat_map(|a| (6..=9).map(move |b| (a, b)))
                .chain([(24, 4)])
                .chain((6..=9).flat_map(|a| (6..=a).map(move |b| (a, b))))
                .collect(),
            false,
        ),
        _ => return split(part),
    };
    let mut out = vec![];
    for (large, small) in pairs {
        let (a, b) = if reverse {
            (small, large)
        } else {
            (large, small)
        };
        for (op, y) in [(0, a + b), (2, a * b)] {
            if y > 99 || (large < 10 && op == 2) {
                continue;
            }
            let group = ((op / 2) as u8, small, large);
            out.push(Item {
                a,
                b,
                op,
                answer: y,
                group,
                part: name,
            });
            out.push(Item {
                a: y,
                b,
                op: op + 1,
                answer: a,
                group,
                part: name,
            });
        }
    }
    Ok(out)
}
#[derive(Default, Serialize)]
struct Stats {
    n: usize,
    first: usize,
    invalid: usize,
    conflicts: usize,
    conflict_wrong: usize,
    changed: usize,
    fixed: usize,
    harmed: usize,
    last: usize,
    proposal: usize,
    old: usize,
    old_fixed: usize,
    old_harmed: usize,
    alone: usize,
    alone_fixed: usize,
    alone_harmed: usize,
    true_conflict: usize,
    foil_conflict: usize,
    paired: usize,
    prefer_true: usize,
}
fn atomic(m: &GeneralCraLm, p: &Policy, part: &str) -> Fallible<serde_json::Value> {
    let data = cases(part)?;
    let decisions = data
        .iter()
        .map(|x| p.solve(m, Task::from(x)))
        .collect::<Fallible<Vec<Attempt>>>()?;
    let mut counts: [Stats; 5] = Default::default();
    let mut records = vec![];
    for (j, (x, a)) in data.iter().zip(decisions).enumerate() {
        let truth = Some(x.answer);
        let q = Task::from(x);
        let foil = near(x.answer, j % 2 == 0);
        let good = inspect(m, &p.links, q, x.answer)?;
        let bad = inspect(m, &p.links, q, foil)?;
        let conflict = a.before.as_ref().is_some_and(|v| v.conflict);
        for i in [4, x.op] {
            let c = &mut counts[i];
            c.n += 1;
            c.first += usize::from(a.first == truth);
            c.invalid += usize::from(a.first.is_none());
            c.conflicts += usize::from(conflict);
            c.conflict_wrong += usize::from(conflict && a.first != truth);
            c.changed += usize::from(a.first != a.last);
            c.fixed += usize::from(a.first != truth && a.last == truth);
            c.harmed += usize::from(a.first == truth && a.last != truth);
            c.last += usize::from(a.last == truth);
            c.proposal += usize::from(a.proposed == truth);
            c.old += usize::from(a.old == truth);
            c.old_fixed += usize::from(a.first != truth && a.old == truth);
            c.old_harmed += usize::from(a.first == truth && a.old != truth);
            c.alone += usize::from(a.alone == truth);
            c.alone_fixed += usize::from(a.first != truth && a.alone == truth);
            c.alone_harmed += usize::from(a.first == truth && a.alone != truth);
            c.true_conflict += usize::from(good.conflict);
            c.foil_conflict += usize::from(bad.conflict);
            c.paired += usize::from(!good.conflict && bad.conflict);
            c.prefer_true += usize::from(good.discrepancy < bad.discrepancy);
        }
        records.push(json!({"item":x,"attempt":a,"probe":{"true_error":good.discrepancy,"true_conflict":good.conflict,"foil":foil,"foil_error":bad.discrepancy,"foil_conflict":bad.conflict}}));
    }
    Ok(json!({"part":part,"model":p.model,"counts":counts,"records":records}))
}
#[derive(Default, Serialize)]
struct Chains {
    n: usize,
    first: usize,
    last: usize,
    first_both: usize,
    last_both: usize,
    changed: usize,
    fixed: usize,
    harmed: usize,
    changed_step: usize,
    accidental: usize,
}
fn chains(m: &GeneralCraLm, p: &Policy) -> Fallible<serde_json::Value> {
    let items = cases("test")?;
    let mut records = vec![];
    let mut c = Chains::default();
    for x in &items {
        let a = p.solve(m, Task::from(x))?;
        for y in &items {
            if x.answer != y.a || x.group == y.group {
                continue;
            }
            let next = |start: i64| {
                p.solve(
                    m,
                    Task {
                        a: start,
                        op: y.op,
                        b: y.b,
                    },
                )
            };
            let direct = a.first.map(next).transpose()?.and_then(|v| v.first);
            let review = a.last.map(next).transpose()?;
            let final_y = review.as_ref().and_then(|v| v.last);
            let first = direct == Some(y.answer);
            let last = final_y == Some(y.answer);
            let both = last && a.last == Some(x.answer);
            c.n += 1;
            c.first += usize::from(first);
            c.last += usize::from(last);
            c.first_both += usize::from(first && a.first == Some(x.answer));
            c.last_both += usize::from(both);
            c.changed += usize::from(direct != final_y);
            c.harmed += usize::from(first && !last);
            c.fixed += usize::from(!first && last);
            c.changed_step += usize::from(
                a.first != a.last || review.as_ref().is_some_and(|v| v.first != v.last),
            );
            c.accidental += usize::from(last && !both);
            records.push(json!({"input":[x.a,x.op,x.b,y.op,y.b],"truth":[x.answer,y.answer],"raw":[a.first,direct],"verified":[a.last,final_y]}));
        }
    }
    Ok(json!({"model":p.model,"counts":c,"records":records}))
}
pub fn suite(parent: &str, root: &Path, out: &Path) -> Fallible<()> {
    fs::create_dir(out)?;
    for arm in ARMS {
        let src = root.join(format!("{arm}.ckpt"));
        let (t, p) = policy::load_pair(
            if arm == "parent" {
                parent
            } else {
                src.to_str().unwrap()
            },
            root.join(format!("{arm}.policy.json")).to_str().unwrap(),
        )?;
        let start = Instant::now();
        for part in PARTS {
            let v = atomic(t.model(), &p, part)?;
            write_file(out, &format!("{arm}-{part}.json"), &v)?;
        }
        write_file(out, &format!("{arm}-chains.json"), &chains(t.model(), &p)?)?;
        assert_eq!(fingerprint(&t), p.model);
        println!("{} {arm} {:.3}s", p.model, start.elapsed().as_secs_f64());
    }
    Ok(())
}
