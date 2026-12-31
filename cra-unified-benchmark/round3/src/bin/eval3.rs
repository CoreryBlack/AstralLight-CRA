use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let root = &args[1];
    let out = &args[2];
    fs::create_dir(out)?;
    for f in fs::read_dir(root)? {
        let name = f?.file_name().into_string().unwrap();
        let fields: Vec<_> = name.split('-').collect();
        let [split, seed, arm, budget, mode, group] = fields[..] else {
            panic!()
        };
        let dir = format!("{root}/{name}");
        let a = arm.chars().next().unwrap();
        let s = seed.parse()?;
        let parent = prior(split, s, a, budget);
        let log: Value = serde_json::from_slice(&fs::read(format!("{dir}/log.json"))?)?;
        assert_eq!(log["parent"], hash(&parent));
        let sets = cases(split, s);
        let mut old: Vec<Task> =
            serde_json::from_slice(&fs::read(format!("../round2/data/{s}-{split}.json"))?)?;
        old.push(sets[1].task.clone());
        let mut scored = vec![];
        let mut last = hash(&Model::start(&parent, mode)?.save());
        for st in log["stages"].as_array().unwrap() {
            let j = st["case"].as_u64().unwrap() as usize;
            let rows = st["rows"].as_array().unwrap();
            let mut b = parent.clone();
            assert_eq!(rows[0]["sha"], last);
            for (i, r) in rows.iter().enumerate() {
                b = unpack(
                    &fs::read(format!("{dir}/{}", r["file"].as_str().unwrap()))?,
                    &b,
                    r["bytes"].as_u64().unwrap() as usize,
                );
                last = hash(&b);
                assert_eq!(last, r["sha"]);
                let mut m = Model::restore(&b)?;
                let mut todo = vec![(0, &sets[j].task)];
                if group == "six" && (i + 1 == rows.len() || i == 0) {
                    for (k, t) in old.iter().take(if j == 2 { 6 } else { 5 }).enumerate() {
                        todo.push((k + 1, t))
                    }
                }
                for (idx, t) in todo {
                    let mut v = vec![];
                    for row in &t.tests {
                        let x = &row[..t.dim];
                        let clock = Instant::now();
                        let pre = meter();
                        let (p, g, u) = m.answer(t.code, x, mode);
                        let end = meter();
                        let ns = clock.elapsed().as_nanos();
                        let raw = if g { m.predict(t.code, x, true).0 } else { p };
                        assert!(p.is_finite() && raw.is_finite());
                        v.push(json!([
                            p,
                            g,
                            u,
                            raw,
                            end[0] - pre[0],
                            end[1] - pre[1],
                            end[3].saturating_sub(pre[3]),
                            ns,
                            end[2]
                        ]));
                    }
                    scored.push(json!({"case":j,"i":i,"old":idx,"v":v,"sha":last}));
                }
                assert_eq!(m.save(), b);
            }
        }
        put(format!("{out}/{name}.json"), &serde_json::to_vec(&scored)?);
    }
    Ok(())
}
