use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let root = &args[1];
    let out = &args[2];
    fs::create_dir(out)?;
    for item in fs::read_dir(root)? {
        let name = item?.file_name().into_string().unwrap();
        let fields: Vec<_> = name.split('-').collect();
        let ts = tasks(fields[1].parse()?, fields[0]);
        let path = format!("{root}/{name}");
        let log: Value = serde_json::from_slice(&fs::read(format!("{path}/log.json"))?)?;
        let mut scored = vec![];
        for stage in log["stages"].as_array().unwrap() {
            let t = stage["stage"].as_u64().unwrap() as usize;
            let rows = stage["rows"].as_array().unwrap();
            for (i, r) in rows.iter().enumerate() {
                let sha = r["sha"].as_str().unwrap();
                let b = fs::read(format!("{path}/{sha}.bin"))?;
                assert_eq!(hash(&b), sha);
                let mut m = Model::restore(&b)?;
                for j in 1..=t {
                    if j != t && (i + 1 != rows.len() || fields[4] == "cold") {
                        continue;
                    }
                    let task = &ts[j - 1];
                    let mut preds = vec![];
                    for row in &task.tests {
                        let x = &row[..task.dim];
                        let clock = Instant::now();
                        let pre = meter();
                        let (p, g) = m.predict(task.code, x, false);
                        let end = meter();
                        let ns = clock.elapsed().as_nanos();
                        let raw = if g {
                            m.predict(task.code, x, true).0
                        } else {
                            p
                        };
                        assert!(p.is_finite() && raw.is_finite());
                        preds.push(json!([
                            p,
                            g,
                            raw,
                            end[0] - pre[0],
                            end[1] - pre[1],
                            ns,
                            end[3].saturating_sub(pre[3]),
                            end[2]
                        ]));
                    }
                    scored.push(json!({"stage":t,"step":i,"task":j,"sha":sha,"preds":preds}));
                }
                assert_eq!(b, m.save());
            }
        }
        put(format!("{out}/{name}.json"), &serde_json::to_vec(&scored)?);
    }
    Ok(())
}
