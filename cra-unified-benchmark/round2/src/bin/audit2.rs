use cra_ucb::*;
use serde_json::Value;
use std::{env, fmt::Write, fs};
fn read(path: String) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}
fn main() -> R<()> {
    let mut rows = String::from("name,stage,step,hit,spent\n");
    let mut count = 0;
    let mut reviewed = 0;
    for root in ["first", "diagnostic", "repeat"] {
        let mut entries = fs::read_dir(format!("{root}/run"))
            .or_else(|_| fs::read_dir("repeat"))?
            .map(|p| p.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        entries.sort();
        for name in entries {
            let p = name.split('-').collect::<Vec<_>>();
            let seed = p[1].parse()?;
            let ts = tasks(seed, p[0]);
            let dir = if root == "repeat" {
                format!("{root}/{name}")
            } else {
                format!("{root}/run/{name}")
            };
            let log = read(format!("{dir}/log.json"));
            let mut known = vec![vec![]; 5];
            for s in log["stages"].as_array().unwrap() {
                let t = s["stage"].as_u64().unwrap() as usize;
                let mut pool = ts[t - 1].inputs.clone();
                let v = s["rows"].as_array().unwrap();
                let mut spent = 0;
                for (i, r) in v.iter().enumerate() {
                    assert_eq!(r["spent"], spent);
                    if root == "repeat" {
                        let h = r["sha"].as_str().unwrap();
                        assert_eq!(
                            fs::read(format!("{dir}/{h}.bin"))?,
                            fs::read(format!("first/run/{name}/{h}.bin"))?
                        );
                    }
                    let e = &r["next"];
                    if e.is_null() {
                        continue;
                    }
                    let k = e["task"].as_u64().unwrap() as usize;
                    let id = e["id"].as_u64().unwrap() as usize;
                    let row: [f64; 3] = serde_json::from_value(e["row"].clone())?;
                    if e["review"].is_null() {
                        assert_eq!(t, k);
                        let idx = e["index"].as_u64().unwrap() as usize;
                        if i < 8 {
                            assert_eq!(idx, 0)
                        }
                        assert_eq!(pool.remove(idx), row);
                        if e["accepted_step"] == true {
                            assert_eq!(id, known[k - 1].len());
                            known[k - 1].push(row);
                        }
                    } else {
                        assert!(k < t);
                        assert_eq!(known[k - 1][id], row);
                        reviewed += 1;
                    }
                    spent += e["cost"].as_u64().unwrap();
                    assert_eq!(
                        e["accepted_step"],
                        spent
                            <= if p[3] == "compute" {
                                config().compute
                            } else {
                                config().feedback
                            }
                    );
                    if root == "first" && e["accepted_step"] == true {
                        count += 1;
                    }
                }
                if root == "diagnostic" {
                    let preds = read(format!("diagnostic/pred/{name}.json"));
                    let end = preds
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|r| r["stage"] == t && r["task"] == t && r["step"] == v.len() - 1)
                        .unwrap();
                    let hit = end["preds"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .zip(&ts[t - 1].tests)
                        .filter(|(a, b)| {
                            a[0].as_f64().unwrap().round() == b[2]
                                && a[3].as_u64().unwrap() <= config().inference
                        })
                        .count();
                    writeln!(
                        rows,
                        "{name},{t},{},{hit},{}",
                        v.len() - 1,
                        v.last().unwrap()["spent"]
                    )?;
                }
            }
        }
    }
    println!("accepted {count} reviews {reviewed}");
    put(env::args().nth(1).unwrap(), rows.as_bytes());
    Ok(())
}
