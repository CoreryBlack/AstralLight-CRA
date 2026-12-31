use cra_general::rng::SplitMix64;
use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn main() -> R<()> {
    let begin = Instant::now();
    let args: Vec<_> = env::args().collect();
    let [root, split, seed, arm, budget, mode] = &args[1..] else {
        panic!()
    };
    let s = seed.parse()?;
    let a = arm.chars().next().unwrap();
    let cfg = config();
    let cap = if budget == "feedback" {
        cfg.feedback
    } else {
        cfg.compute
    };
    let dir = format!("{root}/{split}-{s}-{a}-{budget}-{mode}");
    fs::create_dir(&dir)?;
    let tasks = tasks(s, split);
    let mut m = Model::new(s, a, mode)?;
    let mut rng = SplitMix64::new(s + 9876);
    let mut log = vec![];
    let mut old: Vec<(usize, usize, f64)> = vec![];
    for (t, task) in tasks.iter().enumerate() {
        if mode == "cold" && t != 4 {
            continue;
        }
        let mut pool = task.inputs.clone();
        let mut used = 0;
        let mut fresh = vec![];
        let mut history = old.clone();
        let mut rows = vec![];
        for i in 0..=13 {
            let b = m.save();
            assert!(b.len() <= cfg.storage);
            let sha = hash(&b);
            let path = format!("{dir}/{sha}.bin");
            if !std::path::Path::new(&path).exists() {
                put(&path, &b);
            }
            let mut entry = json!({"sha":sha,"bytes":b.len(),"info":m.info(),"spent":used});
            if i == 13 {
                rows.push(entry);
                break;
            }
            let mut options: Vec<_> = pool.iter().map(|r| [r[0], r[1]]).collect();
            let clock = Instant::now();
            let pre = meter();
            let mut review = None;
            let mut why = Value::Null;
            let mut index = 0;
            if i >= 8 {
                if mode == "native" && !history.is_empty() {
                    for &(k, id, _) in &history {
                        let [x, z, _] = m.recall(tasks[k].code, id);
                        options.push([x, z]);
                    }
                    (index, why) = m.choose(task.code, task.dim, &options);
                    if index >= pool.len() {
                        review = Some(index - pool.len())
                    }
                } else if i >= 10
                    && !history.is_empty()
                    && matches!(mode.as_str(), "fixed" | "random" | "replay")
                {
                    review = Some(match mode.as_str() {
                        "fixed" => history
                            .iter()
                            .position(|r| r.0 == (i - 10) % t)
                            .unwrap_or(0),
                        "random" => rng.next_u64() as usize % history.len(),
                        _ => (0..history.len())
                            .max_by(|&u, &v| history[u].2.total_cmp(&history[v].2))
                            .unwrap(),
                    });
                } else {
                    (index, why) = m.choose(task.code, task.dim, &options);
                }
            }
            let (k, row, id) = if let Some(j) = review {
                let (k, id, _) = history.remove(j);
                (k, m.recall(tasks[k].code, id), id)
            } else {
                (t, pool.remove(index), fresh.len())
            };
            let sel = meter();
            let c = tasks[k].code;
            let x = &row[..tasks[k].dim];
            let (p, route) = m.predict(c, x, false);
            let pred = meter();
            let detail = m.learn(c, x, row[2]);
            let end = meter();
            let cost = end[0] - pre[0];
            assert!(p.is_finite());
            if review.is_none() {
                fresh.push((t, id, (p - row[2]).abs()));
            }
            let ok = used + cost <= cap;
            entry["next"] = json!({"row":row,"task":k+1,"id":id,"review":review,"options":options,"index":index,"why":why,"pred":p,"graph":route,"event":detail,"cost":cost,"select":sel[0]-pre[0],"predict":pred[0]-sel[0],"update":end[0]-pred[0],"cycles":end[1]-pre[1],"energy":end[3].saturating_sub(pre[3]),"ns":clock.elapsed().as_nanos(),"accepted_step":ok});
            rows.push(entry);
            if !ok {
                m = Model::restore(&b)?;
                assert_eq!(m.save(), b);
                break;
            }
            used += cost;
        }
        if budget == "feedback" {
            assert_eq!(rows.len(), 14, "feedback ceiling");
        }
        old.extend(fresh);
        log.push(json!({"stage":t+1,"rows":rows}));
    }
    put(
        format!("{dir}/log.json"),
        &serde_json::to_vec(
            &json!({"stages":log,"meter":meter(),"wall":begin.elapsed().as_secs_f64()}),
        )?,
    );
    Ok(())
}
