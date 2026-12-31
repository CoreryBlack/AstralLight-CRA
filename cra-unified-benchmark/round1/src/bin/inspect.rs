//! Independent post-run checks, never linked by the workers.
use cra_general::NativeCra;
use cra_ucb::{models::Model, *};
use serde_json::Value;
use std::{collections::BTreeSet, env, fmt::Write, fs};
fn read(s: String) -> Value {
    serde_json::from_slice(&fs::read(s).unwrap()).unwrap()
}
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let (base, again, out) = (&args[1], &args[2], &args[3]);
    fs::create_dir(out)?;
    let keys = read("data/oracle.json".into());
    let mut ids = BTreeSet::new();
    let mut coef = BTreeSet::new();
    let mut oracle = String::from("seed,task,split,instance,x,target,oracle\n");
    let mut bypass = String::from("seed,task,split,step,x,y,used,full,without_graph\n");
    let mut n = 0;
    let mut scored = 0;
    let mut gates = 0;
    let mut changed = 0;
    let c = config();
    for &s in &c.seeds {
        for t in 1..=3 {
            for split in ["train", "val", "test"] {
                for ep in load(s, t, split) {
                    assert!(ids.insert(ep.instance));
                    let key = keys
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|k| k[3] == ep.instance)
                        .unwrap();
                    assert!(key[0] == split && key[1] == s && key[2] == t && key[7] == ep.code);
                    let a: Vec<i64> = key[6]
                        .as_array()
                        .unwrap()
                        .iter()
                        .enumerate()
                        .map(|(i, z)| z.as_i64().unwrap() * key[4].as_i64().unwrap().pow(i as u32))
                        .collect();
                    assert_eq!(a.len(), t + 1);
                    assert!(coef.insert(a.clone()));
                    assert_ne!(a[t], 0);
                    let mut xset = BTreeSet::new();
                    for &[x, y] in ep.inputs.iter().chain(&ep.tests) {
                        assert!(xset.insert(x as i64));
                        let z: i64 = a
                            .iter()
                            .enumerate()
                            .map(|(i, b)| b * (x as i64).pow(i as u32))
                            .sum();
                        assert_eq!(y, z as f64);
                        writeln!(oracle, "{s},{t},{split},{},{x},{y},{z}", ep.instance)?;
                    }
                }
            }
            let mut common = Value::Null;
            for a in ARMS.chars() {
                let d = format!("{s}-{t}-{a}");
                let dir = format!("{base}/{d}");
                let train = read(format!("{dir}/train.json"));
                assert!(train["total"].as_u64().unwrap() <= c.warm);
                if a == 'A' {
                    common = train["prepared"]["parameter_hash"].clone()
                }
                if "ABCD".contains(a) {
                    assert_eq!(train["prepared"]["parameter_hash"], common);
                }
                let initial = format!("{dir}/initial.bin");
                if "AEFG".contains(a) {
                    assert_eq!(
                        fs::read(initial)?,
                        fs::read(format!("{again}/{d}/initial.bin"))?
                    );
                    n += 1;
                    let rows = train["updates"].as_array().unwrap();
                    assert_eq!(rows.len(), 39);
                    for (i, ep) in load(s, t, "train").iter().enumerate() {
                        for (j, [x, y]) in ep.inputs.iter().enumerate() {
                            let z = &rows[13 * i + j];
                            assert!(z["x"] == *x && z["y"] == *y);
                            let f = z["snapshot"]["file"].as_str().unwrap();
                            let b = fs::read(format!("{dir}/{f}"))?;
                            assert!(b.len() <= c.storage);
                            assert_eq!(hash(&b), z["snapshot"]["sha"]);
                            assert_eq!(b, fs::read(format!("{again}/{d}/{f}"))?);
                            n += 1;
                        }
                    }
                }
                for split in ["val", "test"] {
                    let ep = &load(s, t, split)[0];
                    let steps = read(format!("{dir}/{split}.json"));
                    let other = read(format!("{again}/{d}/{split}.json"));
                    let cut = |steps: &Value| {
                        steps
                            .as_array()
                            .unwrap()
                            .iter()
                            .take_while(|e| e["cumulative"].as_u64().unwrap() <= c.compute)
                            .count()
                    };
                    if cut(&steps) != cut(&other) {
                        changed += 1;
                    }
                    let pred = read(format!("{base}/predictions/{d}-{split}.json"));
                    let repeat = read(format!("{again}/predictions/{d}-{split}.json"));
                    let mut pool = ep.inputs.clone();
                    let mut inst = 0;
                    for i in 0..=13 {
                        let snap = if i == 0 {
                            &train["prepared"]
                        } else {
                            let e = &steps[i - 1];
                            let k = e["choice"].as_u64().unwrap() as usize;
                            if i <= 8 || !matches!(a, 'D' | 'F') {
                                assert_eq!(k, 0)
                            }
                            assert_eq!(
                                e["pool"],
                                serde_json::json!(pool.iter().map(|r| r[0]).collect::<Vec<_>>())
                            );
                            let [x, y] = pool.remove(k);
                            assert!(e["x"] == x && e["y"] == y && e["instance"] == ep.instance);
                            inst += e["cost"][0].as_u64().unwrap();
                            assert_eq!(e["cumulative"], inst);
                            assert_eq!(
                                e["grad"],
                                match a {
                                    'A' => 1,
                                    'C' => 3,
                                    _ => 0,
                                }
                            );
                            assert_eq!(
                                e["rls"],
                                match a {
                                    'E' | 'F' => 1,
                                    'G' => 3,
                                    _ => 0,
                                }
                            );
                            &e["snapshot"]
                        };
                        if "BD".contains(a) {
                            assert_eq!(snap["parameter_hash"], common);
                        }
                        let file = snap["file"].as_str().unwrap();
                        let b = fs::read(format!("{dir}/{file}"))?;
                        assert!(b.len() <= c.storage);
                        assert_eq!(hash(&b), snap["sha"]);
                        assert_eq!(snap["sha"], pred[i]["sha"]);
                        assert_eq!(b, fs::read(format!("{again}/{d}/{file}"))?);
                        if i > 0 || split == "val" {
                            n += 1;
                        }
                        let mut model = Model::restore(&b)?;
                        assert_eq!(model.parameters(), snap["parameter_hash"]);
                        let f = if a == 'F' {
                            let len = u64::from_le_bytes(b[1..9].try_into()?) as usize;
                            Some(NativeCra::restore(&b[9..9 + len])?)
                        } else {
                            None
                        };
                        for (j, &[x, y]) in ep.tests.iter().enumerate() {
                            let z = &pred[i]["rows"][j];
                            assert!(z["x"] == x && z["y"] == y);
                            let (p, route) = model.predict(x);
                            assert_eq!(z["p"], p);
                            assert_eq!(z["route"], route);
                            assert_eq!(repeat[i]["rows"][j]["p"], p);
                            if z["inst"].as_u64().unwrap() > c.inference {
                                gates += 1;
                            }
                            if let Some(f) = &f {
                                let alt = f.model().predict_relation(ep.code, &[x])?;
                                writeln!(
                                    bypass,
                                    "{s},{t},{split},{i},{x},{y},{},{p},{alt}",
                                    route["graph"]
                                )?;
                            }
                            scored += 1;
                        }
                        assert_eq!(model.save(), b);
                    }
                    assert!(pool.is_empty() && inst <= c.feedback);
                }
            }
        }
    }
    put(format!("{out}/oracle.csv"), oracle.as_bytes());
    put(format!("{out}/bypass.csv"), bypass.as_bytes());
    let msg = format!(
        "distinct_tasks={} identical_checkpoints={n} replicated_predictions={scored} inference_overruns={gates} changed_compute_cuts={changed}/126\n",
        ids.len()
    );
    put(format!("{out}/checks.txt"), msg.as_bytes());
    print!("{msg}");
    Ok(())
}
