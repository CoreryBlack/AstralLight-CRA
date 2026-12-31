use super::*;
use policy::read;
use serde_json::Value;
use std::collections::BTreeMap;
type Counts = BTreeMap<String, u64>;
fn accumulate(map: &mut Counts, row: &Value) -> Fallible<()> {
    let get = |key: &str| row[key].as_u64().unwrap_or_default();
    let final_key = if row.get("strict").is_some() {
        "strict"
    } else {
        "last"
    };
    let start_key = if final_key == "strict" {
        "raw"
    } else {
        "first"
    };
    if get(start_key) + get("fixed") != get(final_key) + get("harmed") {
        return Err("inconsistent repair counts".into());
    }
    for (key, v) in row.as_object().ok_or("invalid counts")? {
        *map.entry(key.clone()).or_default() += v.as_u64().ok_or("non-integer metric")?;
    }
    Ok(())
}

pub fn make(run: &Path, results: &Path) -> Fallible<()> {
    let mut report = json!({});
    let mut timings = [0.; 5];
    let mut summary = BTreeMap::<String, Counts>::new();
    for seed in ["11", "23", "37"] {
        let src = run.join(seed);
        let dst = results.join(seed);
        let fit: Value = read(&src.join("fit.json"))?;
        let bench: Value = read(&results.join(format!("{seed}-bench.json")))?;
        let d: Value = read(&src.join("discovery.json"))?;
        let audit: Value = read(&dst.join("diagnosis.json"))?;
        let guard: Value = read(&dst.join("guard.json"))?;
        assert_eq!(audit["parent"], fit["parent"]);
        assert_eq!(guard["model"], fit["located"]["model"]);
        assert_eq!(d["attempts"].as_array().unwrap().len(), 236);
        for (i, v) in [
            &fit["cpu"]["fit"]["elapsed_s"],
            &fit["uniform"]["fit"]["elapsed_s"],
            &fit["uniform"]["fit"]["device_s"],
            &fit["cache_s"],
            &fit["discovery_and_inspection_s"],
        ]
        .into_iter()
        .enumerate()
        {
            timings[i] += v.as_f64().unwrap() / 3.;
        }
        report["discovery"][seed] = json!({"positive":d["positive"],"graph":d["graph"],"renamed":d["renaming_equivariant"],"scrambled":d["shuffled_counts"]});
        report["training"][seed] = fit.clone();
        report["parity"][seed] = bench["parity"].clone();
        for arm in eval::ARMS {
            let fp = if arm == "parent" {
                &fit["parent"]
            } else {
                assert_eq!(fit[arm]["fit"]["steps"], 320);
                if arm != "cpu" {
                    assert_eq!(fit[arm]["fit"]["backend"], bench["device"]);
                }
                &fit[arm]["model"]
            };
            let p: Value = read(&src.join(format!("{arm}.policy.json")))?;
            assert_eq!(p["model"], *fp);
            assert_eq!(p["links"], d["graph"]);
            for part in eval::PARTS.into_iter().chain(["chains"]) {
                let v: Value = read(&dst.join(format!("{arm}-{part}.json")))?;
                assert_eq!(v["model"], *fp);
                let rows = v["records"].as_array().unwrap();
                let counts = &v["counts"];
                let all = if part == "chains" { counts } else { &counts[4] };
                assert_eq!(all["n"], rows.len());
                let mut first = 0;
                let mut last = 0;
                for row in rows {
                    if part == "chains" {
                        first += usize::from(row["raw"][1] == row["truth"][1]);
                        last += usize::from(row["verified"][1] == row["truth"][1]);
                    } else {
                        let a = &row["attempt"];
                        first += usize::from(a["first"] == row["item"]["answer"]);
                        last += usize::from(a["last"] == row["item"]["answer"]);
                        if a["last"] != a["first"] {
                            assert_eq!(a["proposed"], a["last"]);
                            assert_eq!(a["before"]["conflict"], true);
                        }
                    }
                }
                assert_eq!(all["first"], first);
                assert_eq!(all["last"], last);
                accumulate(summary.entry(format!("{arm}/{part}")).or_default(), all)?;
                report["per_seed"][seed][arm][part] = all.clone();
            }
        }
        for (key, v) in guard.as_object().unwrap() {
            if key == "model" {
                continue;
            }
            if !matches!(key.as_str(), "right" | "extension") {
                let base = &report["per_seed"][seed]["located"][key];
                assert_eq!(v["counts"]["raw"], base["first"]);
                assert_eq!(v["counts"]["normal"], base["last"]);
            }
            accumulate(
                summary.entry(format!("strict/{key}")).or_default(),
                &v["counts"],
            )?;
        }
        for retain in [true, false] {
            let name = if retain { "trace" } else { "integer" };
            let mut c = Counts::new();
            for r in audit["records"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|r| r["retain_trace"] == retain)
            {
                if r["damage"].is_null() {
                    report["clean_controls"][seed][name] = r.clone();
                    continue;
                }
                *c.entry("n".into()).or_default() += 1;
                *c.entry("matched".into()).or_default() +=
                    u64::from(r["damage"] == r["repair"]["row"]);
                for k in ["lost", "recovered", "harmed", "baseline", "damaged", "post"] {
                    *c.entry(k.into()).or_default() += r[k].as_u64().unwrap();
                }
            }
            assert_eq!(c["n"], 32);
            for (k, v) in c {
                *summary
                    .entry(format!("diagnosis/{name}"))
                    .or_default()
                    .entry(k)
                    .or_default() += v;
            }
        }
    }
    for (name, c) in summary {
        let (arm, part) = name.split_once('/').unwrap();
        report["totals"][arm][part] = json!(c);
    }
    let [cpu, metal, device, cache, common] = timings;
    report["seconds"] = json!({"cpu":cpu,"metal":metal,"device":device,"cache":cache,"discovery_inspect":common,"fit_speedup":cpu/metal,"combined_ratio":(cpu+cache+common)/(metal+cache+common)});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
