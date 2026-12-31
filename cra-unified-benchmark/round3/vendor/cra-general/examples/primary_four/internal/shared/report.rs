//! Recompute the aggregate from read-only per-example evaluations.
use super::*;
use serde_json::Value;
use std::collections::BTreeMap;
const ARM: [&str; 8] = [
    "guided",
    "indirect",
    "solo",
    "live",
    "near",
    "continued",
    "gate",
    "shuffled",
];
const SEEDS: [&str; 3] = ["11", "23", "37"];
fn read(p: &Path) -> Fallible<Value> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
fn log(p: &Path) -> Fallible<Vec<Value>> {
    Ok(fs::read_to_string(p)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?)
}

pub(super) fn summarize(root: &Path) -> Fallible<()> {
    let mut report = json!({"seeds":SEEDS,"order":["+","-","×","÷","all"]});
    let mut expected = BTreeMap::new();
    for s in SEEDS {
        let path = root.join(s);
        let a = log(&path.join("training.jsonl"))?;
        assert_eq!(a.len(), 61);
        for (i, r) in a.iter().enumerate().skip(1) {
            assert_eq!(r["step"], 2250 + 15 * i);
            assert_eq!(r["calls"], if i <= 40 { 236 } else { 0 });
            assert_eq!(r["teacher_weight"], guidance(i as u64));
        }
        for arm in ["guided", "indirect", "solo"] {
            expected.insert((s, arm), a[60][arm].clone());
        }
        for (arm, parent) in [
            ("live", "guided"),
            ("near", "guided"),
            ("continued", "live"),
        ] {
            let b = log(&path.join(format!("{arm}-training.jsonl")))?;
            assert_eq!(b[0]["parent"], expected[&(s, parent)]);
            assert_eq!(b.iter().filter(|r| r["step"] == 150).count(), 4);
            expected.insert((s, arm), b.last().unwrap()["final"].clone());
        }
        let c = log(&path.join("judges-training.jsonl"))?;
        assert_eq!(c[0]["changes"], c[1]["changes"]);
        assert_eq!(c[0]["positive"], c[1]["positive"]);
        for (j, arm) in ["gate", "shuffled"].into_iter().enumerate() {
            assert_eq!(c[j]["parent"], expected[&(s, "continued")]);
            expected.insert((s, arm), c[j]["checkpoint"].clone());
        }
        let credit = read(&path.join("credit.json"))?;
        assert_eq!(credit["checkpoint"], expected[&(s, "guided")]);
        let wrong = credit["train_mistakes"].as_array().unwrap();
        let reached = wrong
            .iter()
            .filter(|r| {
                r["gradients"].as_array().unwrap().iter().all(|g| {
                    let norms = g["read_l2"].as_array().unwrap();
                    norms.len() == 4
                        && norms.iter().all(|v| v.as_f64().unwrap() > 0.)
                        && g["slot_ids_l2"].as_f64().unwrap() > 0.
                })
            })
            .count();
        report["feedback"][s] = json!({"train_mistakes":wrong.len(),"nonzero_all_slots":reached,"teacher_calls":a[1..].iter().map(|r|r["calls"].as_u64().unwrap()).sum::<u64>(),"correct_hints":a[1..].iter().map(|r|r["exact_hints"].as_u64().unwrap()).sum::<u64>()});
    }
    for part in ["train", "dev", "test", "transfer", "fresh", "far", "sealed"] {
        let items = split(part)?;
        let mut shared = BTreeMap::new();
        for arm in ARM {
            let mut totals: [BTreeMap<String, u64>; 5] = Default::default();
            let mut final_hits = vec![0; items.len()];
            for s in SEEDS {
                let v = read(&root.join(s).join(format!("{arm}-{part}.json")))?;
                assert_eq!(v["checkpoint"], expected[&(s, arm)]);
                let records = v["records"].as_array().unwrap();
                assert_eq!(items.len(), records.len());
                let mut first = 0;
                let mut last = 0;
                for (j, (item, row)) in items.iter().zip(records).enumerate() {
                    assert_eq!(row["item"], json!(item));
                    let a = &row["attempt"];
                    if !a["rejected"].as_bool().unwrap() {
                        assert_eq!(a["first"], a["last"]);
                    }
                    first += usize::from(a["first"] == item.answer);
                    let hit = usize::from(a["last"] == item.answer);
                    last += hit;
                    final_hits[j] += hit;
                    if matches!(arm, "continued" | "gate" | "shuffled") {
                        let raw = json!([
                            a["prediction"],
                            a["first"],
                            a["change"],
                            row["gold_change"],
                            row["foil_change"]
                        ]);
                        assert_eq!(*shared.entry((s, j)).or_insert_with(|| raw.clone()), raw);
                    }
                }
                let all = &v["counts"][4];
                assert_eq!(all["first"], first);
                assert_eq!(all["last"], last);
                assert_eq!(all["n"], items.len());
                assert_eq!(
                    first as u64 + all["fixed"].as_u64().unwrap(),
                    last as u64 + all["harmed"].as_u64().unwrap()
                );
                report["results"][part][arm]["seeds"][s] = all.clone();
                if part == "train" && arm == "guided" {
                    assert_eq!(report["feedback"][s]["train_mistakes"], items.len() - first);
                }
                for (k, map) in totals.iter_mut().enumerate() {
                    for (key, v) in v["counts"][k].as_object().unwrap() {
                        *map.entry(key.clone()).or_default() += v.as_u64().unwrap();
                    }
                }
            }
            let aggregate = &totals[4];
            let balanced = (aggregate["accepted_gold"] + aggregate["rejected_foil"]) as f64
                / (2 * aggregate["n"]) as f64;
            let entry = &mut report["results"][part][arm];
            entry["balanced"] = json!(balanced);
            entry["all_seeds_final_correct"] =
                json!(final_hits.iter().filter(|&&n| n == 3).count());
            entry["counts"] = json!(totals);
        }
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
