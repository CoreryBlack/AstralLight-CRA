//! Inspect prior *results*. Never loads a model, touches an optimizer or invokes a script.
//! Kept in a separate executable so the acquisition learner needs no access to old runs.
use std::{collections::BTreeMap, env, fs, path::Path};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const V3: &str = "experiments/verification/cra-math-pretrain-v3";
const V4: &str = "experiments/runs/cra-math-training-v1/math-span-c0-s11-20261226-analysis";
const REPORT: &str = "experiments/verification/cra-math-acquisition-v1/prior-evidence.json";
const RECEIPT: &str = "39f4aeec4f408ad273ce102bc5690d0f57300d4e7389aa848d9ec0c4af4e5835";
// Sorted pilot labels, each followed by LF and the 32 raw digest bytes of the original JSON.
const ARCHIVE: &str = "7c8ca50411e2ee5def9fefb5491906f488bfc93bb5e33990d0bf443bdc1aeba1";
const LABELS: [&str; 27] = [
    "addA", "addB", "addC", "addD", "addE", "addF", "addG", "lengthA", "lengthB", "mixA", "mixB",
    "mixC", "mixD", "mixE", "mixF", "mulA", "mulB", "numA", "numB", "numC", "numD", "readA",
    "readB", "restoreB", "restoreC", "restoreL", "spellA",
];

fn select(item: &Value, keys: &[&str]) -> Result<Value> {
    let mut out = json!({});
    for k in keys {
        out[k] = item.get(k).with_context(|| format!("missing {k}"))?.clone();
    }
    Ok(out)
}

fn terminal(records: &Value) -> Result<&Value> {
    records
        .as_array()
        .and_then(|a| a.last())
        .context("empty observation list")
}

fn release(root: &Path) -> Result<Value> {
    let bytes = fs::read(root.join(V3).join("receipt.json"))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == RECEIPT,
        "unexpected V3 release"
    );
    let receipt: Value = serde_json::from_slice(&bytes)?;
    let read = |file: &str| -> Result<Value> {
        let data = fs::read(root.join(V3).join(file))?;
        ensure!(
            format!("{:x}", Sha256::digest(&data)) == receipt["files"][file],
            "V3 file changed: {file}"
        );
        if file == "progress.html" {
            let (_, tail) = std::str::from_utf8(&data)?
                .split_once(r#"<script type="application/json" id="record">"#)
                .context("missing chart record")?;
            let (record, _) = tail
                .split_once("</script>")
                .context("incomplete chart record")?;
            return Ok(serde_json::from_str(record)?);
        }
        Ok(serde_json::from_slice(&data)?)
    };
    let t = read("training.json")?;
    let weights = &t["checkpoint"]["weights"];
    let c = read("comparison.json")?;
    let dev = read("development.json")?;
    let aux = read("auxiliary.json")?;
    let chart = read("progress.html")?;
    ensure!(
        chart["step"] == t["step"] && chart["final"] == true && chart["samples"].is_array(),
        "missing V3 samples"
    );
    let end = terminal(&aux)?;
    ensure!(
        t["step"] == 62298
            && receipt["complete"] == true
            && t["run"] == receipt["run"]
            && end["step"] == t["step"]
            && weights == &end["weights"],
        "inconsistent checkpoint"
    );
    let mut progress = Vec::new();
    for r in dev.as_array().context("missing development data")? {
        if r["suite"] == "paired" {
            progress.push(json!({"step":r["step"],"weights":r["weights"],"greedy":r["greedy"]}));
        }
    }
    ensure!(
        progress.last().context("no paired data")?["weights"] == *weights,
        "wrong paired endpoint"
    );
    let mut last = json!({});
    for label in ["first", "factor_sweep", "second", "after_product"] {
        let case = terminal(&c[label])?;
        ensure!(case["weights"] == *weights, "wrong V3 weights for {label}");
        last[label] = case.clone();
    }
    let mut lengths = json!({});
    for key in ["order", "depth3", "depth4"] {
        let case = &terminal(&c["longer"])?[key];
        ensure!(case["weights"] == *weights, "wrong V3 weights for {key}");
        lengths[key] = case["scores"].clone();
    }
    Ok(json!({
        "source":V3, "receipt_sha256":RECEIPT,"run":t["run"],"checkpoint":t["checkpoint"],
        "paired":progress,"copy":end["copy"],"illustrations":chart["samples"],
        "v2_to_v3":{"paired":c["primary"]["all"],"two":c["paired_changes"]["correct"],"product":c["product_changes"]},
        "first_products":last["first"]["products"], "factor_grid":last["factor_sweep"]["expressions"],
        "two":select(&last["second"], &["groups","by_product_position","first_mismatch","redirect_both","all_four"])?,
        "after_product":last["after_product"]["scores"],"longer":lengths,
    }))
}

fn compare_pair(a: &Value, b: &Value, field: &str) -> Result<()> {
    let stable = |v: &Value| -> Result<Value> {
        let mut common = v.clone();
        let map = common.as_object_mut().context("invalid trial")?;
        for k in ["weights", "state", "logs"] {
            map.remove(k);
        }
        let p = map
            .get_mut("params")
            .and_then(Value::as_object_mut)
            .context("missing params")?;
        p.remove("label");
        let setting = p.remove(field).context("missing treatment")?;
        // The joint trials also persist the expanded objective configuration.
        if field == "code" {
            for name in ["passed", "context"] {
                if let Some(cfg) = map.get_mut(name) {
                    ensure!(
                        cfg.as_object_mut()
                            .context("expected objective")?
                            .remove(field)
                            .as_ref()
                            == Some(&setting),
                        "inconsistent expanded objective"
                    );
                }
            }
        }
        Ok(common)
    };
    ensure!(
        stable(a)? == stable(b)? && a["params"][field] != b["params"][field],
        "unmatched {field} control"
    );
    Ok(())
}

fn check_parent(trial: &Value, source: &Value) -> Result<()> {
    let end = terminal(&source["logs"])?;
    let start = &trial["logs"][0];
    ensure!(
        trial["start"] == source["weights"]
            && trial["source"] == trial["params"]["parent"]
            && start["scores"] == end["scores"],
        "different pilot parent"
    );
    for (k, v) in end["full"]
        .as_object()
        .context("invalid original short cases")?
    {
        ensure!(
            &start["full"][k] == v,
            "first two levels differ at restore: {k}"
        );
    }
    Ok(())
}

fn pilots(root: &Path, weights: &Value) -> Result<Value> {
    let mut hash = Sha256::new();
    let mut raw: BTreeMap<&str, Value> = BTreeMap::new();
    let mut cases = json!({});
    for name in LABELS {
        let path = format!("{V4}/{name}.json");
        let bytes = fs::read(root.join(&path))
            .with_context(|| format!("need historical pilot file {path}"))?;
        let digest = Sha256::digest(&bytes);
        hash.update(name);
        hash.update(b"\n");
        hash.update(digest);
        let t: Value = serde_json::from_slice(&bytes)?;
        let p = &t["params"];
        let observations = t["logs"].as_array().context("no observations")?;
        let first = observations.first().context("empty pilot log")?;
        let end = terminal(&t["logs"])?;
        ensure!(
            p["label"] == name
                && p["run"] == "math-span-c0-s11-20261226"
                && first["step"] == 0
                && end["step"] == p["steps"]
                && t["weights"] != t["start"],
            "bad metadata for {name}"
        );
        if name.starts_with("restore") {
            let parent = p["parent"].as_str().context("missing parent")?;
            check_parent(&t, raw.get(parent).context("unknown parent")?)?;
        } else {
            ensure!(&t["start"] == weights, "initial weights differ for {name}");
        }
        // Check just the recorded source pins. No training artifacts are deserialized.
        for (file, value) in t["code"].as_object().context("missing program pins")? {
            ensure!(
                Path::new(file).file_name().and_then(|f| f.to_str()) == Some(file)
                    && file.ends_with(".py"),
                "bad pin"
            );
            let data = fs::read(root.join("research/cra-math-pretrain-v4").join(file))?;
            ensure!(
                value == &format!("{:x}", Sha256::digest(&data)),
                "source drift for {name}: {file}"
            );
        }
        let mode = if name == "spellA" {
            "greedy_first_line"
        } else {
            "correct_prefix_argmax"
        };
        cases[name] = json!({"source":path,"sha256":format!("{digest:x}"),"mode":mode,
            "params":p,"start":t["start"],"weights":t["weights"],
            "initial":first,"terminal":end});
        raw.insert(name, t);
    }
    ensure!(
        format!("{:x}", hash.finalize()) == ARCHIVE,
        "V4 pilot archive differs"
    );
    let controls = [
        ("addC", "addG", "segment"),
        ("readA", "readB", "mode"),
        ("numB", "numC", "code"),
        ("mixB", "mixC", "code"),
        ("mixE", "mixF", "segment"),
        ("restoreB", "restoreL", "scale"),
    ];
    for (a, b, k) in controls {
        compare_pair(&raw[a], &raw[b], k).with_context(|| format!("{a} vs {b}"))?;
    }
    Ok(json!({"scope":"train_only","archive_sha256":ARCHIVE,"controls":controls,"trials":cases}))
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.is_empty() || args == ["--check"] || args == ["--emit"],
        "usage: cra-prior-evidence [--check|--emit]"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let released = release(&root)?;
    let pilots = pilots(&root, &released["checkpoint"]["weights"])?;
    let report = json!({"schema":"cra-math-acquisition-prior-v1","v3":released,"v4":pilots});
    if args == ["--emit"] {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let previous: Value = serde_json::from_slice(&fs::read(root.join(REPORT))?)?;
        ensure!(
            report == previous,
            "prior-evidence.json differs from the recorded results"
        );
        println!(
            "OK: V3 release, {} completed V4 pilots, six controls. No training or inference.",
            LABELS.len()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_reject_a_changed_panel_or_second_setting() {
        let a = json!({"params":{"label":"a","mode":"a","rate":1},"data":"same"});
        let mut b = json!({"params":{"label":"b","mode":"b","rate":1},"data":"same"});
        assert!(compare_pair(&a, &b, "mode").is_ok());
        b["data"] = json!("other");
        assert!(compare_pair(&a, &b, "mode").is_err());
        b["data"] = json!("same");
        b["params"]["rate"] = json!(2);
        assert!(compare_pair(&a, &b, "mode").is_err());
    }

    #[test]
    fn recovery_must_reproduce_short_observations() {
        let source = json!({"weights":"w","logs":[{"full":{"1solution":7},"scores":{"short":2}}]});
        let mut t = json!({"params":{"parent":"p"},"source":"p","start":"w",
            "logs":[{"full":{"1solution":7,"3solution":4},"scores":{"short":2}}]});
        assert!(check_parent(&t, &source).is_ok());
        t["logs"][0]["full"]["1solution"] = json!(6);
        assert!(check_parent(&t, &source).is_err());
    }
}
