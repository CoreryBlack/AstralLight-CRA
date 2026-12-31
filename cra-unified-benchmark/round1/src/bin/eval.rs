//! A separate process reads checkpoints only. No learning here.
use cra_ucb::{models::Model, *};
use serde_json::{Value, json};
use std::{env, fs, time::Instant};
fn main() -> R<()> {
    let args: Vec<_> = env::args().collect();
    let path = &args[1];
    let out = &args[2];
    fs::create_dir(out)?;
    let cfg = config();
    for &s in &cfg.seeds {
        for t in 1..=3 {
            for split in ["val", "test"] {
                let ep = &load(s, t, split)[0];
                for a in ARMS.chars() {
                    let root = format!("{path}/{s}-{t}-{a}");
                    let train: Value =
                        serde_json::from_slice(&fs::read(format!("{root}/train.json"))?)?;
                    let learn: Vec<Value> =
                        serde_json::from_slice(&fs::read(format!("{root}/{split}.json"))?)?;
                    let mut curves = vec![];
                    for i in 0..=13 {
                        let snap = if i == 0 {
                            &train["prepared"]
                        } else {
                            &learn[i - 1]["snapshot"]
                        };
                        let b = fs::read(format!("{root}/{}", snap["file"].as_str().unwrap()))?;
                        assert_eq!(hash(&b), snap["sha"]);
                        let mut m = Model::restore(&b)?;
                        let mut rows = vec![];
                        for &[x, y] in &ep.tests {
                            let clock = Instant::now();
                            let before = meter();
                            let (p, route) = m.predict(x);
                            let after = meter();
                            let instructions = after[0] - before[0];
                            assert!(p.is_finite());
                            rows.push(json!({"x":x,"y":y,"p":p,"route":route,"inst":instructions,"cycles":after[1]-before[1],"energy":after[3].saturating_sub(before[3]),"ns":clock.elapsed().as_nanos() as u64,"peak":after[2]}));
                        }
                        assert_eq!(
                            m.save(),
                            b,
                            "non-canonical or mutating inference {root} {split} {i}"
                        );
                        curves.push(json!({"sha":snap["sha"],"rows":rows}));
                    }
                    put(
                        format!("{out}/{s}-{t}-{a}-{split}.json"),
                        &serde_json::to_vec(&curves)?,
                    );
                }
            }
        }
    }
    Ok(())
}
