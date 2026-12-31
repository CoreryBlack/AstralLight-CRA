use cra_ucb::*;
use serde_json::Value;
use std::{fmt::Write, fs};
fn main() -> R<()> {
    let read = |p: &str| serde_json::from_slice::<Vec<Value>>(&fs::read(p).unwrap()).unwrap();
    let key = read("data/key.json");
    let old = read("../round1/data/oracle.json");
    let mut table = String::from("split,seed,family,index,x,z,y\n");
    for split in ["val", "test"] {
        for s in config().seeds {
            let k = key.iter().find(|k| k[0] == split && k[1] == s).unwrap();
            for (j, t) in tasks(s, split).iter().enumerate() {
                let mut seen = std::collections::BTreeSet::new();
                for (i, &[x, z, y]) in t.inputs.iter().chain(&t.tests).enumerate() {
                    assert!(seen.insert((x as i64, z as i64)));
                    let truth = if j < 3 {
                        let h = old
                            .iter()
                            .find(|h| h[0] == split && h[1] == s && h[2] == j + 1)
                            .unwrap();
                        h[6].as_array()
                            .unwrap()
                            .iter()
                            .enumerate()
                            .map(|(i, c)| {
                                c.as_f64().unwrap() * (x * h[4].as_f64().unwrap()).powi(i as i32)
                            })
                            .sum::<f64>()
                    } else {
                        let a = k[2].as_f64().unwrap();
                        let b = k[3].as_f64().unwrap();
                        let v = |i: usize| if k[i] == 0 { x } else { z };
                        let f = (a * (x + z).powi(2) - a * (x - z).powi(2)) / 4. + b * v(4);
                        if j == 3 { f } else { f * v(5) }
                    };
                    assert_eq!(truth, y);
                    writeln!(table, "{split},{s},{},{i},{x},{z},{truth}", j + 1)?;
                }
            }
        }
    }
    put(std::env::args().nth(1).unwrap(), table.as_bytes());
    Ok(())
}
