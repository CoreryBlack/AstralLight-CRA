use cra_ucb::*;
use serde_json::Value;
use std::{env, fs};
fn main() -> R<()> {
    let a: Vec<_> = env::args().collect();
    let mut n = 0;
    let mut max = 0;
    for p in fs::read_dir(&a[1])? {
        let file = p?.file_name();
        let read = |d: &str| {
            serde_json::from_slice::<Vec<Value>>(
                &fs::read(std::path::Path::new(d).join(&file)).unwrap(),
            )
            .unwrap()
        };
        let l = read(&a[1]);
        let r = read(&a[2]);
        assert_eq!(l.len(), r.len());
        for (x, y) in l.iter().zip(r) {
            for k in ["stage", "step", "task", "sha"] {
                assert_eq!(x[k], y[k]);
            }
            for i in 0..24 {
                let p = &x["preds"][i];
                let q = &y["preds"][i];
                for j in 0..3 {
                    assert_eq!(p[j], q[j]);
                }
                max = max.max(q[3].as_u64().unwrap());
                n += 1;
            }
        }
    }
    assert!(max <= config().inference);
    println!("{n} predictions, routes and bypass outputs identical. Maximum instructions {max}");
    Ok(())
}
