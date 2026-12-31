use cra_ucb::*;
use serde_json::Value;
use std::{env, fs};
fn main() -> R<()> {
    let d = env::args().nth(1).unwrap();
    let mut n = 0;
    let mut peak = 0;
    for file in fs::read_dir("dev/pred")? {
        let f = file?.file_name();
        let read = |dir: &str| {
            serde_json::from_slice::<Vec<Value>>(
                &fs::read(std::path::Path::new(dir).join(&f)).unwrap(),
            )
            .unwrap()
        };
        let x = read("dev/pred");
        let y = read(&d);
        assert_eq!(x.len(), y.len());
        for (a, b) in x.iter().zip(y) {
            for k in ["case", "i", "old", "sha"] {
                assert_eq!(a[k], b[k])
            }
            for i in 0..24 {
                for k in 0..4 {
                    assert_eq!(a["v"][i][k], b["v"][i][k]);
                }
                peak = peak.max(b["v"][i][4].as_u64().unwrap());
                n += 1;
            }
        }
    }
    assert!(peak <= config().inference);
    println!(
        "{n} predictions, graph flags, abstentions and bypass outputs match. Peak {peak} instructions."
    );
    Ok(())
}
