use cra_general::rng::SplitMix64;
use cra_ucb::*;
fn main() -> R<()> {
    fs::create_dir("data")?;
    let mut key = vec![];
    for (split, master) in [("val", config().val), ("test", config().test)] {
        let mut rng = SplitMix64::new(master + 200000);
        for s in config().seeds {
            let mut tasks = vec![];
            for t in 1..=3 {
                let ep: Vec<Episode> = serde_json::from_slice(&fs::read(format!(
                    "../round1/data/{s}-{t}-{split}.json"
                ))?)?;
                let map = |v: &Vec<[f64; 2]>| v.iter().map(|&[x, y]| [x, 0., y]).collect();
                tasks.push(Task {
                    code: ep[0].code,
                    dim: 1,
                    inputs: map(&ep[0].inputs),
                    tests: map(&ep[0].tests),
                });
            }
            let sign = |r: &mut SplitMix64| if r.next_u64() % 2 == 0 { 1 } else { -1 };
            let (a, b, i, j, k) = (
                sign(&mut rng),
                sign(&mut rng),
                rng.next_u64() as usize % 2,
                rng.next_u64() as usize % 2,
                rng.next_u64() as usize % 2,
            );
            let r = 9 + (rng.next_u64() % 4) as i64;
            key.push(serde_json::json!([split, s, a, b, i, j, k, r]));
            let mut seen = std::collections::BTreeSet::new();
            for t in 0..2 {
                let mut rows = vec![];
                while rows.len() < 37 {
                    let outer = rows.len() >= 19;
                    let mut sample = || {
                        if outer {
                            sign(&mut rng) * (r + 1 + (rng.next_u64() % 30) as i64)
                        } else {
                            (rng.next_u64() % (2 * r + 1) as u64) as i64 - r
                        }
                    };
                    let v = [sample(), sample()];
                    if !seen.insert(v) {
                        continue;
                    }
                    let f = a * v[0] * v[1] + b * v[i];
                    let y = if t == 0 { f } else { f * v[j] };
                    rows.push([v[0] as f64, v[1] as f64, y as f64]);
                }
                let tests = rows.split_off(13);
                tasks.push(Task {
                    code: 3 + (t ^ k),
                    dim: 2,
                    inputs: rows,
                    tests,
                });
            }
            put(
                format!("data/{s}-{split}.json"),
                &serde_json::to_vec(&tasks)?,
            );
        }
    }
    put("data/key.json", &serde_json::to_vec(&key)?);
    Ok(())
}
use std::fs;
