use cra_general::rng::SplitMix64;
use cra_ucb::*;
use serde_json::json;
fn shuffle<T>(r: &mut SplitMix64, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        v.swap(i, r.next_u64() as usize % (i + 1))
    }
}
fn main() -> R<()> {
    std::fs::create_dir("data")?;
    let cfg = config();
    let mut key = vec![];
    let mut all = std::collections::BTreeSet::new();
    for (split, master, howmany) in [
        ("train", cfg.train, 3),
        ("val", cfg.val, 1),
        ("test", cfg.test, 1),
    ] {
        let mut master = SplitMix64::new(master);
        for &s in &cfg.seeds {
            let mut codes = [0, 1, 2];
            let mut perm = SplitMix64::new(s + 12842);
            shuffle(&mut perm, &mut codes);
            for t in 1..=3 {
                let mut tasks = vec![];
                for _ in 0..howmany {
                    let id = master.next_u64();
                    let mut rng = SplitMix64::new(id);
                    let sign = if rng.next_u64() % 2 == 0 { 1 } else { -1 };
                    let coeff = loop {
                        let c: Vec<_> = (0..=t).map(|_| (rng.next_u64() % 11) as i64 - 5).collect();
                        let decoded: Vec<_> = c
                            .iter()
                            .enumerate()
                            .map(|(j, z)| if j % 2 == 0 { *z } else { sign * z })
                            .collect();
                        if c[t] != 0 && all.insert(decoded) {
                            break c;
                        }
                    };
                    let radius = 9 + (rng.next_u64() % 4) as i64;
                    let mut pool: Vec<i64> = (-radius..=radius).collect();
                    shuffle(&mut rng, &mut pool);
                    let mut outer: Vec<_> =
                        (radius + 1..=radius + 30).flat_map(|x| [x, -x]).collect();
                    shuffle(&mut rng, &mut outer);
                    let row = |&x: &i64| {
                        [
                            (sign * x) as f64,
                            coeff.iter().rev().fold(0i64, |a, b| a * x + b) as f64,
                        ]
                    };
                    let inputs = pool[..13].iter().map(row).collect();
                    let tests = if split == "train" {
                        vec![]
                    } else {
                        pool[13..19].iter().chain(&outer[..18]).map(row).collect()
                    };
                    key.push(json!([split, s, t, id, sign, radius, coeff, codes[t - 1]]));
                    tasks.push(Episode {
                        split: split.into(),
                        instance: id,
                        family: t,
                        code: codes[t - 1],
                        inputs,
                        tests,
                    });
                }
                put(
                    format!("data/{s}-{t}-{split}.json"),
                    &serde_json::to_vec(&tasks)?,
                );
            }
        }
    }
    put("data/oracle.json", &serde_json::to_vec(&key)?);
    Ok(())
}
