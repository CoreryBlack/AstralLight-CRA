use cra_general::rng::SplitMix64;
use cra_ucb::*;
use std::fs;
fn shuffle<T>(r: &mut SplitMix64, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        v.swap(i, r.next_u64() as usize % (i + 1))
    }
}
fn main() -> R<()> {
    fs::create_dir("data")?;
    for (split, k) in [("val", config().val), ("test", config().test)] {
        let mut r = SplitMix64::new(k + 300000);
        let mut kinds = [0, 1, 2];
        shuffle(&mut r, &mut kinds);
        for (s, kind) in config().seeds.into_iter().zip(kinds) {
            let side = r.next_u64() as usize % 2;
            let rad = 6 + (r.next_u64() % 3) as i32;
            let rad = rad.abs().max(5);
            let mut set = std::collections::BTreeSet::new();
            let mut cases = vec![];
            for (j, tag) in ["easy", "expand", "transfer"].iter().enumerate() {
                let mut rows = vec![];
                while rows.len() < 37 {
                    let mut sample = || {
                        if rows.len() < 19 {
                            (r.next_u64() % (2 * rad + 1) as u64) as i32 - rad
                        } else {
                            (rad + 1 + (r.next_u64() % 9) as i32)
                                * if r.next_u64() % 2 == 0 { 1 } else { -1 }
                        }
                    };
                    let (x, z) = (sample(), sample());
                    if !set.insert((x, z)) {
                        continue;
                    }
                    let (x, z) = (x as f64, z as f64);
                    let v = match kind {
                        0 => x + z,
                        1 => x - z,
                        _ => x * z,
                    };
                    let f = if kind == 2 { v * v } else { v.powi(4) };
                    let y = match j {
                        0 => v,
                        1 => f,
                        _ => f * [x, z][side],
                    };
                    rows.push([x, z, y]);
                }
                let tests = rows.split_off(13);
                cases.push(Case {
                    tag: tag.to_string(),
                    task: Task {
                        code: if j == 2 { 6 } else { 5 },
                        dim: 2,
                        inputs: rows,
                        tests,
                    },
                    channels: vec![if j == 2 { 6 } else { 5 }; 13],
                    family: kind,
                    side,
                });
            }
            let mut xs: Vec<_> = (-12..=12).filter(|&x| x != 0).collect();
            shuffle(&mut r, &mut xs);
            let mut order: Vec<_> = (0..13).collect();
            shuffle(&mut r, &mut order[8..]);
            for (tag, reveal, h) in [("hidden", false, 0), ("left", true, 0), ("right", true, 1)] {
                let mut channels = vec![];
                let mut rows = vec![];
                for &i in &order {
                    let x = xs[i] as f64;
                    let z = if i == 12 || (reveal && i == 11) {
                        -x
                    } else {
                        x
                    };
                    channels.push(if i == 12 { 6 } else { 5 });
                    rows.push([x, z, if i == 12 { 3. * x + 1. } else { [x, z][h] }]);
                }
                let tests = (0..24)
                    .map(|i| {
                        let x = (i + 15) as f64 * (if i % 2 == 0 { 1. } else { -1. });
                        let z = if i < 12 { x } else { -x };
                        [x, z, [x, z][h]]
                    })
                    .collect();
                cases.push(Case {
                    tag: tag.to_string(),
                    task: Task {
                        code: 5,
                        dim: 2,
                        inputs: rows,
                        tests,
                    },
                    channels,
                    family: h,
                    side: 0,
                });
            }
            put(
                format!("data/{split}-{s}.json"),
                &serde_json::to_vec(&cases)?,
            );
        }
    }
    Ok(())
}
