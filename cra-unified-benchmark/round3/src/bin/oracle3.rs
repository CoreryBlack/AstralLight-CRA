use cra_ucb::*;
use std::{collections::BTreeSet, env, fmt::Write};
fn main() -> R<()> {
    let mut txt = String::from("split,seed,case,i,channel,x,z,y,hx,hz\n");
    for split in ["test", "val"] {
        for s in config().seeds {
            let sets = cases(split, s);
            let mut seen = BTreeSet::new();
            for (j, k) in sets.iter().enumerate() {
                assert_eq!(k.task.tests.len(), 24);
                assert_eq!(k.task.inputs.len(), 13);
                for (i, &[x, z, y]) in k.task.inputs.iter().chain(&k.task.tests).enumerate() {
                    let c = k.channels.get(i).copied().unwrap_or(k.task.code);
                    let a = x as i64;
                    let b = z as i64;
                    let truth = if j <= 2 {
                        assert!(seen.insert((a, b)));
                        let v = match k.family {
                            0 => a + b,
                            1 => a - b,
                            _ => a * b,
                        };
                        let square = if k.family == 2 { v } else { v * v };
                        if j == 0 {
                            v
                        } else {
                            square * square * if j == 2 { [a, b][k.side] } else { 1 }
                        }
                    } else if c == 6 {
                        3 * a + 1
                    } else if j == 5 {
                        b
                    } else {
                        a
                    };
                    assert_eq!(y, truth as f64);
                    writeln!(txt, "{split},{s},{j},{i},{c},{x},{z},{truth},{a},{b}")?;
                }
            }
            for i in 0..13 {
                let a = sets[4].task.inputs[i];
                let b = sets[5].task.inputs[i];
                assert_eq!(a[..2], b[..2]);
                if i < 8 {
                    assert_eq!(a, b);
                    assert_eq!(a, sets[3].task.inputs[i])
                }
            }
        }
    }
    put(env::args().nth(1).unwrap(), txt.as_bytes());
    Ok(())
}
