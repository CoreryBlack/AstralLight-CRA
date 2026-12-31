//! Offline paired audit only. Reconstruct changes of the actual linear
//! operator in channel coordinates, not just distances in coefficient space.
use super::{arena::*, *};
use cra_general::core::evolution::ReadMode;
fn operator(m: &GeneralCraLm, dz: &[f64]) -> (f64, f64) {
    let d = dz.len();
    let get = |name| m.weights().tensor(name).unwrap().data();
    let o = get("core.stream_output.weight");
    let a = get("core.address.weight");
    let mut energy = 0.;
    let mut fourth = 0.;
    for i in 0..d {
        for j in 0..d {
            let x = (0..d)
                .map(|k| o[i * d + k] * dz[k] * a[k * d + j])
                .sum::<f64>()
                / d as f64;
            energy += x * x;
            fourth += x.powi(4);
        }
    }
    (
        energy.sqrt(),
        if fourth == 0. {
            0.
        } else {
            energy * energy / fourth
        },
    )
}
pub fn audit(src: &Path, out: &Path, seed: u64, mode: WorkingMode) -> R<()> {
    let trainer = Trainer::load_checkpoint(src.join(format!("grown-{seed}.ckpt")))?;
    let m = trainer.model();
    let bench = Bench::new(seed);
    let mut records = vec![];
    // All observable conflicts with hidden feedback. Force each available
    // measurement; score both possible targets from identical prefixes.
    let mut scenes = vec![];
    for form in [[0, 1], [1, 0]] {
        for left in 0..3 {
            for right in 0..3 {
                if left == right {
                    continue;
                }
                for peer in 0..3 {
                    for k in 3..6 {
                        for target in [left, right] {
                            let s = Scene {
                                left,
                                right,
                                peer,
                                form,
                                target,
                                visible: false,
                            };
                            let a = bench.motor(k);
                            let ResultOf::Reading(y) = bench.apply(a, target) else {
                                unreachable!()
                            };
                            scenes.push((s, a, y));
                        }
                    }
                }
            }
        }
    }
    for rows in scenes.chunks(48) {
        let xs = rows
            .iter()
            .map(|(s, a, y)| {
                let mut x = s.view();
                x.extend([CUE, *a, *y]);
                x
            })
            .collect::<Vec<_>>();
        let input = stream(m, &xs)?;
        let f = m.forward_events(&input, ReadMode::Full, mode)?;
        let frozen = m.forward_events(
            &input,
            ReadMode::Full,
            if mode == WorkingMode::LocalPlastic {
                WorkingMode::HoldLocal(11)
            } else {
                WorkingMode::HoldPlastic(11)
            },
        )?;
        assert_eq!(
            f.state(11).unwrap().data(),
            frozen.state(11).unwrap().data()
        );
        for (i, &(s, a, y)) in rows.iter().enumerate() {
            let d = m.config().width;
            let diff = |t| {
                (i * d..(i + 1) * d)
                    .map(|j| f.trace(t).unwrap().data()[j] - f.trace(t - 1).unwrap().data()[j])
                    .collect::<Vec<_>>()
            };
            let (norm, span) = operator(m, &diff(11));
            let decide = |z: &[f64]| {
                let row = &z[i * m.config().vocab_size..];
                ACT.into_iter()
                    .max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]))
                    .unwrap()
            };
            let ok = |z| matches!(bench.apply(decide(z), s.target), ResultOf::End(true));
            let k = bench.effect(a) - 3;
            records.push(
                json!({"scene":s,"a":a,"signal":y,"distinguishes":k==s.left||k==s.right,
            "norm":norm,"span":span,"ok":ok(f.logits().data()),"held":ok(frozen.logits().data())}),
            );
        }
    }
    save(&out.join(format!("scope-{seed}.json")), &json!(records))
}
