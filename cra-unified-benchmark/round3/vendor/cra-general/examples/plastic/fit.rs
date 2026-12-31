use super::{arena::*, *};
use cra_general::cognitive_reward::outcomes::Experience;
use sha2::{Digest, Sha256};
pub fn fit(out: &Path, seed: u64, n: usize, mode: WorkingMode) -> R<()> {
    let mut t = Trainer::load_checkpoint(inherited(seed))?;

    let initial = t.step_count();
    let w = Bench::new(seed);
    let mut rng = SplitMix64::new(seed + 0xb951_0000);
    let mut store = Experience::default();
    let mut hash = Sha256::new();
    for _ in 0..360000 {
        let s = Scene::lesson(&mut rng, "regret");
        let x = s.view();
        let a = ACT[pick(&mut rng, 6)];
        let b = ACT[pick(&mut rng, 6)];
        let (signal, reading, done, fee) = match w.apply(a, s.target) {
            ResultOf::End(y) => (y, None, y, false),
            ResultOf::Reading(y) => {
                let second = w.apply(b, s.target);
                (
                    y == 28,
                    Some(y),
                    matches!(second, ResultOf::End(true)),
                    matches!(second, ResultOf::Reading(_)),
                )
            }
        };
        hash.update(x.iter().map(|&i| i as u8).collect::<Vec<_>>());
        hash.update([
            a as u8,
            b as u8,
            signal as u8,
            reading.is_some() as u8,
            done as u8,
            fee as u8,
        ]);
        let v = x;
        let next = reading.map(|y| {
            let mut next = v.clone();
            next.extend([CUE, a, y]);
            next
        });
        let reward = if done { 5. } else { 0. };
        store.record(
            &v,
            a,
            if next.is_some() { -1. } else { reward },
            next.as_deref(),
        )?;
        if let Some(x) = &next {
            // A second measurement times out. Distinguish it from rejection.

            store.record(x, b, if fee { -1. } else { reward }, None)?;
        }
    }
    let mut sets = [vec![], vec![]];
    for c in store.replay()? {
        sets[usize::from(c.input.len() > 9)].push(c);
    }
    let pool = Pool::new(&read("history")?)?;
    let mut count = [0; 3];
    let mut r = SplitMix64::new(seed + 0xb9520000);
    let mut log = Vec::new();
    let mut losses = [0.; 3];
    for i in 0..n {
        let lr = 0.000085 * (1. - 0.95 * (i as f64 / n as f64).powi(2));
        let task = pick(&mut r, 3);
        count[task] += 1;
        let loss = match task {
            0 => pool.update_with_mode(&mut t, &mut r, lr, mode)?.loss,
            1 => {
                let (world, b, y) = earlier::train(r.next_u64(), 30, true)?;
                t.train_events(&world.support, &b, &y, mode, lr)?.loss
            }
            _ => {
                let src = &sets[pick(&mut r, 2)];
                let mut xs = vec![];
                let mut ys = vec![];
                for _ in 0..32 {
                    let c = &src[pick(&mut r, src.len())];
                    // Sample from measured action values. Missing outcomes have no mass.
                    let weights = ACT.map(|a| c.regret(a).map_or(0., |d| (-d / 0.68).exp()));
                    let mut u = r.unit() * weights.iter().sum::<f64>();
                    let j = weights
                        .iter()
                        .position(|p| {
                            u -= p;
                            u < 0.
                        })
                        .unwrap();
                    xs.push(c.input.clone());
                    ys.push(ACT[j] as i64);
                }
                let loss = t
                    .train_events(&[], &stream(t.model(), &xs)?, &ys, mode, lr)?
                    .loss;
                loss
            }
        };
        losses[task] += loss;
        if (i + 1) % 400 == 0 || i + 1 == n {
            log.push(json!([i + 1, count, losses]));
            eprintln!("{seed} {mode:?} {}/{} {count:?}", i + 1, n);
        }
    }
    assert_eq!(initial + n as u64, t.step_count());
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("fit-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"initial":initial,"parameters":weights(&t),"trials":360000,"hash":format!("{:x}",hash.finalize()),"mode":format!("{mode:?}"),"log":log,"states":sets.each_ref().map(Vec::len)}),
    )
}
