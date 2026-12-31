pub fn fit(out: &Path, seed: u64, n: usize, mode: WorkingMode) -> R<()> {
    let mut t = Trainer::load_checkpoint(inherited(seed))?;
    let base = t.model().clone();
    let initial = t.step_count();
    let w = Bench::new(seed);
    let mut rng = SplitMix64::new(seed + 0x8831_0000);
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
    let mut guard = learn::Guard::new(&base)?;
    guard.keys.extend(learn::pairs(seed, Addressing::Repeated)?);
    let prev = train::recent(seed)?;
    let recent = Pool::new(&prev)?;
    let rel = archived(&base, &guard.old)?;
    let old = old_actions(&base, seed)?;
    let mut review = learner::Review::measure(&base, &guard.old)?.0;
    let mut r = SplitMix64::new(0x8832_0000 + seed);
    let mut log = vec![];
    for i in 0..n {
        let lr = 0.00012 * (1. - 0.94 * (i as f64 / n as f64).powi(2));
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
        match i % 8 {
            0 | 4 => {
                train::practice(&mut t, &guard.cells, &mut r, lr)?;
            }
            1 | 5 => {
                let b = (0..48)
                    .map(|_| guard.keys[pick(&mut r, guard.keys.len())])
                    .collect::<Vec<_>>();
                t.rehearse_cognition(&b, lr)?;
            }
            2 | 6 => {
                review.update(&mut t, &mut r, lr, i % 8 == 6)?;
            }
            3 => {
                recent.update(&mut t, &mut r, lr)?;
            }
            _ => {
                rel.update(&mut t, &mut r, lr)?;
            }
        }
        if i % 3 == 0 {
            let b = (0..40)
                .map(|_| &old[pick(&mut r, old.len())])
                .collect::<Vec<_>>();
            t.rehearse_attempts(&b, lr)?;
        } else if i % 3 == 1 {
            let k = 0xd4820000 + i as u64;
            if i % 2 == 0 {
                shorter(&mut t, k, lr)?
            } else {
                practice::memory(&mut t, k, lr)?
            }
        }
        if (i + 1) % 600 == 0 || i + 1 == n {
            let (a, b, c) = guard.mistakes(t.model())?;
            log.push(json!([
                i + 1,
                t.step_count(),
                loss,
                a.len(),
                b.len(),
                c.len()
            ]));
            eprintln!("{seed} {:?}", log.last());
            review = learner::Review::measure(t.model(), &guard.old)?.0;
        }
    }
    guard.old.extend(prev);
    let end = close(&mut t, &guard, &mut r)?;
    assert_eq!(weights(&t), 8478);
    t.save_checkpoint(out.join(format!("grown-{seed}.ckpt")))?;
    save(
        &out.join(format!("fit-{seed}.json")),
        &json!({"seed":seed,"steps":t.step_count(),"initial":initial,"parameters":weights(&t),"trials":360000,"hash":format!("{:x}",hash.finalize()),"mode":format!("{mode:?}"),"log":log,"end":end,"states":sets.each_ref().map(Vec::len)}),
    )
}
