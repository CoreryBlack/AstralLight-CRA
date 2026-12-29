use cra_general::{
    Mask, Result,
    core::evolution::ReadMode,
    lm::{
        GeneralCraLm, TokenBatch,
        working::{EventBatch, WorkingMode},
    },
    train::{TrainConfig, Trainer},
};

fn events() -> Result<EventBatch> {
    let shape = vec![4, 2];
    Ok(EventBatch {
        events: TokenBatch::from_i64(
            shape.clone(),
            vec![1, 2, 3, 4, 5, -1, 6, 7],
            Some(Mask::new(
                shape,
                vec![true, true, true, true, true, false, true, true],
            )?),
        )?,
        steps: vec![vec![0, 1], vec![1, 2], vec![2, 0], vec![1, 3], vec![2, 1]],
    })
}
#[test]
fn no_lookahead_or_cross_stream_and_unused_rows_do_not_matter() -> Result<()> {
    let mut m = GeneralCraLm::fresh(30, 32, 8, 73)?;
    let p = TokenBatch::from_i64(vec![1, 2], vec![1, 2], None)?;
    m.observe(m.forward(&p)?, 9)?;
    let snapshot = m.snapshot()?;
    let mut b = events()?;
    let forward = |x: &EventBatch| m.forward_events(x, ReadMode::Full, WorkingMode::Learned);
    let full = forward(&b)?;
    b.steps.truncate(3);
    let short = forward(&b)?;
    assert_eq!(short.logits(), full.logits_at(2).unwrap());
    assert_eq!(short.state(2), full.state(2));
    b.events.ids[6] = 8;
    for t in &mut b.steps {
        t[1] = 3;
    }
    let a = forward(&b)?;
    assert_eq!(&a.logits().data()[..30], &short.logits().data()[..30]);
    assert_ne!(&a.logits().data()[30..], &short.logits().data()[30..]);
    // Reindex the same two events. No address in the public table is a feature.
    b.events.ids.swap(0, 2);
    b.events.ids.swap(1, 3);
    for t in &mut b.steps {
        for i in t {
            if *i < 2 {
                *i = 1 - *i;
            }
        }
    }
    assert_eq!(forward(&b)?.logits(), a.logits());
    assert_eq!(snapshot, m.snapshot()?);
    Ok(())
}
#[test]
fn no_model_growth_or_hard_clock_and_only_real_history_changes_the_outcome() -> Result<()> {
    let m = GeneralCraLm::fresh(30, 32, 8, 73)?;
    assert_eq!(
        m.weights().iter().map(|(_, t)| t.numel()).sum::<usize>(),
        8478
    );
    let mut b = events()?;
    b.steps.extend(vec![vec![0, 1]; 40]);
    let f = |mode| m.forward_events(&b, ReadMode::Full, mode);
    let original = f(WorkingMode::Learned)?;
    let cut = f(WorkingMode::ClearBefore(44))?;
    let skip = f(WorkingMode::SkipWrite(4))?;
    assert_eq!(skip.state(4), original.state(3));
    let omit = f(WorkingMode::MuteRead(4))?;
    assert_eq!(omit.state(3), original.state(3));
    assert_ne!(omit.state(4), original.state(4));
    for t in 0..45 {
        for gate in [original.read_gate(t), original.write_gate(t)] {
            assert!(gate.unwrap().data().iter().all(|&x| x > 0. && x < 1.));
        }
    }
    assert!(f(WorkingMode::ClearBefore(45)).is_err());
    b.steps = vec![b.steps.pop().unwrap()];
    let one = m.forward_events(&b, ReadMode::Full, WorkingMode::Learned)?;
    assert_eq!(cut.logits(), one.logits());
    Ok(())
}
#[test]
fn failed_steps_do_not_update_moments_or_leak_support() -> Result<()> {
    let m = GeneralCraLm::fresh(30, 32, 8, 211)?;
    let cfg = TrainConfig {
        lr: 0.003,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        max_grad_norm: 1.,
        weight_decay: 0.,
    };
    let mut t = Trainer::new(m.clone(), cfg)?;
    let mut c = Trainer::new(m, cfg)?;
    let support = [(TokenBatch::from_i64(vec![1, 2], vec![1, 2], None)?, 9)];
    let step = |m: &mut Trainer, b: &EventBatch, y: &[i64]| {
        m.train_events(&support, b, y, WorkingMode::Learned, 0.003)
    };
    let b = events()?;
    let y = &[6, 7];
    assert_eq!(step(&mut c, &b, y)?, step(&mut t, &b, y)?);
    for invalid in [
        vec![],
        vec![vec![]],
        vec![vec![0, 1], vec![2]],
        vec![vec![0, 4]],
    ] {
        let mut bad = events()?;
        bad.steps = invalid;
        assert!(step(&mut t, &bad, y).is_err());
    }
    assert!(step(&mut t, &b, &[30, 1]).is_err());
    assert_eq!(t.model().evolution().observations(), 0);
    assert_eq!(step(&mut c, &b, y)?, step(&mut t, &b, y)?);
    assert_eq!(c.model().weights(), t.model().weights());
    Ok(())
}
