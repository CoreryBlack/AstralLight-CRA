//! The trainer sees support feedback, then only query prefixes at forward time.
use cra_general::{
    LmConfig, Mask, Result, Tensor,
    core::evolution::ReadMode,
    init_lm,
    lm::{GeneralCraLm, TokenBatch, loss::terminal_loss},
    train::{TrainConfig, Trainer},
};

fn cfg() -> TrainConfig {
    TrainConfig {
        lr: 0.003,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.,
        max_grad_norm: 1.,
    }
}

fn prefix(ids: &[i64]) -> TokenBatch {
    TokenBatch::from_i64(vec![1, ids.len()], ids.to_vec(), None).unwrap()
}
fn events() -> Vec<(TokenBatch, i64)> {
    [(prefix(&[1, 2]), 3), (prefix(&[3, 4, 5]), 6)]
        .into_iter()
        .cycle()
        .take(12)
        .collect()
}

#[test]
fn only_the_last_valid_row_per_prefix_receives_gradient() -> Result<()> {
    let mask = Mask::new(vec![2, 3], vec![true, false, true, true, true, false])?;
    let x = Tensor::from_vec(
        vec![2, 3, 3],
        vec![
            1.,
            2.,
            -1.,
            f64::NAN,
            0.,
            0.,
            2.,
            3.,
            1.,
            -1.,
            1.,
            0.,
            0.5,
            -1.,
            0.,
            1.,
            0.,
            f64::NAN,
        ],
    )?;
    let loss = terminal_loss(&x, &mask, &[1, 0])?;
    assert_eq!(loss.supervised, 2);
    for i in 0..x.numel() {
        let mut high = x.clone();
        let mut low = x.clone();
        high.data_mut()[i] += 1e-5;
        low.data_mut()[i] -= 1e-5;
        let fd = (terminal_loss(&high, &mask, &[1, 0])?.mean
            - terminal_loss(&low, &mask, &[1, 0])?.mean)
            / 2e-5;
        let actual = loss.cotangent.data()[i];
        assert!((actual - fd).abs() < 1e-8);
        if ![2, 4].contains(&(i / 3)) {
            assert_eq!(actual, 0.);
        }
    }
    assert!(terminal_loss(&x, &mask, &[0]).is_err());
    assert!(terminal_loss(&x, &mask, &[3, 0]).is_err());
    assert!(terminal_loss(&x, &Mask::new(vec![2, 3], vec![false; 6])?, &[1, 0]).is_err());
    Ok(())
}

#[test]
fn warmed_query_matches_manual_replay_and_updates_the_recurrent_cell() -> Result<()> {
    let mut t = Trainer::new(GeneralCraLm::fresh(18, 32, 8, 101)?, cfg())?;
    let q = prefix(&[1, 2, 4, 5]);
    let s = events();
    let mut losses = vec![];
    for mode in [ReadMode::Full, ReadMode::AddressOnly] {
        let mut live = t.model().clone();
        for (x, y) in &s {
            live.observe(live.forward(x)?, *y)?;
        }
        let f = live.forward_controlled(&q, mode)?;
        assert!(f.circuit(0, 3).is_some());
        let z = &f.logits().data()[3 * 18..];
        let want = z.iter().map(|x| (x - z[6]).exp()).sum::<f64>().ln();
        let r = t.train_episode(&s, &q, &[6], mode, cfg().lr)?;
        assert!((want - r.loss).abs() < 1e-12 && r.grad_norm > 0.);
        assert_eq!(r.supervised, 1);
        assert_eq!(t.model().evolution().observations(), 0);
        assert!(t.model().evolution().units().is_empty());
        for k in [
            "core.stream_output.weight",
            "core.pair_value.0.weight",
            "lm_head.weight",
        ] {
            assert_ne!(
                t.model().weights().tensor(k),
                live.weights().tensor(k),
                "{k}"
            );
        }
        assert!(Trainer::new(live, cfg()).is_err());
        losses.push(r.loss);
    }
    assert_ne!(losses[0], losses[1]);
    assert_eq!(t.step_count(), 2);
    Ok(())
}

#[test]
fn rejected_episodes_leave_moments_weights_and_history_untouched() -> Result<()> {
    let m = GeneralCraLm::fresh(18, 32, 8, 211)?;
    let mut t = Trainer::new(m.clone(), cfg())?;
    let mut c = Trainer::new(m, cfg())?;
    let q = prefix(&[1, 2, 4, 5]);
    let s = events();
    let ok = |tr: &mut Trainer| tr.train_episode(&s, &q, &[6], ReadMode::Full, cfg().lr);
    assert_eq!(ok(&mut t)?, ok(&mut c)?);
    let mut broken = s.clone();
    broken.last_mut().unwrap().1 = -1;
    for (history, labels, lr) in [
        (&broken, vec![6], cfg().lr),
        (&s, vec![], cfg().lr),
        (&s, vec![18], cfg().lr),
        (&s, vec![6], f64::NAN),
    ] {
        assert!(
            t.train_episode(history, &q, &labels, ReadMode::Full, lr)
                .is_err()
        );
        assert_eq!(t.step_count(), 1);
        assert_eq!(t.model().weights(), c.model().weights());
        assert_eq!(t.model().snapshot()?, c.model().snapshot()?);
    }
    assert_eq!(ok(&mut t)?, ok(&mut c)?);
    assert_eq!(t.model().weights(), c.model().weights());
    let config = LmConfig::new(18, 8, 1, 2, 8)?;
    let fixed = GeneralCraLm::new(config, init_lm(&config, 211))?;
    assert!(ok(&mut Trainer::new(fixed, cfg())?).is_err());
    Ok(())
}

#[test]
fn silencing_reads_matches_empty_support_but_full_read_diverges() -> Result<()> {
    let mut t = Trainer::new(GeneralCraLm::fresh(18, 32, 8, 101)?, cfg())?;
    let mut c = Trainer::new(t.model().clone(), cfg())?;
    let q = prefix(&[1, 2, 4, 5]);
    let s = events();
    let off = t.train_episode(&s, &q, &[6], ReadMode::Off, cfg().lr)?;
    let empty = c.train_episode(&[], &q, &[6], ReadMode::Full, cfg().lr)?;
    assert_eq!(off, empty);
    assert_eq!(t.model().weights(), c.model().weights());
    let warm = t.train_episode(&s, &q, &[6], ReadMode::Full, cfg().lr)?;
    let empty = c.train_episode(&[], &q, &[6], ReadMode::Full, cfg().lr)?;
    assert_ne!(warm.loss, empty.loss);
    assert_ne!(t.model().weights(), c.model().weights());
    Ok(())
}
