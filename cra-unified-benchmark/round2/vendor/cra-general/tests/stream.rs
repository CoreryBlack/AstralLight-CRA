//! Fresh parameters only. No gradient update, old checkpoint, interpreter or Session.
use cra_general::{
    CoreConfig, DYNAMIC_PARAM_ORDER, LmConfig, Mask, Result, Tensor, TextTokenizer,
    core::{
        Batch, GeneralCra,
        evolution::{Change, ReadMode},
    },
    inference_checkpoint, init_core, init_lm_with_layers,
    lm::{
        GeneralCraLm, TokenBatch, cache_generation::greedy_generate_cached,
        generation::greedy_generate_low_memory,
    },
    train::{TrainConfig, Trainer},
};

fn input(rows: &[[f64; 4]]) -> Result<Batch> {
    Ok(Batch::new(
        Tensor::from_vec(vec![1, rows.len(), 4], rows.concat())?,
        None,
    ))
}
const A: [f64; 4] = [1., 0., 0., 0.];
const B: [f64; 4] = [0., 1., 0., 0.];
const C: [f64; 4] = [0., 0., 1., 0.];
const D: [f64; 4] = [0., 0., 0., 1.];

#[test]
fn no_fixed_parameters_or_shadow_selection() -> Result<()> {
    let m = GeneralCra::fresh(4, 9, 8, 13)?;
    assert!(m.config().is_dynamic());
    assert_eq!(m.weights().len(), 9);
    for name in DYNAMIC_PARAM_ORDER {
        assert!(m.weights().tensor(name).is_some());
    }
    let fixed = CoreConfig::new(4, 9, 2, 2, 8)?;
    assert!(GeneralCra::new(*m.config(), init_core(&fixed, 13)).is_err());
    assert!(GeneralCra::new(fixed, m.weights().clone()).is_err());
    let x = input(&[A, B, C])?;
    let p = m.forward(&x, true)?;
    assert_eq!(p.selection().shape, [1, 3, 0, 0]);
    assert!(p.selection().indices.is_empty());
    assert_eq!(p.value("stream_state").unwrap().shape(), [3, 9]);
    for name in [
        "slot_state",
        "pool_weights",
        "pair_scores",
        "candidate_state",
        "population_gate",
    ] {
        assert!(p.value(name).is_none(), "{name}");
    }
    assert!(m.evolution().units().is_empty());
    assert!(
        m.forward_with_slot_message(&x, true, &Tensor::zeros(vec![1, 3, 1, 9])?)
            .is_err()
    );
    Ok(())
}

#[test]
fn empty_population_still_computes_a_causal_context() -> Result<()> {
    let m = GeneralCra::fresh(4, 8, 8, 13)?;
    let x = input(&[A, B, C])?;
    let p = m.forward(&x, true)?;
    let changed = m.forward(&input(&[A, B, D])?, true)?;
    assert_eq!(p.output(), m.forward_low_memory(&x, true)?.output());
    assert_eq!(&p.output().data()[..8], &changed.output().data()[..8]);
    assert_ne!(
        &p.output().data()[8..],
        &m.forward(&input(&[D, B, C])?, true)?.output().data()[8..]
    );
    assert_ne!(
        &m.forward(&x, false)?.output().data()[..4],
        &m.forward(&input(&[A, B, D])?, false)?.output().data()[..4]
    );
    let nan = [f64::NAN; 4];
    let padded = Batch::new(
        Tensor::from_vec(vec![2, 4, 4], [D, C, A, B, A, nan, B, C].concat())?,
        Some(Mask::new(
            vec![2, 4],
            vec![true, true, true, true, true, false, true, true],
        )?),
    );
    let q = m.forward(&padded, true)?;
    assert_eq!(&q.output().data()[20..24], &[0.; 4]);
    assert_eq!(&q.output().data()[24..], &p.output().data()[4..]);
    let empty = Batch::new(
        Tensor::from_vec(vec![1, 2, 4], [nan, nan].concat())?,
        Some(Mask::new(vec![1, 2], vec![false, false])?),
    );
    assert_eq!(m.forward(&empty, true)?.output().data(), &[0.; 8]);
    Ok(())
}

#[test]
fn internal_activity_changes_later_reads_without_a_direct_hit() -> Result<()> {
    let mut m = GeneralCra::fresh(4, 10, 8, 37)?;
    let weights = m.weights().clone();
    let prompt = input(&[A, B])?;
    for _ in 0..8 {
        let r = m.forward(&prompt, true)?;
        m.observe(r, &C)?;
    }
    let x = input(&[A, B, D])?;
    let state = m.snapshot()?;
    let full = m.forward(&x, true)?;
    let values = m.forward_controlled(&x, true, ReadMode::ValueOnly)?;
    let off = m.forward_controlled(&x, true, ReadMode::Off)?;
    let keys = m.forward_controlled(&x, true, ReadMode::AddressOnly)?;
    assert!(full.circuit(0, 1).is_some() && full.circuit(0, 2).is_none());
    let gates = full.value("population_gate").unwrap().data();
    assert!(gates[1] > 0. && gates[1] < 1.);
    assert_eq!(gates[2], 0.);
    assert_eq!(&values.output().data()[8..], &off.output().data()[8..]);
    assert_eq!(&full.output().data()[8..], &keys.output().data()[8..]);
    assert_ne!(&full.output().data()[8..], &off.output().data()[8..]);
    assert!(m.observe(keys, &D).is_err());
    assert_eq!(state, m.snapshot()?);
    assert_eq!(weights, *m.weights());
    Ok(())
}

#[test]
fn a_successful_detour_must_not_starve_the_old_route_of_real_evidence() -> Result<()> {
    let mut m = GeneralCra::fresh(4, 12, 8, 73)?;
    let present = |m: &mut GeneralCra, shared: bool| -> Result<(bool, bool, usize)> {
        let mut split = false;
        let mut merged = false;
        let mut refreshes = 0;
        for j in 0..20 {
            let t = (j % 7) as f64 / 3. - 1.;
            for cue in [C, D] {
                let p = m.forward(&input(&[[1., t, 0., 0.], cue])?, true)?;
                let y = if shared || cue == C { t } else { -t };
                let event = m.observe(p, &[0., 0., 1., y])?;
                refreshes += usize::from(event.refreshed_direct);
                for change in event.changes {
                    split |= matches!(change, Change::Split { .. });
                    merged |= matches!(change, Change::Merged { .. });
                }
            }
        }
        Ok((split, merged, refreshes))
    };
    assert!(present(&mut m, false)?.0);
    assert_eq!(m.evolution().units().len(), 2);
    let mut unchanged = m.clone();
    let (_, merged, refreshes) = present(&mut m, true)?;
    assert!(refreshes > 0 && merged);
    assert_eq!(m.evolution().units().len(), 1);
    assert!(!present(&mut unchanged, false)?.1);
    assert_eq!(unchanged.evolution().units().len(), 2);
    // Same unseen inputs. A different history must still change behaviour.
    for t in [-0.81, 0.24, 0.76] {
        for cue in [C, D] {
            let q = input(&[[1., t, 0., 0.], cue])?;
            for (model, want) in [(&m, t), (&unchanged, if cue == C { t } else { -t })] {
                let p = model.forward(&q, true)?;
                assert!(p.circuit(0, 1).is_some());
                assert!((p.output().data()[7] - want).abs() < 0.02);
            }
        }
    }
    Ok(())
}

#[test]
fn fresh_lm_cache_bundle_and_feedback_are_isolated() -> Result<()> {
    let c = LmConfig::dynamic(256, 16, 12)?;
    let mut m = GeneralCraLm::new_with_layers_and_rounds(c, init_lm_with_layers(&c, 2, 19)?, 2, 3)?;
    assert_eq!(m.weights().len(), 22);
    let x = TokenBatch::from_i64(vec![1, 2], vec![5, 6], None)?;
    let base = m.forward(&x)?.logits().clone();
    assert!(m.session(2).is_err());
    assert!(
        m.forward_low_memory_with_feedback_mask(&x, &x.valid)
            .is_err()
    );
    let path = std::env::temp_dir().join(format!(
        "cra-stream-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    for warm in [false, true] {
        if warm {
            let stale = m.forward(&x)?;
            for _ in 0..5 {
                let p = m.forward(&x)?;
                m.observe(p, 9)?;
            }
            assert!(m.observe(stale, 10).is_err());
        }
        let p = m.forward(&x)?;
        assert_eq!(p.circuit(0, 1).is_some(), warm);
        assert_eq!(p.logits() != &base, warm);
        assert_eq!(p.logits(), m.forward_low_memory(&x)?.logits());
        assert_eq!(m.forward_controlled(&x, ReadMode::Off)?.logits(), &base);
        inference_checkpoint::save_new(&path, &m, &TextTokenizer::Byte)?;
        let loaded = inference_checkpoint::load_any(&path);
        std::fs::remove_file(&path).unwrap();
        let (r, _) = loaded?;
        assert_eq!(r.snapshot()?, m.snapshot()?);
        assert_eq!(r.forward(&x)?.logits(), p.logits());
        assert_eq!(
            greedy_generate_cached(&r, &[5, 6], 3, None)?,
            greedy_generate_low_memory(&m, &[5, 6], 3, None)?
        );
    }
    Ok(())
}

#[test]
fn cold_trainer_can_round_trip_at_step_zero_only() -> Result<()> {
    let m = GeneralCraLm::fresh(18, 12, 8, 31)?;
    let config = TrainConfig {
        lr: 0.001,
        beta1: 0.9,
        beta2: 0.95,
        epsilon: 1e-8,
        weight_decay: 0.,
        max_grad_norm: 1.,
    };
    let trainer = Trainer::new(m.clone(), config)?;
    let path = std::env::temp_dir().join(format!(
        "cra-stream-step0-{}-{}.ckpt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    trainer.save_checkpoint(&path)?;
    let result = Trainer::load_checkpoint(&path);
    std::fs::remove_file(path).unwrap();
    let r = result?;
    assert_eq!(r.step_count(), 0);
    assert_eq!(r.model().weights(), m.weights());
    assert!(r.model().config().is_dynamic());
    Ok(())
}

#[test]
fn a_novel_composite_receipt_credits_the_link_without_memorizing_the_chain() -> Result<()> {
    let mut model = GeneralCraLm::fresh(18, 32, 8, 101)?;
    for _ in 0..6 {
        for (tokens, outcome) in [(vec![1, 2], 3), (vec![3, 4, 5], 6)] {
            let x = TokenBatch::from_i64(vec![1, tokens.len()], tokens, None)?;
            let f = model.forward(&x)?;
            model.observe(f, outcome)?;
        }
    }
    let before = model.evolution().units();
    let q = TokenBatch::from_i64(vec![1, 4], vec![1, 2, 4, 5], None)?;
    let p = model.forward(&q)?;
    let route = p.circuit(0, 3).unwrap();
    assert_eq!(route.firings.len(), 2);
    let edge = *route.edges().first().unwrap();
    let r = model.observe(p, 6)?;
    assert!(!r.refreshed_direct);
    assert_eq!(r.credited, vec![edge]);
    assert_eq!(model.evolution().credit(edge).unwrap().0, 1);
    assert_eq!(model.evolution().units(), before);
    Ok(())
}
