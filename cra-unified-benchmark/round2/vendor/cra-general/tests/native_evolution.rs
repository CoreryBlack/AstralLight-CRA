use cra_general::{
    CoreConfig, LmConfig, Result, Tensor,
    core::{
        Batch, GeneralCra,
        evolution::{Change, ReadMode, Source},
    },
    init_core, init_lm,
    lm::{GeneralCraLm, TokenBatch},
};
const D: usize = 8;
type X = [f64; D];
fn signal(channel: usize, s: f64) -> X {
    let mut x = [0.; D];
    x[channel] = 1.;
    x[channel + 1] = s;
    x
}
fn batch(x: &[X]) -> Batch {
    Batch::new(
        Tensor::from_vec(vec![1, x.len(), D], x.concat()).unwrap(),
        None,
    )
}
fn network() -> GeneralCra {
    let c = CoreConfig::new(D, 12, 2, 2, 32).unwrap();
    GeneralCra::new(c, init_core(&c, 73)).unwrap()
}
fn chain() -> Result<GeneralCra> {
    let mut m = network();
    for j in 0..12 {
        let t = (j as f64 - 6.) / 5.;
        for (xs, y) in [
            (vec![signal(0, t), signal(5, 0.)], signal(2, 0.7 * t + 0.2)),
            (
                vec![signal(2, t), signal(6, 0.), signal(4, 0.)],
                signal(0, 0.4 - 0.6 * t),
            ),
        ] {
            let p = m.forward(&batch(&xs), true)?;
            m.observe(p, &y)?;
        }
    }
    Ok(m)
}

#[test]
fn two_experiences_change_the_ordinary_tensor_graph() -> Result<()> {
    let m = chain()?;
    let x = batch(&[signal(6, 0.), signal(0, 0.55), signal(4, 0.), signal(5, 0.)]);
    let f = m.forward(&x, true)?;
    let route = f.circuit(0, 3).unwrap();
    assert_eq!(route.firings.len(), 2);
    assert!(route.firings[1].inputs.contains(&(0, Source::Internal(0))));
    let disabled = m.forward_controlled(&x, true, ReadMode::NoLinks)?;
    assert_ne!(f.output(), disabled.output());
    let expected = signal(0, 0.4 - 0.6 * (0.7 * 0.55 + 0.2));
    let actual = &f.output().data()[3 * D..];
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 0.04, "{actual:?}");
    }
    assert_eq!(m.evolution().observations(), 24);
    Ok(())
}

#[test]
fn changing_consequences_change_the_number_of_units() -> Result<()> {
    let mut m = network();
    let mut changes = vec![];
    for shared in [false, true] {
        for j in 0..20 {
            for side in 0..2 {
                let t = (j % 7) as f64 / 3. - 1.;
                let y = if shared || side == 0 { t } else { -t };
                let p = m.forward(&batch(&[signal(0, t), signal(4 + side, 0.)]), true)?;
                changes.extend(m.observe(p, &signal(2, y))?.changes);
            }
        }
    }
    assert!(
        changes.iter().any(|c| matches!(c, Change::Split { .. })),
        "{changes:?}"
    );
    assert!(
        changes.iter().any(|c| matches!(c, Change::Merged { .. })),
        "{changes:?}"
    );
    assert_eq!(m.evolution().units().len(), 1, "{changes:?}");
    Ok(())
}

#[test]
fn lm_observations_reach_normal_logits_and_are_not_implicit() -> Result<()> {
    let c = LmConfig::new(18, 16, 2, 2, 12)?;
    let mut m = GeneralCraLm::new(c, init_lm(&c, 11))?;
    let q = TokenBatch::from_i64(vec![1, 2], vec![5, 6], None)?;
    let base = m.forward(&q)?.logits().clone();
    let stale = m.forward(&q)?;
    for _ in 0..8 {
        let f = m.forward(&q)?;
        m.observe(f, 9)?;
    }
    assert!(m.observe(stale, 3).is_err());
    assert_eq!(m.evolution().observations(), 8);
    let f = m.forward(&q)?;
    assert_ne!(&base, f.logits());
    assert!(f.value("core.population_gate").is_some());
    assert_eq!(m.forward_controlled(&q, ReadMode::Off)?.logits(), &base);
    assert_eq!(m.forward_low_memory(&q)?.logits(), f.logits());
    Ok(())
}

fn composite() -> Batch {
    batch(&[signal(6, 0.), signal(0, 0.55), signal(4, 0.), signal(5, 0.)])
}

#[test]
fn a_receipt_changes_only_the_experienced_model_and_can_be_reloaded() -> Result<()> {
    let mut m = chain()?;
    let x = composite();
    let mut other = m.clone();
    let before = other.snapshot()?;
    let units = m.evolution().units();
    let p = m.forward(&x, true)?;
    let f = m.forward(&x, true)?;
    let y = signal(0, 0.4 - 0.6 * (0.7 * 0.55 + 0.2));
    assert!(other.observe(p, &y).is_err());
    let report = m.observe(f, &y)?;
    assert_eq!(report.credited.len(), 1);
    let edge = report.credited[0];
    assert_eq!(m.evolution().credit(edge).unwrap().0, 1);
    assert_eq!(m.evolution().units(), units);
    assert_eq!(other.snapshot()?, before);
    assert_eq!(other.weights(), m.weights());
    let now = m.snapshot()?;
    assert_ne!(before, now);
    let stale = other.forward(&x, true)?;
    other.restore(&now)?;
    assert!(other.observe(stale, &y).is_err());
    assert_eq!(other.snapshot()?, now);
    let active = m.forward(&x, true)?;
    let reloaded = other.forward_low_memory(&x, true)?;
    assert_eq!(active.output(), reloaded.output());
    assert_eq!(active.circuit(0, 3), reloaded.circuit(0, 3));
    for mode in [
        ReadMode::WithoutUnit(edge.from),
        ReadMode::WithoutEdge(edge),
    ] {
        let ablated = m.forward_controlled(&x, true, mode)?;
        assert_ne!(ablated.output(), active.output());
        assert!(m.observe(ablated, &y).is_err());
    }
    assert_eq!(m.snapshot()?, now);
    Ok(())
}

#[test]
fn bad_feedback_or_snapshot_is_atomic() -> Result<()> {
    let mut m = chain()?;
    let x = composite();
    let before = m.snapshot()?;
    let p = m.forward(&x, true)?;
    for bad in [&[f64::NAN; D][..], &[f64::INFINITY; D], &[1.; D - 1], &[]] {
        let q = m.forward(&x, true)?;
        assert!(m.observe(q, bad).is_err());
    }
    let c = *m.config();
    let foreign = GeneralCra::new(c, init_core(&c, 72))?;
    let mut corrupt = before.clone();
    corrupt[50] ^= 1;
    for invalid in [&corrupt[..], &before[..64], &foreign.snapshot()?] {
        assert!(m.restore(invalid).is_err());
    }
    assert_eq!(before, m.snapshot()?);
    m.observe(p, &signal(0, 0.049))?;
    Ok(())
}

#[test]
fn growth_respects_rows_prefixes_and_missing_observations() -> Result<()> {
    let mut m = chain()?;
    let v = signal(0, 0.55);
    let a = signal(5, 0.);
    let b = signal(6, 0.);
    let c = signal(4, 0.);
    let sequence = [v, a, b, c];
    let cold = network();
    let build = |last: X| {
        let padded = [v, a, [f64::NAN; D], b, last, v, c, [f64::NAN; D], b, v];
        Batch::new(
            Tensor::from_vec(vec![2, 5, D], padded.concat()).unwrap(),
            Some(
                cra_general::Mask::new(
                    vec![2, 5],
                    vec![true, true, false, true, true, true, true, false, true, true],
                )
                .unwrap(),
            ),
        )
    };
    let p = m.forward(&build(c), true)?;
    let q = m.forward(&build(v), true)?;
    let full = m.forward(&batch(&sequence), true)?;
    let reference = cold.forward(&build(c), true)?;
    assert_eq!(&p.output().data()[..4 * D], &q.output().data()[..4 * D]);
    assert_eq!(
        &p.output().data()[5 * D..],
        &reference.output().data()[5 * D..]
    );
    assert!(p.circuit(0, 2).is_none());
    assert!(p.circuit(1, 4).is_none());
    assert!(p.circuit(0, 5).is_none());
    assert!(p.circuit(usize::MAX, 4).is_none());
    assert_eq!(p.circuit(0, 4).unwrap().firings.len(), 2);
    assert_eq!(
        &p.output().data()[4 * D..5 * D],
        &full.output().data()[3 * D..]
    );
    assert!(m.observe(p, &v).is_err());
    assert_eq!(m.evolution().observations(), 24);
    Ok(())
}

#[test]
fn active_lm_survives_deep_bundle_and_generation_paths() -> Result<()> {
    use cra_general::{
        TextTokenizer, inference_checkpoint, init_lm_with_layers,
        lm::{
            cache_generation::{
                generate_cached_streaming_prefill_with_sampling, greedy_generate_cached,
            },
            generation::{GenerationSampling, greedy_generate_low_memory},
        },
    };
    let c = LmConfig::new(256, 16, 2, 2, 12)?;
    let mut m = GeneralCraLm::new_with_layers_and_rounds(c, init_lm_with_layers(&c, 2, 11)?, 2, 3)?;
    let x = TokenBatch::from_i64(vec![1, 2], vec![5, 6], None)?;
    let base = m.forward(&x)?.logits().clone();
    for _ in 0..9 {
        let f = m.forward_low_memory(&x)?;
        m.observe(f, 9)?;
    }
    let p = m.forward(&x)?;
    assert_ne!(&base, p.logits());
    assert_eq!(p.logits(), m.forward_low_memory(&x)?.logits());
    assert!(p.circuit(0, 1).is_some());
    let path = std::env::temp_dir().join(format!(
        "cra-native-lm-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    inference_checkpoint::save_new(&path, &m, &TextTokenizer::Byte)?;
    let loaded = inference_checkpoint::load_any(&path);
    std::fs::remove_file(path).unwrap();
    let (mut restored, tokenizer) = loaded?;
    assert_eq!(tokenizer, TextTokenizer::Byte);
    assert_eq!(restored.snapshot()?, m.snapshot()?);
    assert_eq!(restored.forward(&x)?.logits(), p.logits());
    let expected = greedy_generate_low_memory(&restored, &[5, 6], 3, None)?;
    assert_eq!(
        greedy_generate_cached(&restored, &[5, 6], 3, None)?,
        expected
    );
    assert_eq!(
        generate_cached_streaming_prefill_with_sampling(
            &restored,
            &[5, 6],
            3,
            None,
            GenerationSampling::Greedy
        )?,
        expected
    );
    let before = restored.forward(&x)?;
    assert_eq!(restored.evolution().observations(), 9);
    let _ = restored.weights_mut();
    assert_eq!(restored.evolution().observations(), 0);
    assert!(restored.observe(before, 9).is_err());
    assert_eq!(restored.forward(&x)?.logits(), &base);
    Ok(())
}

#[test]
fn identical_stimuli_take_opposite_routes_after_only_outcomes_change() -> Result<()> {
    let mut m = network();
    let f = |t: f64| 0.85 * t + 0.65;
    let g = |t: f64| -0.85 * t + 0.2;
    let a = signal(4, 0.);
    let b = signal(5, 0.);
    for j in 0..20 {
        let t = ((j * 7) % 20) as f64 / 6. - 1.6;
        for (context, y) in [(a, f(t)), (b, g(t))] {
            let p = m.forward(&batch(&[signal(0, t), context]), true)?;
            m.observe(p, &signal(0, y))?;
        }
    }
    assert_eq!(
        m.evolution().units().len(),
        2,
        "{:?}",
        m.evolution().units()
    );
    let joint = |x| batch(&[a, b, signal(0, x)]);
    let mut reverse = m.clone();
    let mut outcomes = vec![];
    for (model, order) in [(&mut m, true), (&mut reverse, false)] {
        let units = model.evolution().units();
        for t in [-0.75, 0.23, 1.08] {
            let p = model.forward(&joint(t), true)?;
            let r = model.observe(p, &signal(0, if order { g(f(t)) } else { f(g(t)) }))?;
            assert_eq!(r.compared, 2, "{r:?}");
        }
        assert_eq!(model.evolution().units(), units);
        let p = model.forward(&joint(0.51), true)?;
        let y = if order { g(f(0.51)) } else { f(g(0.51)) };
        let delta = (p.output().data()[2 * D + 1] - y).abs();
        assert!(delta < 0.04, "{delta} {:?}", p.circuit(0, 2));
        outcomes.push(p.circuit(0, 2).unwrap().edges());
    }
    assert!(outcomes[0].is_disjoint(&outcomes[1]));
    let a = m.forward_controlled(&joint(0.51), true, ReadMode::NeutralLinks)?;
    let b = reverse.forward_controlled(&joint(0.51), true, ReadMode::NeutralLinks)?;
    assert_eq!(a.output(), b.output());
    Ok(())
}

#[test]
fn partial_matches_can_propagate_but_may_not_override_unknown_context() -> Result<()> {
    let mut m = chain()?;
    let x = batch(&[signal(0, 0.7), signal(5, 0.), signal(6, -1.)]);
    let normal = m.forward(&x, true)?;
    let unrestricted = m.forward_controlled(&x, true, ReadMode::AllowPartial)?;
    let baseline = m.forward_controlled(&x, true, ReadMode::Off)?;
    assert!(normal.circuit(0, 1).is_some());
    assert!(normal.circuit(0, 2).is_none());
    assert!(unrestricted.circuit(0, 2).is_some());
    assert_eq!(
        &normal.output().data()[2 * D..],
        &baseline.output().data()[2 * D..]
    );
    assert_ne!(
        &normal.output().data()[2 * D..],
        &unrestricted.output().data()[2 * D..]
    );
    let before = m.snapshot()?;
    let message = Tensor::zeros(vec![1, 3, 2, 12])?;
    let p = m.forward_with_slot_message(&x, true, &message)?;
    assert!(m.observe(p, &signal(0, 0.7)).is_err());
    let p = m.forward(&x, false)?;
    assert!(m.observe(p, &signal(0, 0.7)).is_err());
    assert_eq!(m.snapshot()?, before);
    Ok(())
}

#[test]
fn changing_effects_remove_old_contacts_and_enable_different_ports() -> Result<()> {
    use cra_general::core::evolution::Edge;
    let mut m = chain()?;
    let old = *m
        .forward(&composite(), true)?
        .circuit(0, 3)
        .unwrap()
        .edges()
        .first()
        .unwrap();
    let new = Edge { role: 1, ..old };
    assert!(m.evolution().credit(new).is_none());
    let mut lost = false;
    let mut formed = false;
    for j in 0..30 {
        let v = ((j % 12) as f64 - 6.) / 5.;
        let f = m.forward(&batch(&[signal(0, v), signal(5, 0.)]), true)?;
        let r = m.observe(f, &signal(6, 0.))?;
        lost |= r.lost.contains(&old);
        formed |= r.formed.contains(&new);
    }
    assert!(lost && formed);
    assert!(m.evolution().credit(old).is_none());
    let x = batch(&[signal(0, 0.3), signal(5, 0.), signal(2, 0.1), signal(4, 0.)]);
    assert!(
        m.forward(&x, true)?
            .circuit(0, 3)
            .unwrap()
            .edges()
            .contains(&new)
    );
    Ok(())
}

#[test]
fn a_shared_neural_interaction_can_replace_a_linear_read() -> Result<()> {
    let mut m = network();
    let original = m.weights().clone();
    for i in 0..6 {
        for j in 0..6 {
            let x = i as f64 * 0.6 - 1.5;
            let y = j as f64 * 0.6 - 1.5;
            let p = m.forward(&batch(&[signal(0, x), signal(2, y)]), true)?;
            m.observe(p, &signal(4, x * y))?;
        }
    }
    let u = m.evolution().units();
    assert!(u.iter().any(|u| u.uses_pair), "{u:?}");
    assert!(u.iter().all(|u| u.witnesses <= 24));
    let mut errors = [0.; 2];
    for (x, y) in [(0.51, 0.88), (-0.87, 0.51), (0.72, -0.42), (-1.04, -0.35)] {
        let input = batch(&[signal(2, y), signal(0, x)]);
        let full = m.forward(&input, true)?;
        let plain = m.forward_controlled(&input, true, ReadMode::LinearOnly)?;
        let cold = m.forward_controlled(&input, true, ReadMode::Off)?;
        assert_ne!(full.value("slot_state"), cold.value("slot_state"));
        for (e, f) in errors.iter_mut().zip([full, plain]) {
            *e += (f.output().data()[D + 5] - x * y).abs();
        }
    }
    assert!(errors[0] < errors[1] && errors[0] < 0.4, "{errors:?}");
    assert_eq!(m.weights(), &original);
    Ok(())
}

#[test]
fn readings_and_feedback_share_the_same_bounded_suffix() -> Result<()> {
    let c = CoreConfig::new(D, 12, 2, 2, 40)?;
    let mut m = GeneralCra::new(c, init_core(&c, 45))?;
    let mut xs = vec![signal(0, 0.); 34];
    xs[0] = signal(5, 0.);
    let p = m.forward_low_memory(&batch(&xs), true)?;
    let r = m.observe(p, &signal(4, 0.8))?;
    assert_eq!(r.observed_inputs, 32);
    xs[1] = signal(6, 0.);
    let p = m.forward(&batch(&xs), true)?;
    let parent = &p.circuit(0, 33).unwrap().firings[0];
    assert_eq!(parent.inputs.len(), 32);
    for &(_, src) in &parent.inputs {
        assert!(matches!(src,Source::Input(i) if i>=2));
    }
    Ok(())
}
