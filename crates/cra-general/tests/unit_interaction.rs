//! Read-only causal interventions after real observations. No optimizer.
use cra_general::{
    Mask, Result, Tensor,
    core::{Batch, GeneralCra, evolution::ReadMode},
};
use serde_json::Value;
use sha2::{Digest, Sha256};

type X = [f64; 8];
const A: X = [0., 0., 0., 0., 1., 0., 0., 0.];
const B: X = [0., 0., 0., 0., 0., 1., 0., 0.];
const C: X = [0., 0., 0., 0., 0., 0., 1., 0.];
const D: X = [0., 0., 0., 0., 0., 0., 0., 1.];
fn number(t: f64) -> X {
    [1., t, 0., 0., 0., 0., 0., 0.]
}
fn batch(xs: &[X]) -> Result<Batch> {
    Ok(Batch::new(
        Tensor::from_vec(vec![1, xs.len(), 8], xs.concat())?,
        None,
    ))
}

fn base() -> Result<GeneralCra> {
    let mut m = GeneralCra::fresh(8, 16, 40, 73)?;
    for j in 0..20 {
        let x = ((j * 7) % 20) as f64 / 6. - 1.6;
        for (k, y) in [(A, x + 0.75), (B, -x)] {
            let p = m.forward(&batch(&[number(x), k])?, true)?;
            m.observe(p, &number(y))?;
        }
        let p = m.forward(&batch(&[number(x), C, D])?, true)?;
        m.observe(p, &[0., 0., 1., 0.4 + 0.6 * x, 0., 0., 0., 0.])?;
    }
    Ok(m)
}

fn history(mut m: GeneralCra, invert: bool) -> Result<GeneralCra> {
    let units = m.evolution().units();
    for x in [-0.95, 0.95, -0.64, 0.64, -0.37, 0.37, -0.16, 0.16] {
        for swap in [false, true] {
            let n = number(x);
            let xs = if swap { [A, n, B] } else { [n, A, B] };
            let p = m.forward(&batch(&xs)?, true)?;
            let y = if swap ^ invert { -x + 0.75 } else { -x - 0.75 };
            assert_eq!(m.observe(p, &number(y))?.compared, 2);
        }
    }
    assert_eq!(units, m.evolution().units());
    Ok(m)
}

#[test]
fn identical_keys_and_global_credit_still_produce_distinct_routes() -> Result<()> {
    let original = base()?;
    let mut m = history(original.clone(), false)?;
    let inverse = history(original.clone(), true)?;
    assert_eq!(m.weights(), original.weights());
    assert_eq!(m.weights(), inverse.weights());
    assert_eq!(
        m.evolution().retained_scalars(),
        original.evolution().retained_scalars()
    );
    assert_eq!(m.evolution().context_scalars(), 72);
    for edge in m.evolution().edges() {
        assert_eq!(m.evolution().credit(edge), inverse.evolution().credit(edge));
    }
    let state = m.snapshot()?;
    let x = number(0.25);
    let q = batch(&[x, A, B])?;
    let other = batch(&[A, x, B])?;
    let p = m.forward(&q, true)?;
    let r = m.forward(&other, true)?;
    for (name, width) in [("population_address", 16), ("population_value", 8)] {
        let second = width..2 * width;
        assert_eq!(
            &p.value(name).unwrap().data()[second.clone()],
            &r.value(name).unwrap().data()[second]
        );
    }
    assert_ne!(
        &p.value("stream_state").unwrap().data()[16..32],
        &r.value("stream_state").unwrap().data()[16..32]
    );
    assert!((p.output().data()[17] + 1.).abs() < 0.04);
    assert!((r.output().data()[17] - 0.5).abs() < 0.04);
    assert!((inverse.forward(&q, true)?.output().data()[17] - 0.5).abs() < 0.04);
    let path = p.circuit(0, 2).unwrap();
    assert_eq!(path.firings[0].prior_position, Some(1));
    let selected = *path.edges().first().unwrap();
    let unused = *r.circuit(0, 2).unwrap().edges().first().unwrap();
    assert_ne!(selected, unused);
    assert_eq!(m.evolution().context_observations(selected), Some(16));
    let cut = m.forward_controlled(&q, true, ReadMode::WithoutContext(selected))?;
    let untouched = m.forward_controlled(&q, true, ReadMode::WithoutContext(unused))?;
    assert_eq!(p.output(), untouched.output());
    assert_eq!(
        cut.output(),
        m.forward_controlled(&q, true, ReadMode::NoContext)?
            .output()
    );
    assert_ne!(cut.output(), p.output());
    for mode in [
        ReadMode::NoContext,
        ReadMode::PresenceOnly,
        ReadMode::KeyOnly,
    ] {
        let weak = m.forward_controlled(&q, true, mode)?;
        let twin = m.forward_controlled(&other, true, mode)?;
        assert_eq!(
            weak.circuit(0, 2).unwrap().edges(),
            twin.circuit(0, 2).unwrap().edges()
        );
        assert!(m.observe(weak, &number(0.)).is_err());
    }
    assert_eq!(m.snapshot()?, state);
    Ok(())
}

#[test]
fn relay_matters_only_downstream_and_does_not_cross_padding_or_batch_rows() -> Result<()> {
    let m = history(base()?, false)?;
    let n = number(0.25);
    let a = [n, A, B, C, D];
    let b = [A, n, B, C, D];
    let p = m.forward(&batch(&a)?, true)?;
    let r = m.forward(&batch(&b)?, true)?;
    assert!((p.output().data()[35] + 0.2).abs() < 0.04);
    assert!((r.output().data()[35] - 0.7).abs() < 0.04);
    assert_eq!(p.circuit(0, 4).unwrap().firings[1].prior_position, Some(2));
    let mut changed = 0;
    for (xs, full) in [(a, &p), (b, &r)] {
        let cut = m.forward_controlled(&batch(&xs)?, true, ReadMode::NoRelay)?;
        assert_eq!(&cut.output().data()[..24], &full.output().data()[..24]);
        changed +=
            usize::from(cut.circuit(0, 4).unwrap().edges() != full.circuit(0, 4).unwrap().edges());
        let prefix = m.forward(&batch(&xs[..3])?, true)?;
        assert_eq!(&full.output().data()[..24], prefix.output().data());
    }
    assert_eq!(changed, 1);
    let pad = [f64::NAN; 8];
    let grid = Batch::new(
        Tensor::from_vec(
            vec![2, 6, 8],
            [n, A, B, C, D, pad, A, pad, n, B, C, D].concat(),
        )?,
        Some(Mask::new(
            vec![2, 6],
            vec![
                true, true, true, true, true, false, true, false, true, true, true, true,
            ],
        )?),
    );
    let t = m.forward(&grid, true)?;
    assert_eq!(&t.output().data()[..40], p.output().data());
    assert_eq!(&t.output().data()[64..], &r.output().data()[8..]);
    assert_eq!(t.circuit(1, 5).unwrap().firings[1].prior_position, Some(3));
    Ok(())
}

#[test]
fn conditioned_edges_restore_atomically_and_remain_updatable() -> Result<()> {
    let mut m = history(base()?, false)?;
    let bytes = m.snapshot()?;
    let q = batch(&[number(0.12), A, B])?;
    let mut copy = GeneralCra::fresh(8, 16, 40, 73)?;
    copy.restore(&bytes)?;
    let stale = copy.forward(&q, true)?;
    // Recompute the checksum so this specifically exercises structural validation.
    let mut doc: Value = serde_json::from_slice(&bytes[40..bytes.len() - 32]).unwrap();
    let link = doc["links"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|l| l[1]["context"].is_object())
        .unwrap();
    link[1]["context"]["cross"].as_array_mut().unwrap().pop();
    let mut bad = bytes[..40].to_vec();
    serde_json::to_writer(&mut bad, &doc).unwrap();
    bad.extend(Sha256::digest(&bad));
    assert!(copy.restore(&bad).is_err());
    assert_eq!(bytes, copy.snapshot()?);
    assert_eq!(stale.output(), m.forward(&q, true)?.output());
    copy.observe(stale, &number(-0.87))?;
    m.observe(m.forward(&q, true)?, &number(-0.87))?;
    assert_eq!(copy.snapshot()?, m.snapshot()?);
    Ok(())
}

fn disagreement_history() -> Result<GeneralCra> {
    let mut m = base()?;
    for x in [-0.95_f64, 0.95, -0.64, 0.64, -0.37, 0.37] {
        let p = m.forward(&batch(&[number(x), A, B])?, true)?;
        let y = if x.abs() < 0.5 { -x - 0.75 } else { -x + 0.75 };
        assert_eq!(m.observe(p, &number(y))?.compared, 2);
    }
    Ok(m)
}

#[test]
fn counterexample_survives_restart_and_waits_for_a_different_observation() -> Result<()> {
    use cra_general::core::evolution::Pending;
    let m = disagreement_history()?;
    let state = m.snapshot()?;
    let mut restored = GeneralCra::fresh(8, 16, 40, 73)?;
    restored.restore(&state)?;
    let mut offers = vec![];
    for x in [-0.37, 0.89, 0.16, -0.16] {
        let q = batch(&[number(x), A, B])?;
        offers.push(restored.defer(restored.forward(&q, true)?)?);
    }
    assert_eq!(offers[0].question(), None);
    let chosen = Pending::select_review(&offers).expect("unresolved counterexample");
    assert!(chosen >= 2);
    let selected = offers.swap_remove(chosen);
    let question = selected.question().unwrap();
    assert!(question.linear * question.local < 0.);
    let before = restored.evolution().recall(question.edge).unwrap();
    assert!(before.unresolved > 0 && !before.enabled);
    assert_eq!(state, restored.snapshot()?);
    // An unrelated direct observation may change the third unit.
    let x = 0.17;
    let c = restored.forward(&batch(&[number(x), C, D])?, true)?;
    restored.observe(c, &[0., 0., 1., 0.4 + 0.6 * x, 0., 0., 0., 0.])?;
    let units = restored.evolution().units();
    let x = if chosen == 2 { 0.16 } else { -0.16 };
    let result = restored.settle(selected, &number(-x - 0.75))?;
    assert_eq!(result.event - result.issued_after, 2);
    assert_eq!(units, restored.evolution().units());
    let stats = restored.evolution().recall(question.edge).unwrap();
    assert_eq!(stats.revisited, before.revisited + 1);
    assert!(stats.enabled && stats.helped > stats.hurt);
    let q = batch(&[number(x * 0.9), A, B])?;
    let used = restored.forward(&q, true)?;
    let cut = restored.forward_controlled(&q, true, ReadMode::WithoutRecall(question.edge))?;
    assert_ne!(
        used.circuit(0, 2).unwrap().edges(),
        cut.circuit(0, 2).unwrap().edges()
    );
    assert!((used.output().data()[17] + x * 0.9 + 0.75).abs() < 0.04);
    assert!(restored.defer(cut).is_err());
    Ok(())
}

#[test]
fn pending_is_not_a_bypass_for_stale_foreign_or_imagined_receipts() -> Result<()> {
    let mut m = disagreement_history()?;
    let q = batch(&[number(0.21), A, B])?;
    let issue = |m: &GeneralCra| m.defer(m.forward(&q, true)?);
    let mut fork = m.clone();
    let state = m.snapshot()?;
    assert!(fork.settle(issue(&m)?, &number(0.)).is_err());
    assert!(m.defer(m.forward(&q, false)?).is_err());
    assert!(
        m.defer(m.forward_controlled(&q, true, ReadMode::NoRecall)?)
            .is_err()
    );
    assert!(m.settle(issue(&m)?, &[f64::NAN; 8]).is_err());
    let old = issue(&m)?;
    m.restore(&state)?;
    assert!(m.settle(old, &number(0.)).is_err());
    assert_eq!(m.snapshot()?, state);
    let changed = issue(&m)?;
    let stale = m.forward(&q, true)?;
    let direct = m.forward(&batch(&[number(0.51), A])?, true)?;
    m.observe(direct, &number(1.26))?;
    let after = m.snapshot()?;
    assert!(m.defer(stale).is_err());
    assert!(m.settle(changed, &number(0.)).is_err());
    assert_eq!(m.snapshot()?, after);
    Ok(())
}

#[test]
fn delayed_token_credit_agrees_with_immediate_feedback_and_invalidates_old_forwards() -> Result<()>
{
    use cra_general::lm::{GeneralCraLm, TokenBatch};
    let mut m = GeneralCraLm::fresh(18, 32, 8, 73)?;
    let tokens = |s: &[i64]| TokenBatch::from_i64(vec![1, s.len()], s.to_vec(), None);
    for _ in 0..4 {
        for x in 0..6 {
            for (xs, y) in [(vec![x, 6], (x + 1) % 6), (vec![x, 7, 8], (6 - x) % 6)] {
                let p = m.forward(&tokens(&xs)?)?;
                m.observe(p, y)?;
            }
        }
    }
    let mut immediate = m.clone();
    let q = tokens(&[0, 6, 7, 8])?;
    let stale = m.forward(&q)?;
    let pending = m.defer(m.forward(&q)?)?;
    let result = m.settle(pending, 5)?;
    assert_eq!(result.compared, 2);
    let p = immediate.forward(&q)?;
    immediate.observe(p, 5)?;
    assert_eq!(immediate.snapshot()?, m.snapshot()?);
    assert!(m.observe(stale, 5).is_err());
    let state = m.snapshot()?;
    let bad = m.defer(m.forward(&q)?)?;
    assert!(m.settle(bad, 18).is_err());
    assert_eq!(state, m.snapshot()?);
    Ok(())
}

#[test]
fn pending_forecasts_do_not_learn_from_feedback_that_arrives_after_the_action() -> Result<()> {
    use cra_general::core::evolution::Pending;
    let mut m = base()?;
    let mut offers = vec![];
    for x in [-0.2, 0.2] {
        let q = batch(&[number(x), A, B])?;
        offers.push(m.defer(m.forward(&q, true)?)?);
    }
    assert_eq!(Pending::select_review(&offers), None);
    let start = m.evolution().observations();
    for (p, y) in offers.into_iter().zip([-0.55, 0.55]) {
        assert_eq!(m.settle(p, &number(y))?.issued_after, start);
    }
    let stats = m
        .evolution()
        .edges()
        .map(|e| m.evolution().recall(e).unwrap())
        .find(|r| r.retained > 0)
        .unwrap();
    assert_eq!(stats.retained, 2);
    assert_eq!(stats.revisited, 0);
    assert!(!stats.enabled);
    Ok(())
}

#[test]
fn recall_window_is_bounded_and_malformed_episodes_do_not_replace_valid_history() -> Result<()> {
    let mut m = base()?;
    for j in 0..60 {
        let x = (j as f64 - 29.5) / 32.;
        let p = m.forward(&batch(&[number(x), A, B])?, true)?;
        m.observe(
            p,
            &number(if x.abs() < 0.5 { -x - 0.75 } else { -x + 0.75 }),
        )?;
    }
    assert_eq!(m.evolution().recall_scalars(), 24 * (16 + 3));
    let bytes = m.snapshot()?;
    let mut doc: Value = serde_json::from_slice(&bytes[40..bytes.len() - 32]).unwrap();
    let link = doc["links"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|l| l[1]["recall"].is_array())
        .unwrap();
    let entry = &mut link[1]["recall"][0];
    entry["forecast"]["neighbour"] = entry["at"].clone();
    let mut bad = bytes[..40].to_vec();
    serde_json::to_writer(&mut bad, &doc).unwrap();
    bad.extend(Sha256::digest(&bad));
    assert!(m.restore(&bad).is_err());
    assert_eq!(bytes, m.snapshot()?);
    m.restore(&bytes)?;
    assert_eq!(bytes, m.snapshot()?);
    Ok(())
}
