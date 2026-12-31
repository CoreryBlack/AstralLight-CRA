use super::*;
use crate::tape::test_util::check_grad;

const ARMS: [Mixer; 10] = [
    Mixer::Bilinear {
        groups: 1,
        read_groups: 2,
        window: 3,
        slots: 0,
    },
    Mixer::Selective {
        groups: 1,
        read_groups: 2,
        window: 3,
        slots: 0,
    },
    Mixer::Filtered {
        groups: 2,
        window: 3,
        slots: 0,
    },
    Mixer::Carry {
        groups: 2,
        slots: 0,
    },
    Mixer::Dual {
        groups: 2,
        slots: 0,
    },
    Mixer::Relative(2),
    Mixer::Trace { heads: 2, slots: 0 },
    Mixer::Slots(3),
    Mixer::Transformer(2),
    Mixer::Lag {
        window: 3,
        heads: 2,
        slots: 0,
    },
];

fn make(mixer: Mixer) -> Decoder {
    Decoder::new(
        Config {
            mixer,
            width: 6,
            ff: 12,
            layers: 2,
            patch_width: 4,
            context: 16,
        },
        42,
    )
    .unwrap()
}

fn sample() -> Batch {
    Batch {
        size: 2,
        patches: Some(
            Tensor::from_vec(vec![2, 2, 4], (0..16).map(|i| (i as f64).cos()).collect()).unwrap(),
        ),
        text: b"abCxyZ".to_vec(),
        positions: (0..5).collect(),
    }
}

#[test]
fn mixers_match_central_differences() {
    for mode in ARMS {
        let (n, k) = match mode {
            Mixer::Slots(s) => (s, s),
            Mixer::Trace { heads, .. } => (heads, heads),
            Mixer::Dual { groups, .. }
            | Mixer::Carry { groups, .. }
            | Mixer::Filtered { groups, .. } => (groups, groups * 2),
            Mixer::Selective {
                groups,
                read_groups,
                ..
            }
            | Mixer::Bilinear {
                groups,
                read_groups,
                ..
            } => (read_groups, groups * 2),
            Mixer::Lag { window, heads, .. } => (window * heads, heads),
            _ => (4, 4),
        };
        let mut rng = SplitMix64::new(400);
        let mut inputs: Vec<_> = [n, k, 4]
            .into_iter()
            .map(|width| {
                (
                    vec![10, width],
                    (0..10 * width).map(|_| rng.uniform(0.8)).collect(),
                )
            })
            .collect();
        if let Some(window) = mode.filter_window() {
            let window = window + mode.interaction_rows();
            inputs.push((
                vec![window, 4],
                (0..4 * window).map(|_| rng.uniform(0.5)).collect(),
            ));
        }
        let error = check_grad(&inputs, |tape, x| {
            mix::mix(
                tape,
                mode,
                5,
                [x[0], x[1], x[2]],
                x.get(3).copied(),
                &[],
                None,
            )
            .unwrap()
        });
        assert!(error < 1e-8, "{mode:?} {error}");
        if let Some(n) = mode.filter_window() {
            let lags = (1..=n).map(|i| 2 * i - 1).collect::<Vec<_>>();
            let error = check_grad(&inputs, |tape, x| {
                mix::mix(
                    tape,
                    mode,
                    5,
                    [x[0], x[1], x[2]],
                    x.get(3).copied(),
                    &lags,
                    None,
                )
                .unwrap()
            });
            assert!(error < 1e-8, "sparse {mode:?} {error}");
        }
    }
}

#[test]
fn stream_equals_batched_for_every_prefix_after_training() -> Result<()> {
    for mode in ARMS {
        let batch = sample();
        let mut trainer = make(mode).trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        let start = trainer.decoder().logits(&batch)?;
        trainer.train(&batch, b"0123456789", 0.003)?;
        let model = Decoder::from_json(&trainer.decoder().to_json()?)?;
        let expected = model.logits(&batch)?;
        assert_ne!(start, expected);
        assert_eq!(trainer.decoder().logits(&batch)?, expected);
        let mut actual = Vec::new();
        for i in 0..2 {
            let mut session = model.session();
            for patch in batch.patches.as_ref().unwrap().data()[i * 8..i * 8 + 8].chunks_exact(4) {
                actual.extend(session.patch(patch)?);
            }
            for &token in &batch.text[i * 3..i * 3 + 3] {
                actual.extend(session.byte(token)?);
            }
            assert_eq!(
                session.cached_scalars(),
                match mode {
                    Mixer::Slots(s) => 2 * s * 6,
                    Mixer::Trace { heads, .. } => 2 * (2 * 6 + heads),
                    Mixer::Dual { .. } | Mixer::Carry { .. } => 2 * 2 * 6,
                    Mixer::Filtered { window, .. }
                    | Mixer::Selective { window, .. }
                    | Mixer::Bilinear { window, .. } => 2 * (2 + window.min(5)) * 6,
                    Mixer::Lag { window, heads, .. } => 2 * window * (6 + heads),
                    _ => 2 * 5 * 2 * 6,
                }
            );
            assert!(session.patch(&[0.; 4]).is_err());
        }
        assert_eq!(expected.numel(), actual.len());
        for (&a, b) in expected.data().iter().zip(actual) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }
    Ok(())
}

#[test]
fn causal_and_batch_isolated() -> Result<()> {
    for mode in ARMS {
        let model = make(mode);
        let mut batch = sample();
        let original = model.logits(&batch)?;
        batch.text[2] += 1;
        batch.patches.as_mut().unwrap().data_mut()[8..].fill(0.);
        let changed = model.logits(&batch)?;
        assert_eq!(&original.data()[..1024], &changed.data()[..1024]);
        assert_ne!(&original.data()[1024..1280], &changed.data()[1024..1280]);
        assert_ne!(&original.data()[1280..], &changed.data()[1280..]);
    }
    Ok(())
}

#[test]
fn both_modalities_update_shared_weights_and_reject_bad_inputs() -> Result<()> {
    for mode in ARMS {
        let model = make(mode);
        let mut batch = sample();
        batch.positions = vec![4];
        let (_, joint) = model.graph(&batch)?.gradients(b"09")?;
        batch.patches = None;
        batch.positions = vec![2];
        let (_, text) = model.graph(&batch)?.gradients(b"  ")?;
        for name in [
            if mode.identity_values() {
                "0.out.weight"
            } else {
                "0.content.weight"
            },
            "0.address.weight",
            "1.query.weight",
            "head.weight",
            "bytes",
        ] {
            for g in [&joint, &text] {
                assert!(g[name].iter().any(|x| x.abs() > 1e-10), "{mode:?} {name}");
            }
        }
        assert!(joint["patch.weight"].iter().any(|x| x.abs() > 1e-10));
        assert!(text["patch.weight"].iter().all(|x| *x == 0.));
        batch.text.clear();
        assert!(model.logits(&batch).is_err());
        batch.patches = Some(Tensor::zeros(vec![2, 2, 4])?);
        batch.positions = vec![1];
        assert_eq!(model.logits(&batch)?.shape(), [2, 256]);
        batch.patches.as_mut().unwrap().data_mut()[0] = f64::NAN;
        assert!(model.logits(&batch).is_err());
        let mut session = model.session();
        for _ in 0..16 {
            session.byte(0)?;
        }
        assert!(session.byte(0).is_err());
    }
    Ok(())
}

#[test]
fn adaptive_exits_match_training_and_preserve_requested_order() -> Result<()> {
    let mut batch = sample();
    batch.positions = vec![4, 0, 3, 4];
    let mut trainer =
        make(Mixer::Adaptive(3)).trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
    assert!(trainer.train(&batch, b"0", 0.003).is_err());
    trainer.train(&batch, b"01340134", 0.003)?;
    let model = Decoder::from_json(&trainer.decoder().to_json()?)?;
    let graph = model.graph(&batch)?;
    let both = graph.tape.node_value(graph.logits);
    for (exit, policy) in [Policy::Off, Policy::Always].into_iter().enumerate() {
        let out = model.routed(&batch, policy)?;
        for (j, row) in out.logits.data().chunks_exact(256).enumerate() {
            let a = (2 * j + exit) * 256;
            for (&u, &v) in row.iter().zip(&both.data()[a..a + 256]) {
                assert!((u - v).abs() < 1e-12);
            }
            assert_eq!(out.decisions[j].slot_writes, exit * 3 * [1, 0, 3, 1][j % 4]);
        }
    }
    assert_eq!(
        model.logits(&batch)?,
        model.routed(&batch, Policy::default())?.logits
    );
    let (_, grads) = graph.gradients(b"0011334400113344")?;
    for name in [
        "rec.address.weight",
        "rec.query.weight",
        "rec.content.weight",
        "rec.gate.weight",
        "0.content.weight",
        "patch.weight",
        "bytes",
    ] {
        assert!(grads[name].iter().any(|v| v.abs() > 1e-10), "{name}");
    }
    Ok(())
}

#[test]
fn learned_route_is_lazy_can_reject_and_never_reads_future() -> Result<()> {
    let mut model = make(Mixer::Adaptive(3));
    let mut batch = sample();
    let base = model.routed(&batch, Policy::Off)?;
    let candidate = model.routed(&batch, Policy::Always)?;
    assert_ne!(base.logits, candidate.logits);
    let policy = Policy::default();
    assert!(
        model
            .routed_session(Policy::Learned { cost: f64::NAN })
            .is_err()
    );
    assert!(model.routed_session(Policy::Adaptive { gap: -1. }).is_err());
    assert!(make(Mixer::Slots(2)).routed_session(policy).is_err());
    model.weights.tensor_mut("utility.bias").unwrap().data_mut()[0] = 0.5;
    model.weights.tensor_mut("verify.bias").unwrap().data_mut()[0] = -1.;
    let rejected = model.routed(&batch, policy)?;
    assert_eq!(base.logits, rejected.logits);
    assert!(
        rejected
            .decisions
            .iter()
            .all(|d| d.slot_count == 3 && !d.merged)
    );
    model.weights.tensor_mut("verify.bias").unwrap().data_mut()[0] = 1.;
    assert_eq!(candidate.logits, model.logits(&batch)?);
    batch.text[2] += 1;
    batch.patches.as_mut().unwrap().data_mut()[8..].fill(0.);
    assert_eq!(
        &candidate.logits.data()[..1024],
        &model.logits(&batch)?.data()[..1024]
    );
    // Poison just the unused path to distinguish lazy execution from masking.
    model
        .weights
        .tensor_mut("rec.content.weight")
        .unwrap()
        .data_mut()[0] = f64::NAN;
    let skipped = model.routed(&batch, Policy::Learned { cost: 0.5 })?;
    assert_eq!(skipped.logits, model.routed(&batch, Policy::Off)?.logits);
    assert!(
        skipped
            .decisions
            .iter()
            .all(|d| d.slot_count == 0 && d.candidate_gap.is_none())
    );
    assert!(model.routed(&batch, policy).is_err());
    Ok(())
}

#[test]
fn adaptive_local_filter_is_causal_and_has_correct_adjoint() {
    let input = (0..24).map(|i| i as f64 / 10.).collect();
    let error = check_grad(&[(vec![6, 4], input)], |t, x| {
        routing::local(t, x[0], 2, 3).unwrap()
    });
    assert!(error < 1e-8);
}

#[test]
fn utility_learns_signed_counterfactual_not_just_difficulty() -> Result<()> {
    let model = make(Mixer::Adaptive(4));
    let mut batch = sample();
    batch.positions = vec![4];
    let mut graph = model.graph(&batch)?;
    let winners = [2u8, 3, 4, 4];
    let mut values = vec![0.; 1024];
    for (i, &id) in winners.iter().enumerate() {
        values[256 * i + id as usize] = 1.;
    }
    graph.logits = graph.tape.constant(vec![4, 256], values)?;
    for exit in 0..2 {
        let labels = winners
            .chunks_exact(2)
            .flat_map(|pair| [pair[exit]; 2])
            .collect::<Vec<_>>();
        let grads = routing::utility_gradients(&graph, &model.weights, &labels, Utility::Accuracy)?;
        for name in ["utility.bias", "verify.bias"] {
            assert_eq!(
                grads.gradients[name][0].signum(),
                if exit == 0 { 1. } else { -1. }
            );
        }
    }
    Ok(())
}

#[test]
fn knowledge_combines_uncertain_paths_and_preserves_outside_mass() -> Result<()> {
    let reader = crate::relation::CompiledReader::from_json(include_str!(
        "../../../../experiments/verification/cra-relation-reader-v1/factored-w8-seed101.json"
    ))?;
    let mut keys = Tensor::zeros(vec![12, 7])?;
    let mut values = Tensor::zeros(vec![12, 4])?;
    for i in 0..12 {
        keys.data_mut()[i * 7 + i / 3] = 1.;
        keys.data_mut()[i * 7 + 4 + i % 3] = 1.;
        values.data_mut()[i * 4 + [0, 3, 3, 2][i / 3]] = 1.;
    }
    let steps = [Tensor::from_vec(vec![3], vec![0., 1., 0.])?];
    let bank = Knowledge {
        reader: &reader,
        keys: &keys,
        values: &values,
        steps: &steps,
        alphabet: &[0, 1, 2, 3],
    };
    let mut scores = vec![-12.; 256];
    scores[..4].copy_from_slice(&[0.4f64.ln(), 0.3f64.ln(), 0.29f64.ln(), 0.01f64.ln()]);
    let mut one = scores.clone();
    assert_eq!(bank.merge(&mut one, 0.01)?, 1);
    assert!(one[0] > one[3]);
    assert_eq!(bank.merge(&mut scores, 0.95)?, 3);
    assert!(scores[3] > scores[0]);
    assert!((scores[..4].iter().map(|x| x.exp()).sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(&scores[4..], &one[4..]);
    let saved = scores.clone();
    assert!(bank.merge(&mut scores, f64::NAN).is_err());
    assert_eq!(scores, saved);
    Ok(())
}

#[test]
fn lazy_bank_catches_up_once_and_prefill_never_opens() -> Result<()> {
    let model = make(Mixer::Adaptive(3));
    let mut eager = model.routed_session(Policy::Always)?;
    let mut lazy = model.routed_session(Policy::Always)?;
    let mut writes = 0;
    for i in 0..10 {
        let token = b'a' + i;
        let expected = eager.byte(token)?;
        if [2, 3, 8, 9].contains(&i) {
            assert_eq!(expected, lazy.byte(token)?);
            writes += lazy.decision().unwrap().slot_writes;
        } else {
            lazy.prefill_byte(token)?;
            assert!(lazy.decision().is_none());
            if i < 2 {
                assert_eq!(lazy.cached_bytes(), 24 * 8 + i as usize + 1);
            }
        }
    }
    assert_eq!(writes, 3 * 9);
    assert_eq!(lazy.cached_bytes(), (24 + 3 * 6) * 8 + 1);
    Ok(())
}

#[test]
fn lag_ring_matches_tape_across_wraps_and_reconstruction() -> Result<()> {
    let batch = Batch {
        size: 2,
        patches: None,
        text: b"abcdefghij!xyzzy0123abcd".to_vec(),
        positions: (0..12).collect(),
    };
    for heads in [1, 2, 3, 6] {
        for window in [2, 5, 16] {
            for slots in [0, 3] {
                let model = make(Mixer::Lag {
                    window,
                    heads,
                    slots,
                });
                let graph = model.graph(&batch)?;
                let expected = graph.tape.node_value(graph.logits);
                for exit in 0..=usize::from(slots > 0) {
                    let mut actual = Vec::new();
                    for row in batch.text.chunks_exact(12) {
                        let mut session = if slots == 0 {
                            model.session()
                        } else {
                            model.routed_session([Policy::Off, Policy::Always][exit])?
                        };
                        for &b in row {
                            actual.extend(session.byte(b)?);
                        }
                        if exit == 0 {
                            assert_eq!(session.cached_scalars(), 2 * window.min(12) * (heads + 6));
                        }
                    }
                    let stride = if slots == 0 { 256 } else { 512 };
                    for (a, b) in actual
                        .chunks_exact(256)
                        .zip(expected.data().chunks_exact(stride))
                    {
                        for (left, right) in a.iter().zip(&b[exit * 256..]) {
                            assert!(
                                (left - right).abs() < 1e-12,
                                "{heads} {window} {slots} {exit}"
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn lag_enforces_receptive_field_and_validates_shape() -> Result<()> {
    let mut cfg = make(Mixer::Slots(2)).config();
    for (window, heads) in [(1, 1), (2, 0), (17, 1), (8, 4)] {
        cfg.mixer = Mixer::Lag {
            window,
            heads,
            slots: 0,
        };
        assert!(Decoder::new(cfg, 2).is_err());
    }
    let model = make(Mixer::Lag {
        window: 2,
        heads: 2,
        slots: 0,
    });
    let mut batch = Batch {
        size: 1,
        patches: None,
        text: b"abcdef".to_vec(),
        positions: vec![4, 5],
    };
    let before = model.logits(&batch)?;
    batch.text[0] = b'Z';
    let after = model.logits(&batch)?;
    assert_ne!(&before.data()[..256], &after.data()[..256]);
    assert_eq!(&before.data()[256..], &after.data()[256..]);
    Ok(())
}

#[test]
fn unsampled_updates_use_one_head_and_match_the_same_main_path() -> Result<()> {
    let optimizer = AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?;
    let mut main = make(Mixer::Trace { heads: 2, slots: 0 }).trainer(optimizer)?;
    let mut routed = make(Mixer::Trace { heads: 2, slots: 4 }).trainer(optimizer)?;
    let batch = sample();
    let y = b"0123456789";
    let primary = routed.decoder.training_graph(&batch, false)?;
    let full = routed.decoder.training_graph(&batch, true)?;
    assert_eq!(primary.tape.node_shape(primary.logits), [10, 256]);
    assert_eq!(full.tape.node_shape(full.logits), [20, 256]);
    assert!(primary.tape.len() < full.tape.len());
    let before = routed
        .decoder
        .weights
        .tensor("rec.out.weight")
        .unwrap()
        .clone();
    let loss = main.train(&batch, y, 0.003)?;
    assert_eq!(loss, routed.train_with_probe(&batch, y, 0.003, None)?);
    for (name, value) in main.decoder.weights.iter() {
        assert_eq!(value, routed.decoder.weights.tensor(name).unwrap());
    }
    assert_eq!(
        &before,
        routed.decoder.weights.tensor("rec.out.weight").unwrap()
    );
    routed.train_with_probe(&batch, y, 0.003, Some(Utility::Hybrid))?;
    assert_ne!(
        &before,
        routed.decoder.weights.tensor("rec.out.weight").unwrap()
    );
    Ok(())
}

#[test]
fn custom_route_cost_is_saved_and_validated() -> Result<()> {
    let mode = Mixer::Trace { heads: 2, slots: 3 };
    let model = make(mode).with_route_cost(0.017)?;
    let snapshot = model.to_json()?;
    let restored = Decoder::from_json(&snapshot)?;
    assert!(matches!(restored.default_policy(),Policy::Learned{cost} if cost==0.017));
    assert_eq!(model.logits(&sample())?, restored.logits(&sample())?);
    assert!(make(mode).with_route_cost(f64::NAN).is_err());
    assert!(make(Mixer::Slots(3)).with_route_cost(0.1).is_err());
    assert!(Decoder::from_json(&snapshot.replace("\"version\":2", "\"version\":1")).is_err());
    Ok(())
}

#[test]
fn reset_discards_pending_bytes_slots_history_and_exhaustion() -> Result<()> {
    for mode in ARMS.into_iter().chain([
        Mixer::Trace { heads: 2, slots: 4 },
        Mixer::Adaptive(4),
        Mixer::Lag {
            heads: 2,
            window: 4,
            slots: 2,
        },
    ]) {
        let model = make(mode);
        let session = || {
            if mode.workspace().is_some() {
                model.routed_session(Policy::Always).unwrap()
            } else {
                model.session()
            }
        };
        let mut prior = session();
        prior.prefill_patch(&[1.; 4])?;
        for x in 0..15 {
            prior.byte(x)?;
        }
        assert!(prior.byte(42).is_err());
        prior.reset();
        let mut fresh = session();
        assert!(prior.decision().is_none());
        assert_eq!(prior.cached_bytes(), fresh.cached_bytes());
        for i in 0..4 {
            let patch = [0.1 + i as f64; 4];
            if i % 2 == 0 {
                prior.prefill_patch(&patch)?;
                fresh.patch(&patch)?;
            } else {
                assert_eq!(prior.patch(&patch)?, fresh.patch(&patch)?);
            }
        }
        for i in 0..12 {
            if i % 3 != 0 {
                prior.prefill_byte(i)?;
                fresh.byte(i)?;
            } else {
                assert_eq!(prior.byte(i)?, fresh.byte(i)?);
            }
        }
    }
    Ok(())
}

#[test]
fn feedback_rereads_the_same_evidence_and_stream_matches_tape() -> Result<()> {
    let mode = Mixer::Lag {
        heads: 2,
        window: 3,
        slots: 4,
    };
    for reads in [1, 2, 3] {
        let mut batch = sample();
        batch.positions = vec![4, 1, 1, 3];
        let mut trainer = make(mode)
            .with_reconstruction_reads(reads)?
            .trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        trainer.train_with_probe(&batch, b"01320789", 0.004, Some(Utility::Hybrid))?;
        let model = Decoder::from_json(&trainer.decoder().to_json()?)?;
        assert_eq!(model.reads, reads);
        let graph = model.graph(&batch)?;
        let expected = graph.tape.node_value(graph.logits);
        let out = model.routed(&batch, Policy::Always)?;
        for (j, row) in out.logits.data().chunks_exact(256).enumerate() {
            let a = (2 * j + 1) * 256;
            for (&x, &y) in row.iter().zip(&expected.data()[a..a + 256]) {
                assert!((x - y).abs() < 1e-12);
            }
            assert_eq!(out.decisions[j].slot_writes, 4 * [1, 1, 1, 2][j % 4]);
        }
    }
    assert!(make(mode).with_reconstruction_reads(0).is_err());
    assert!(
        make(Mixer::Trace { heads: 1, slots: 0 })
            .with_reconstruction_reads(2)
            .is_err()
    );
    Ok(())
}

#[test]
fn full_length_kv_matches_batched_attention_on_realistic_widths() -> Result<()> {
    for mixer in [Mixer::Transformer(3), Mixer::Relative(3)] {
        let model = Decoder::new(
            Config {
                mixer,
                width: 48,
                ff: 96,
                layers: 2,
                context: 128,
                patch_width: 196,
            },
            55,
        )?;
        let batch = Batch {
            size: 1,
            patches: None,
            text: (0..128).map(|i| (i * 43) as u8).collect(),
            positions: vec![0, 62, 63, 64, 96, 127],
        };
        let scores = model.logits(&batch)?;
        let mut session = model.session();
        let mut out = Vec::new();
        for (i, &x) in batch.text.iter().enumerate() {
            if batch.positions.contains(&i) {
                out.extend(session.byte(x)?);
            } else {
                session.prefill_byte(x)?;
            }
        }
        assert_eq!(scores.numel(), out.len());
        for (a, b) in scores.data().iter().zip(out) {
            assert!((a - b).abs() < 1e-11);
        }
        assert_eq!(session.cached_bytes(), 128 * 2 * 2 * 48 * 8);
    }
    Ok(())
}

#[test]
fn salience_replay_matches_full_training_and_discards_previous_context() -> Result<()> {
    for rule in [
        WriteRule::Salient,
        WriteRule::Anchored,
        WriteRule::Transition,
        WriteRule::Linked,
    ] {
        let model = make(Mixer::Dual {
            groups: 2,
            slots: 4,
        })
        .with_write_rule(rule)?
        .with_reconstruction_reads(2)?;
        let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?)?;
        let batch = sample();
        trainer.train_with_probe(&batch, b"0123456789", 0.003, Some(Utility::Hybrid))?;
        let model = Decoder::from_json(&trainer.decoder().to_json()?)?;
        assert_eq!(model.write_rule(), rule);
        let graph = model.graph(&batch)?;
        let scores = graph.tape.node_value(graph.logits);
        let result = model.routed(&batch, Policy::Always)?;
        for (i, row) in result.logits.data().chunks_exact(256).enumerate() {
            let a = (i * 2 + 1) * 256;
            for (x, y) in row.iter().zip(&scores.data()[a..a + 256]) {
                assert!((x - y).abs() < 1e-11);
            }
        }
        let mut stream = model.routed_session(Policy::Always)?;
        for _ in 0..2 {
            stream.reset();
            stream.prefill_patch(&batch.patches.as_ref().unwrap().data()[..4])?;
            stream.prefill_patch(&batch.patches.as_ref().unwrap().data()[4..8])?;
            stream.prefill_byte(b'a')?;
            stream.prefill_byte(b'b')?;
            assert_eq!(stream.byte(b'C')?, &result.logits.data()[4 * 256..5 * 256]);
            assert_eq!(
                stream.decision().unwrap().slot_writes,
                4 * (4 - usize::from(rule.binds_next()))
            );
        }
    }
    Ok(())
}

#[test]
fn bounded_main_path_bypasses_reads_until_it_loses_coverage() -> Result<()> {
    let mut m = make(Mixer::Lag {
        window: 3,
        heads: 2,
        slots: 4,
    })
    .with_coverage_guard(true)?;
    for name in ["utility.bias", "verify.bias"] {
        m.weights.tensor_mut(name).unwrap().data_mut()[0] = 1.;
    }
    let model = Decoder::from_json(&m.to_json()?)?;
    let mut learned = model.session();
    let mut off = model.routed_session(Policy::Off)?;
    let mut all = model.routed_session(Policy::Always)?;
    for i in 0..14 {
        let a = learned.byte(i)?;
        let b = off.byte(i)?;
        let c = all.byte(i)?;
        let d = learned.decision().unwrap();
        if i <= 6 {
            assert_eq!(a, b);
            assert_eq!(d.slot_count, 0);
            assert_eq!(d.expected_gain, None);
        } else {
            assert_eq!(a, c);
            assert_eq!(d.slot_writes, if i == 7 { 28 } else { 4 });
        }
    }
    assert!(
        make(Mixer::Dual {
            groups: 2,
            slots: 3
        })
        .with_coverage_guard(true)
        .is_err()
    );
    Ok(())
}

#[test]
fn optional_attention_read_keeps_the_reference_backbone_exact() -> Result<()> {
    let control = make(Mixer::RelativeSlots { heads: 2, slots: 4 })
        .with_write_rule(WriteRule::Transition)?
        .with_reconstruction_reads(2)?;
    let batch = sample();
    let plain = control.training_graph(&batch, false)?;
    assert!(make(Mixer::Relative(2)).logits(&batch)? == *plain.tape.node_value(plain.logits));
    let mut trainer = control.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
    trainer.train_with_probe(&batch, b"0123456789", 0.003, Some(Utility::Hybrid))?;
    let model = Decoder::from_json(&trainer.decoder().to_json()?)?;
    let graph = model.graph(&batch)?;
    let scores = graph.tape.node_value(graph.logits);
    for (i, mode) in [Policy::Off, Policy::Always].into_iter().enumerate() {
        let result = model.routed(&batch, mode)?;
        for (j, row) in result.logits.data().chunks_exact(256).enumerate() {
            let at = 256 * (j * 2 + i);
            for (x, y) in row.iter().zip(&scores.data()[at..at + 256]) {
                assert!((x - y).abs() < 1e-11);
            }
        }
    }
    Ok(())
}

#[test]
fn prefix_router_matches_streaming_for_unsorted_queries_and_reset() -> Result<()> {
    let mode = Mixer::Dual {
        groups: 2,
        slots: 4,
    };
    let mut model = make(mode)
        .with_write_rule(WriteRule::Linked)?
        .with_context_router(true)?;
    assert!(make(Mixer::Relative(2)).with_context_router(true).is_err());
    let mut batch = sample();
    batch.positions = vec![4, 0, 2, 2, 1, 4];
    let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
    trainer.train_with_probe(&batch, b"0123456789ab", 0.003, Some(Utility::Hybrid))?;
    model = Decoder::from_json(&trainer.decoder().to_json()?)?;
    assert!(model.context_router());
    assert!(
        model.weights.tensor("utility.weight").unwrap().data()[6..]
            .iter()
            .any(|&x| x != 0.)
    );
    model.weights.tensor_mut("utility.bias").unwrap().data_mut()[0] = 1.;
    let graph = model.graph(&batch)?;
    let features = graph.tape.node_value(graph.features).data();
    let sums = routing::contexts(&graph, 6)?;
    let routed = model.routed(&batch, Policy::Learned { cost: 0. })?;
    for (i, decision) in routed.decisions.iter().enumerate() {
        for (name, n, actual) in [
            ("utility", 6, decision.expected_gain),
            ("verify", 12, decision.verified_gain),
        ] {
            let mut x = features[i * 12..i * 12 + n].to_vec();
            x.extend_from_slice(&sums[i * 6..i * 6 + 6]);
            let pred = routing::estimate(&model.weights, name, &x)?;
            assert!((pred - actual.unwrap()).abs() < 1e-11);
        }
    }
    let mut s = model.session();
    s.prefill_byte(17)?;
    s.prefill_byte(36)?;
    s.reset();
    assert_eq!(s.byte(b'q')?, model.session().byte(b'q')?);
    assert!(!model.with_context_router(false)?.context_router());
    Ok(())
}
#[test]
fn selecting_before_final_mlp_preserves_stream_logits_and_weight_gradients() -> Result<()> {
    for mode in ARMS {
        let model = make(mode);
        let mut b = sample();
        let dense = model.graph(&b)?;
        let selected = [4, 1, 3, 1];
        b.positions = selected.to_vec();
        let sparse = model.graph(&b)?;
        let expected = dense.tape.node_value(dense.logits).data();
        let got = sparse.tape.node_value(sparse.logits).data();
        let mut seed = vec![0.; expected.len()];
        let mut compact = vec![0.; got.len()];
        for i in 0..2 {
            let mut session = model.session();
            for patch in b.patches.as_ref().unwrap().data()[8 * i..8 * (i + 1)].chunks_exact(4) {
                session.prefill_patch(patch)?;
            }
            for &c in &b.text[3 * i..3 * i + 2] {
                session.prefill_byte(c)?;
            }
            let last = session.byte(b.text[3 * i + 2])?;
            for (j, &pos) in selected.iter().enumerate() {
                for k in 0..256 {
                    let a = (5 * i + pos) * 256 + k;
                    let x = (selected.len() * i + j) * 256 + k;
                    assert!((got[x] - expected[a]).abs() < 1e-12);
                    if pos == 4 {
                        assert!((got[x] - last[k]).abs() < 1e-12);
                    }
                    compact[x] = (x as f64).cos();
                    seed[a] += compact[x];
                }
            }
        }
        let a = dense.tape.backward(&[(dense.logits, seed)])?;
        let b = sparse.tape.backward(&[(sparse.logits, compact)])?;
        for (key, id) in &dense.params {
            let (x, y) = (&a[id.index()], &b[sparse.params[key].index()]);
            assert_eq!(x.is_some(), y.is_some());
            if let (Some(x), Some(y)) = (x, y) {
                for (u, v) in x.iter().zip(y) {
                    assert!((u - v).abs() < 1e-10, "{mode:?} {key}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn compact_gate_preserves_batched_stream_and_has_fewer_parameters() -> Result<()> {
    let arm = Mixer::Dual {
        groups: 2,
        slots: 4,
    };
    assert!(make(arm).compact_readout().is_err());
    let model = make(arm)
        .with_write_rule(WriteRule::Linked)?
        .with_reconstruction_reads(2)?;
    let original = model.parameters();
    let mut model = model.compact_readout()?;
    assert_eq!(original - model.parameters(), 6 * 7 + 5 * 13);
    let batch = sample();
    let labels = b"0123456789"
        .iter()
        .flat_map(|&x| [x, x])
        .collect::<Vec<_>>();
    let (_, grads) = model.graph(&batch)?.gradients(&labels)?;
    for (name, i) in [
        ("rec.gate.weight", 7),
        ("rec.out.weight", 17),
        ("rec.address.weight", 4),
        ("patch.weight", 3),
    ] {
        let mut loss = |offset| {
            model.weights.tensor_mut(name).unwrap().data_mut()[i] += offset;
            let loss = model.graph(&batch).unwrap().gradients(&labels).unwrap().0;
            model.weights.tensor_mut(name).unwrap().data_mut()[i] -= offset;
            loss
        };
        let g = (loss(1e-5) - loss(-1e-5)) / 2e-5;
        assert!(
            (g - grads[name][i]).abs() < 1e-7,
            "{name} {g} {}",
            grads[name][i]
        );
    }
    let model = Decoder::from_json(&model.with_context_router(true)?.to_json()?)?;
    assert!(model.is_compact());
    let scores = model.routed(&batch, Policy::Always)?;
    let graph = model.graph(&batch)?;
    for (i, r) in scores.logits.data().chunks_exact(256).enumerate() {
        let a = (2 * i + 1) * 256;
        for (x, y) in r
            .iter()
            .zip(&graph.tape.node_value(graph.logits).data()[a..a + 256])
        {
            assert!((x - y).abs() < 1e-11);
        }
    }
    assert!(model.with_write_rule(WriteRule::Transition).is_err());
    Ok(())
}

#[test]
fn carrying_normalized_channels_is_the_identity_value_ablation() -> Result<()> {
    let mut reference = make(Mixer::Dual {
        groups: 2,
        slots: 0,
    });
    let carry = make(Mixer::Carry {
        groups: 2,
        slots: 0,
    });
    assert_eq!(reference.parameters() - carry.parameters(), 2 * 6 * 7);
    for layer in 0..2 {
        let w = reference
            .weights
            .tensor_mut(&format!("{layer}.content.weight"))
            .unwrap()
            .data_mut();
        w.fill(0.);
        for i in 0..6 {
            w[i * 6 + i] = 1.;
        }
    }
    assert!(reference.logits(&sample())? == carry.logits(&sample())?);
    Ok(())
}

#[test]
fn first_linked_prefill_matches_incremental_writes_and_followup_steps() -> Result<()> {
    for compact in [false, true] {
        let mut model = Decoder::new(
            Config {
                mixer: Mixer::Dual {
                    groups: 2,
                    slots: 32,
                },
                width: 48,
                ff: 96,
                layers: 2,
                patch_width: 4,
                context: 128,
            },
            91,
        )?
        .with_write_rule(WriteRule::Linked)?
        .with_context_router(true)?
        .with_reconstruction_reads(2)?;
        if compact {
            model = model.compact_readout()?;
        }
        let mut eager = model.routed_session(Policy::Always)?;
        let mut lazy = model.routed_session(Policy::Always)?;
        for _ in 0..2 {
            lazy.reset();
            eager.reset();
            for _ in 0..3 {
                let patch = [0.1, -0.9, 0., 0.2];
                eager.patch(&patch)?;
                lazy.prefill_patch(&patch)?;
            }
            for i in 0..65 {
                let a = eager.byte(i)?;
                if i < 52 {
                    lazy.prefill_byte(i)?;
                    continue;
                }
                let b = lazy.byte(i)?;
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-11);
                }
                assert_eq!(lazy.cached_bytes(), eager.cached_bytes());
                assert_eq!(
                    lazy.decision().unwrap().slot_writes,
                    if i == 52 { 54 * 32 } else { 32 }
                );
            }
        }
    }
    Ok(())
}

#[test]
fn subset_attention_matches_dense_causal_gradients_across_batches() -> Result<()> {
    for mode in [Mixer::Transformer(3), Mixer::Relative(3)] {
        let model = Decoder::new(
            Config {
                mixer: mode,
                width: 24,
                ff: 48,
                layers: 2,
                patch_width: 4,
                context: 48,
            },
            91,
        )?;
        let mut b = Batch {
            size: 2,
            patches: None,
            text: (0..96).collect(),
            positions: (0..48).collect(),
        };
        let dense = model.graph(&b)?;
        b.positions = vec![47, 23, 0, 23];
        let sparse = model.graph(&b)?;
        let mut seed = vec![0.; 96 * 256];
        let delta = (0..8 * 256).map(|i| (i as f64).sin()).collect::<Vec<_>>();
        for (i, &v) in delta.iter().enumerate() {
            let row = (i / 256 / 4) * 48 + b.positions[i / 256 % 4];
            let j = row * 256 + i % 256;
            assert!(
                (dense.tape.node_value(dense.logits).data()[j]
                    - sparse.tape.node_value(sparse.logits).data()[i])
                    .abs()
                    < 1e-11
            );
            seed[j] += v;
        }
        let left = dense.tape.backward(&[(dense.logits, seed)])?;
        let right = sparse.tape.backward(&[(sparse.logits, delta)])?;
        for (name, id) in &dense.params {
            let (l, r) = (&left[id.index()], &right[sparse.params[name].index()]);
            assert_eq!(l.is_some(), r.is_some());
            if let (Some(a), Some(b)) = (l, r) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-9, "{mode:?} {name} {x} {y}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn projected_prefill_matches_all_single_steps_and_keeps_deferred_sources() -> Result<()> {
    for mixer in [
        Mixer::Bilinear {
            groups: 4,
            read_groups: 32,
            window: 7,
            slots: 12,
        },
        Mixer::Selective {
            groups: 4,
            read_groups: 32,
            window: 7,
            slots: 12,
        },
        Mixer::Filtered {
            groups: 4,
            window: 9,
            slots: 12,
        },
        Mixer::Transformer(4),
        Mixer::Relative(4),
        Mixer::RelativeSlots {
            heads: 4,
            slots: 12,
        },
        Mixer::Dual {
            groups: 4,
            slots: 12,
        },
        Mixer::Carry {
            groups: 4,
            slots: 12,
        },
        Mixer::Carry {
            groups: 4,
            slots: 0,
        },
        Mixer::Slots(2),
    ] {
        let mut model = Decoder::new(
            Config {
                mixer,
                width: 32,
                ff: 64,
                context: 160,
                layers: 3,
                patch_width: 8,
            },
            41,
        )?;
        if mixer.workspace().is_some() {
            model = model
                .with_write_rule(WriteRule::Linked)?
                .with_context_router(true)?
                .with_reconstruction_reads(2)?
                .compact_readout()?;
        }
        if mixer.filter_window().is_some() {
            for i in 0..3 {
                for (j, w) in model
                    .weights
                    .tensor_mut(&format!("{i}.filter.weight"))
                    .unwrap()
                    .data_mut()
                    .iter_mut()
                    .enumerate()
                {
                    *w = (j as f64).sin() * 0.1;
                }
            }
        }
        let inputs = (0..128).map(|i| (i * 17) as u8).collect::<Vec<_>>();
        let patches = (0..16).map(|i| (i as f64).sin()).collect::<Vec<_>>();
        for route in [Policy::Off, Policy::Always, Policy::Learned { cost: 0.1 }] {
            let init = || {
                if mixer.workspace().is_some() {
                    model.routed_session(route).unwrap()
                } else {
                    model.session()
                }
            };
            let mut bulk = init();
            for (p, n) in [(0, 8), (2, 6), (2, 12), (0, 64), (2, 125)] {
                bulk.reset();
                let mut single = init();
                let images = &patches[..8 * p];
                bulk.prefill(images, &inputs[..n])?;
                for row in images.chunks_exact(8) {
                    single.prefill_patch(row)?;
                }
                for &x in &inputs[..n] {
                    single.prefill_byte(x)?;
                }
                assert!(bulk.decision().is_none());
                assert_eq!(single.cached_bytes(), bulk.cached_bytes());
                for &id in b"xyz" {
                    for (a, b) in single.byte(id)?.iter().zip(bulk.byte(id)?) {
                        assert!((a - b).abs() < 1e-10, "{mixer:?} {n} {a} {b}");
                    }
                    assert_eq!(single.cached_bytes(), bulk.cached_bytes());
                    let route = |s: &Session<'_>| {
                        s.decision()
                            .map(|d| (d.slot_count, d.merged, d.slot_writes))
                    };
                    assert_eq!(route(&single), route(&bulk));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn prefill_validates_shape_order_and_remaining_budget_before_consuming() -> Result<()> {
    let d = make(Mixer::Carry {
        groups: 2,
        slots: 0,
    });
    let mut s = d.session();
    assert!(s.prefill(&[0.; 3], b"abc").is_err());
    assert!(s.prefill(&[f64::NAN; 4], b"abc").is_err());
    s.prefill(&[0.; 4], b"")?;
    s.prefill(&[0.; 4], b"12345678")?;
    assert!(s.prefill(&[0.; 4], b"").is_err());
    assert!(s.prefill(&[], b"1234567").is_err());
    s.prefill(&[], b"12345")?;
    assert!(s.byte(0).is_ok());
    assert!(s.byte(1).is_err());
    Ok(())
}

#[test]
fn concept_address_reuses_predictions_and_preserves_vjps() -> Result<()> {
    for mixer in [
        Mixer::Carry {
            groups: 2,
            slots: 4,
        },
        Mixer::RelativeSlots { heads: 2, slots: 4 },
    ] {
        assert!(make(mixer).with_concept_query(true).is_err());
        let model = make(mixer)
            .with_write_rule(WriteRule::Linked)?
            .with_reconstruction_reads(2)?
            .with_concept_query(true)?
            .compact_readout()?;
        let mut batch = sample();
        batch.positions = vec![4, 0, 2, 1, 4, 3];
        let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        trainer.train_with_probe(&batch, b"012345012345", 0.003, Some(Utility::Hybrid))?;
        let json = trainer.decoder().to_json()?;
        let model = Decoder::from_json(&json)?;
        assert!(model.concept_query());
        let mut snap: serde_json::Value = serde_json::from_str(&json).unwrap();
        snap["version"] = serde_json::json!(2);
        assert!(Decoder::from_json(&snap.to_string()).is_err());
        let graph = model.training_graph(&batch, true)?;
        let both = graph.tape.node_value(graph.logits);
        let local = model.concepts(&batch, 2, 3)?.unwrap();
        for (j, policy) in [Policy::Off, Policy::Always].into_iter().enumerate() {
            let out = model.routed(&batch, policy)?;
            for (i, (row, dec)) in out
                .logits
                .data()
                .chunks_exact(256)
                .zip(out.decisions)
                .enumerate()
            {
                let start = (i * 2 + j) * 256;
                for (u, v) in row.iter().zip(&both.data()[start..start + 256]) {
                    assert!((u - v).abs() < 1e-10, "{mixer:?} {u} {v}");
                }
                assert_eq!(
                    dec.concept,
                    (j == 1 && batch.positions[i % 6] > 2).then_some(local.ids[i] as u8)
                );
            }
        }
        let (_, grads) = graph.gradients(b"001122334455001122334455")?;
        for name in [
            "bytes",
            "rec.address.weight",
            "patch.weight",
            "rec.out.weight",
        ] {
            assert!(grads[name].iter().any(|g| g.abs() > 1e-9), "{name}");
        }
        assert!(model.with_write_rule(WriteRule::Gated).is_err());
    }
    Ok(())
}

#[test]
fn concept_is_demand_driven_and_never_written_as_evidence() -> Result<()> {
    let mixer = Mixer::Carry {
        groups: 2,
        slots: 4,
    };
    let model = make(mixer)
        .with_write_rule(WriteRule::Linked)?
        .with_concept_query(true)?;
    let mut s = model.routed_session(Policy::Always)?;
    let raw = (0..8).map(|i| (i as f64).cos()).collect::<Vec<_>>();
    s.prefill(&raw, b"12345678")?;
    let mut direct = model.routed_session(Policy::Off)?;
    direct.prefill(&raw, b"")?;
    let expected = concept::winner(&direct.byte(b'?')?);
    let x = s.byte(b'?')?;
    assert_eq!(s.decision().unwrap().concept, Some(expected));
    assert_eq!(s.decision().unwrap().slot_writes, 9 * 4);
    s.byte(b'l')?;
    assert_eq!(s.decision().unwrap().slot_writes, 4);
    s.reset();
    s.prefill(&[], b"12345678")?;
    s.byte(b'?')?;
    assert_eq!(s.decision().unwrap().concept, None);
    s.reset();
    for row in raw.chunks_exact(4) {
        s.prefill_patch(row)?;
    }
    for &byte in b"12345678" {
        s.prefill_byte(byte)?;
    }
    for (u, v) in x.iter().zip(s.byte(b'?')?) {
        assert!((u - v).abs() < 1e-10);
    }
    let mut s = model.session();
    s.prefill(&raw, b"12345678")?;
    s.byte(b'?')?;
    let decision = s.decision().unwrap();
    assert_eq!((decision.concept, decision.slot_count), (None, 0));
    Ok(())
}

#[test]
fn query_blend_matches_both_exits_in_train_and_stream_modes() -> Result<()> {
    let mixer = Mixer::Dual {
        groups: 2,
        slots: 8,
    };
    assert!(make(mixer).with_query_blend(1.).is_err());
    assert!(
        make(mixer)
            .with_write_rule(WriteRule::Linked)?
            .with_query_blend(f64::NAN)
            .is_err()
    );
    for blend in [0., 0.75, 1.] {
        for concept in [true, false] {
            let model = make(mixer)
                .with_write_rule(WriteRule::Linked)?
                .with_query_blend(blend)?
                .with_reconstruction_reads(2)?
                .with_concept_query(concept)?
                .compact_readout()?;
            let model = Decoder::from_json(&model.to_json()?)?;
            assert_eq!(model.query_blend(), blend);
            for positions in [vec![3, 4], vec![4, 1, 2, 3, 0], vec![1]] {
                let mut b = sample();
                b.positions = positions;
                let g = model.graph(&b)?;
                let f = g.tape.node_value(g.logits).data();
                let output = model.routed(&b, Policy::Always)?;
                for (i, row) in output.logits.data().chunks_exact(256).enumerate() {
                    let start = i * 512 + 256;
                    for (&x, &y) in row.iter().zip(&f[start..start + 256]) {
                        assert!((x - y).abs() < 1e-10, "{blend} {concept} {i} {x} {y}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn visual_hypothesis_and_explicit_byte_have_identical_linked_candidates() -> Result<()> {
    for mixer in [
        Mixer::Carry {
            groups: 2,
            slots: 8,
        },
        Mixer::RelativeSlots { heads: 2, slots: 8 },
    ] {
        let model = make(mixer)
            .with_write_rule(WriteRule::Linked)?
            .with_concept_query(true)?
            .with_query_blend(1.)?
            .with_text_evidence(true)?
            .with_reconstruction_reads(2)?
            .compact_readout()?;
        let model = Decoder::from_json(&model.to_json()?)?;
        let patches = (0..8).map(|i| (i as f64).cos()).collect::<Vec<_>>();
        for evidence in [&b"abc"[..], b"a0b1c2d3e4", b""] {
            let mut vis = model.routed_session(Policy::Always)?;
            let mut txt = model.routed_session(Policy::Always)?;
            let mut simple = model.routed_session(Policy::Off)?;
            simple.prefill(&patches, &[])?;
            let id = concept::winner(&simple.byte(b'?')?);
            vis.prefill(&patches, evidence)?;
            let scores = vis.byte(b'?')?;
            let dec = vis.decision().unwrap();
            assert_eq!(dec.slot_writes, evidence.len().saturating_sub(1) * 8);
            if !evidence.is_empty() {
                assert_eq!(dec.concept, Some(id));
                txt.prefill(&[], evidence)?;
                for (&a, b) in scores.iter().zip(txt.byte(id)?) {
                    assert!((a - b).abs() < 1e-11, "{a} {b}");
                }
            } else {
                assert_eq!(dec.concept, None);
            }
        }
        for b in [
            sample(),
            Batch {
                size: 2,
                text: vec![],
                patches: sample().patches,
                positions: vec![1, 0],
            },
        ] {
            let g = model.graph(&b)?;
            let both = g.tape.node_value(g.logits).data();
            let scores = model.routed(&b, Policy::Always)?;
            for (i, row) in scores.logits.data().chunks_exact(256).enumerate() {
                for (x, y) in row.iter().zip(&both[512 * i + 256..512 * i + 512]) {
                    assert!((x - y).abs() < 1e-10);
                }
            }
        }
        let mut model = model;
        model.weights.tensor_mut("utility.bias").unwrap().data_mut()[0] = 1.;
        let mut s = model.session();
        s.prefill(&patches, b"")?;
        for &x in b"a0" {
            s.byte(x)?;
            assert_eq!(s.decision().unwrap().slot_count, 0);
        }
        s.byte(b'?')?;
        assert_eq!(s.decision().unwrap().slot_writes, 8);
    }
    Ok(())
}

#[test]
fn past_text_router_matches_training_and_reuses_the_same_rule_for_images() -> Result<()> {
    for mixer in [
        Mixer::Carry {
            groups: 2,
            slots: 8,
        },
        Mixer::RelativeSlots { heads: 2, slots: 8 },
    ] {
        let base = make(mixer).with_write_rule(WriteRule::Linked)?;
        assert!(base.clone().with_evidence_router(true).is_err());
        let model = base
            .with_concept_query(true)?
            .with_query_blend(1.)?
            .with_text_evidence(true)?
            .with_evidence_router(true)?
            .with_reconstruction_reads(2)?
            .compact_readout()?
            .with_route_cost(0.1)?;
        assert!(model.clone().with_context_router(true).is_err());
        assert!(model.clone().with_text_evidence(false).is_err());
        let mut b = sample();
        b.positions = vec![4, 1, 3, 4, 0, 2];
        let mut trainer = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        trainer.train_with_probe(&b, b"0123456789ab", 0.003, Some(Utility::Hybrid))?;
        let snap = trainer.decoder().to_json()?;
        let mut model = Decoder::from_json(&snap)?;
        assert!(model.evidence_router());
        for name in ["utility", "verify"] {
            assert!(
                model
                    .weights
                    .tensor(&format!("{name}.weight"))
                    .unwrap()
                    .data()
                    .iter()
                    .any(|x| *x != 0.)
            );
            model
                .weights
                .tensor_mut(&format!("{name}.bias"))
                .unwrap()
                .data_mut()[0] = 1.;
        }
        let graph = model.graph(&b)?;
        let contexts = routing::contexts(&graph, 6)?;
        let features = graph.tape.node_value(graph.features).data();
        let actual = model.routed(&b, Policy::Learned { cost: 0.1 })?;
        for (i, dec) in actual.decisions.iter().enumerate() {
            let mut x = contexts[i * 6..i * 6 + 6].to_vec();
            if b.positions[i % b.positions.len()] < 4 {
                assert!(dec.expected_gain.is_none() && dec.slot_count == 0);
                if b.positions[i % b.positions.len()] <= 2 {
                    assert_eq!(x, vec![0.; 6]);
                }
                continue;
            }
            let pred = routing::estimate(&model.weights, "utility", &x)?;
            assert!((pred - dec.expected_gain.unwrap()).abs() < 1e-11);
            x.extend_from_slice(&features[i * 12 + 6..i * 12 + 12]);
            let verified = routing::estimate(&model.weights, "verify", &x)?;
            assert!((verified - dec.verified_gain.unwrap()).abs() < 1e-11);
        }
        let mut vis = model.session();
        let mut txt = model.session();
        for evidence in [&b"abc"[..], b"a0b1c2d3e4"] {
            vis.reset();
            txt.reset();
            vis.prefill(&b.patches.as_ref().unwrap().data()[..8], evidence)?;
            for &id in evidence {
                txt.prefill_byte(id)?;
            }
            let ans = vis.byte(b'?')?;
            let a = vis.decision().unwrap();
            let other = txt.byte(a.concept.unwrap())?;
            let z = txt.decision().unwrap();
            assert!(a.merged && z.merged);
            assert_eq!(a.expected_gain, z.expected_gain);
            assert!((a.verified_gain.unwrap() - z.verified_gain.unwrap()).abs() < 1e-11);
            assert!(ans.iter().zip(&other).all(|(x, y)| (x - y).abs() < 1e-11));
        }
    }
    Ok(())
}

#[test]
fn tied_lookup_and_head_share_one_gradient_and_optimizer_parameter() -> Result<()> {
    for mixer in [
        Mixer::Filtered {
            groups: 2,
            window: 4,
            slots: 0,
        },
        Mixer::Relative(2),
    ] {
        let mut ordinary = make(mixer);
        let bytes = ordinary.weights.tensor("bytes").unwrap().clone();
        *ordinary.weights.tensor_mut("head.weight").unwrap() = bytes;
        let tied = ordinary.clone().tie_embeddings();
        assert_eq!(tied.parameters() + 256 * 6, ordinary.parameters());
        let tied = Decoder::from_json(&tied.to_json()?)?;
        let b = sample();
        assert_eq!(ordinary.logits(&b)?, tied.logits(&b)?);
        assert_eq!(ordinary.session().byte(b'a')?, tied.session().byte(b'a')?);
        let (_, a) = ordinary.graph(&b)?.gradients(b"0123456789")?;
        let (_, z) = tied.graph(&b)?.gradients(b"0123456789")?;
        assert!(!z.contains_key("head.weight"));
        for (i, &v) in z["bytes"].iter().enumerate() {
            assert!((v - (a["bytes"][i] + a["head.weight"][i])).abs() < 1e-12);
        }
        let mut t = tied.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0.01, 1.)?)?;
        t.train(&b, b"0123456789", 0.002)?;
        assert!(t.decoder().tied_embeddings());
        assert_eq!(
            t.decoder().session().byte(1)?,
            Decoder::from_json(&t.decoder().to_json()?)?
                .session()
                .byte(1)?
        );
    }
    let base = make(Mixer::Carry {
        groups: 2,
        slots: 4,
    })
    .with_write_rule(WriteRule::Linked)?;
    let a = base.clone().tie_embeddings().compact_readout()?;
    let b = base.compact_readout()?.tie_embeddings();
    assert_eq!(a.to_json()?, b.to_json()?);
    Ok(())
}

#[test]
fn salient_slow_states_match_prefill_training_and_repeated_sessions() -> Result<()> {
    assert!(make(Mixer::Transformer(2)).with_salient_groups(1).is_err());
    for mix in [
        Mixer::Dual {
            groups: 4,
            slots: 0,
        },
        Mixer::Carry {
            groups: 4,
            slots: 0,
        },
        Mixer::Bilinear {
            groups: 4,
            read_groups: 8,
            window: 8,
            slots: 0,
        },
        Mixer::Selective {
            groups: 4,
            read_groups: 8,
            window: 8,
            slots: 0,
        },
        Mixer::Filtered {
            groups: 4,
            window: 8,
            slots: 0,
        },
    ] {
        let base = Decoder::new(
            Config {
                mixer: mix,
                width: 16,
                ff: 32,
                layers: 3,
                patch_width: 4,
                context: 64,
            },
            54,
        )?;
        assert!(base.clone().with_salient_groups(5).is_err());
        assert!(base.clone().with_ordered_writes(true).is_err());
        for (count, on) in [(1, false), (4, false), (1, true), (4, true)] {
            let model = base
                .clone()
                .with_salient_groups(count)?
                .with_ordered_writes(on)?;
            if on {
                assert!(model.clone().with_salient_groups(0).is_err());
            }
            assert_eq!(base.parameters(), model.parameters());
            let mut t = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
            let text: Vec<_> = (0..84).map(|i| (i * 127) as u8).collect();
            let b = Batch {
                size: 2,
                patches: None,
                text,
                positions: vec![41, 23, 6],
            };
            t.train(&b, b"abc123", 0.001)?;
            let model = Decoder::from_json(&t.decoder().to_json()?)?;
            assert_eq!(model.ordered_writes(), on);
            let scores = model.logits(&b)?;
            let mut state = model.session();
            let mut plain = base.session();
            assert_eq!(state.cached_scalars(), plain.cached_scalars() + 3 * count);
            for r in 0..2 {
                for (j, &i) in b.positions.iter().enumerate() {
                    state.reset();
                    plain.reset();
                    let row = &b.text[42 * r..42 * (r + 1)];
                    state.prefill(&[], &row[..i])?;
                    let actual = state.byte(row[i])?;
                    let start = (3 * r + j) * 256;
                    for (u, v) in scores.data()[start..start + 256].iter().zip(actual) {
                        assert!((u - v).abs() < 1e-10, "{mix:?} {count} {i} {u} {v}");
                    }
                }
            }
        }
    }
    Ok(())
}
#[test]
fn sparse_causal_filters_retain_order_across_prefill_wrap_and_snapshot() -> Result<()> {
    for mixer in [
        Mixer::Filtered {
            groups: 4,
            window: 4,
            slots: 0,
        },
        Mixer::Bilinear {
            groups: 4,
            read_groups: 8,
            window: 4,
            slots: 0,
        },
    ] {
        let base = Decoder::new(
            Config {
                mixer,
                width: 16,
                ff: 32,
                layers: 3,
                patch_width: 4,
                context: 64,
            },
            401,
        )?
        .with_salient_groups(3)?
        .with_ordered_writes(true)?;
        for lags in [
            vec![2, 1, 5, 6],
            vec![1, 2, 2, 3],
            vec![0, 1, 2, 4],
            vec![1, 2, 3, 64],
            vec![1, 2, 3],
        ] {
            assert!(base.clone().with_filter_lags(lags).is_err());
        }
        let model = base.with_filter_lags(vec![1, 3, 7, 16])?;
        let mut t = model.trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        let batch = Batch {
            size: 2,
            patches: None,
            text: (0..120).map(|i| (i * 29) as u8).collect(),
            positions: vec![0, 6, 16, 18, 35, 59],
        };
        t.train(&batch, b"abcdefghijkl", 0.003)?;
        let model = Decoder::from_json(&t.decoder().to_json()?)?;
        assert_eq!(model.filter_lags(), &[1, 3, 7, 16]);
        let scores = model.logits(&batch)?;
        let mut s = model.session();
        for (i, row) in batch.text.chunks_exact(60).enumerate() {
            for (j, &p) in batch.positions.iter().enumerate() {
                s.reset();
                s.prefill(&[], &row[..p])?;
                let actual = s.byte(row[p])?;
                let a = (batch.positions.len() * i + j) * 256;
                for (u, v) in scores.data()[a..a + 256].iter().zip(actual) {
                    assert!((u - v).abs() < 1e-10, "{i} {p} {u} {v}");
                }
            }
        }
    }
    Ok(())
}
