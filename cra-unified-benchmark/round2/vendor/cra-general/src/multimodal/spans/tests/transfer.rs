use super::*;

fn fitted() -> Result<Decoder> {
    let mut m = reusable()?
        .with_span_grouping(true)?
        .with_role_writes(true)?
        .with_flexible_spans(true)?
        .with_route_cost(0.2)?;
    let p = m.spans.as_mut().unwrap();
    for _ in 0..64 {
        for (input, keys) in [(b"xe1yf2zg3", b"efg"), (b"xk1yl2zm3", b"klm")] {
            for &q in keys {
                observe(p, &batch(input, q), 0.7, 1);
            }
        }
    }
    Ok(m)
}

#[test]
fn independent_variable_roles_preserve_order_and_use_only_key_positions() -> Result<()> {
    let m = fitted()?;
    let p = m.spans.as_ref().unwrap();
    for (bytes, reordered) in [(b"keekkkmgllml", true), (b"keemglkkklml", false)] {
        let plan = p.transfer(bytes).unwrap();
        assert_eq!(plan.stages(), 2);
        assert_eq!(plan.reordered(bytes), reordered);
        let (i, a, role, prototype) = plan.select(b'g', 0).unwrap();
        assert_eq!(a, b"keemgl");
        assert_eq!(role.keys().collect::<Vec<_>>(), [1, 4]);
        assert_eq!(prototype, 9);
        assert!(plan.select(b'e', 1 << i).is_none());
        assert!(plan.select(b'x', 0).is_none());
        let (_, b, _, _) = plan.select(b'k', 1 << i).unwrap();
        assert_eq!(b, b"kkklml");
    }
    let plan = p.transfer(b"keekkklml").unwrap();
    assert_eq!(plan.stages(), 2);
    assert_eq!(plan.select(b'e', 0).unwrap().1, b"kee");
    assert_eq!(plan.select(b'm', 0).unwrap().1, b"kkklml");
    for prefix in [b"".as_slice(), b"kaakkklml", b"keekkkl", &b"kee".repeat(13)] {
        assert!(p.transfer(prefix).is_none());
    }
    Ok(())
}

#[test]
fn conflict_blocks_learned_merge_even_after_prefill_and_round_trip() -> Result<()> {
    let trained = fitted()?;
    let snapshot = trained.to_json()?;
    let m = Decoder::from_json(&snapshot)?;
    assert!(m.flexible_spans());
    assert_eq!(snapshot, m.to_json()?);
    for bytes in [b"xe1ye2", b"xf1yg2"] {
        let input = batch(bytes, b'e');
        let off = m.routed(&input, Policy::Off)?;
        let mut state = m.session();
        state.prefill(&[], bytes)?;
        check(&state.byte(b'e')?, off.logits.data());
        let d = state.decision().unwrap();
        assert!(d.ambiguous && d.transferred && !d.merged);
        assert_eq!((d.reads, d.slot_writes, d.slot_count), (0, 0, 0));
        let forced = m.routed(&input, Policy::Always)?;
        assert!(forced.decisions[0].merged && forced.decisions[0].reads > 0);
        state.reset();
        for &id in b"xe1yg2" {
            state.byte(id)?;
        }
        let scores = state.byte(b'e')?;
        let d = state.decision().unwrap();
        assert!(d.transferred && d.merged && !d.ambiguous);
        assert_eq!((d.selected_links, d.slot_writes, d.segments), (2, 16, 1));
        let mut bulk = m.session();
        bulk.prefill(&[], b"xe1yg2")?;
        check(&scores, &bulk.byte(b'e')?);
    }
    assert!(model()?.with_flexible_spans(true).is_err());
    assert!(!m.clone().with_role_writes(false)?.flexible_spans());
    assert!(!m.clone().with_span_grouping(false)?.flexible_spans());
    let mut corrupt: serde_json::Value = serde_json::from_str(&snapshot).unwrap();
    assert_eq!(corrupt["version"], 12);
    corrupt["spans"]["sparse"] = serde_json::json!(false);
    assert!(Decoder::from_json(&corrupt.to_string()).is_err());
    Ok(())
}

#[test]
fn gain_transfer_respects_threshold_and_verifier() -> Result<()> {
    let mut m = fitted()?.with_role_prior(true)?;
    m.weights
        .tensor_mut("utility.bias")
        .unwrap()
        .data_mut()
        .fill(-1.);
    let m = Decoder::from_json(&m.to_json()?)?;
    let act = |m: &Decoder, e: &[u8]| -> Result<Decision> {
        let mut s = m.session();
        s.prefill(&[], e)?;
        s.byte(b'e')?;
        Ok(s.decision().unwrap())
    };
    let prefix = b"xe1yf2zg3";
    assert!(act(&m, prefix)?.merged);
    assert!(act(&m, b"xe1yf2")?.merged);
    assert_eq!(act(&m, b"xg1yf2")?.slot_count, 0);
    assert_eq!(act(&m, b"xe1yf2zh3")?.slot_count, 0);
    assert_eq!(
        act(&m.clone().with_role_prior(false)?, prefix)?.slot_count,
        0
    );
    assert_eq!(act(&m.clone().with_route_cost(0.9)?, prefix)?.slot_count, 0);
    assert!(!m.clone().with_role_writes(false)?.role_prior());
    let mut veto = m;
    veto.weights
        .tensor_mut("verify.bias")
        .unwrap()
        .data_mut()
        .fill(-1.);
    let d = act(&veto, prefix)?;
    assert!(d.reads > 0 && d.role_gain.unwrap() > 0.5 && !d.merged);
    Ok(())
}

#[test]
fn conflicts_are_local_to_the_queried_predecessor() -> Result<()> {
    let m = fitted()?;
    let p = m.spans.as_ref().unwrap();
    for prefix in [b"xe1yf2ze1", b"xe1yf2zf3"] {
        let plan = p.transfer(prefix).unwrap();
        assert_eq!(plan.select(b'e', 0).unwrap().1, prefix);
        assert_eq!(plan.select(b'f', 0).is_some(), prefix[7] == b'e');
        assert!(plan.select(b'g', 0).is_none());
        let mut state = m.session();
        state.prefill(&[], prefix)?;
        state.byte(b'e')?;
        let d = state.decision().unwrap();
        assert!(d.transferred && !d.ambiguous && d.merged);
        assert_eq!(d.selected_links, 3);
    }
    Ok(())
}

fn deferred_model(mixer: Mixer, accept: bool) -> Result<Decoder> {
    let fitted = fitted()?;
    let config = Config {
        mixer,
        ..fitted.config()
    };
    let mut m = Decoder::new(config, 77)?
        .with_write_rule(WriteRule::Linked)?
        .with_text_evidence(true)?
        .with_evidence_router(true)?
        .with_query_blend(1.)?
        .with_reconstruction_reads(2)?
        .with_concept_query(true)?
        .with_suffix_window(32)?
        .with_route_cost(0.2)?
        .restore_profile(fitted.spans)?
        .with_role_prior(true)?;
    if matches!(mixer, Mixer::Filtered { .. }) {
        m = m.with_salient_groups(1)?;
        m.weights
            .tensor_mut("0.filter.weight")
            .unwrap()
            .data_mut()
            .fill(0.15);
    }
    m.weights.tensor_mut("head.bias").unwrap().data_mut()[b'e' as usize] = 100.;
    m.weights
        .tensor_mut("utility.weight")
        .unwrap()
        .data_mut()
        .fill(0.);
    m.weights
        .tensor_mut("utility.bias")
        .unwrap()
        .data_mut()
        .fill(-1.);
    m.weights
        .tensor_mut("verify.weight")
        .unwrap()
        .data_mut()
        .fill(0.);
    m.weights
        .tensor_mut("verify.bias")
        .unwrap()
        .data_mut()
        .fill(if accept { 1. } else { -1. });
    Ok(m)
}

#[test]
fn deferred_read_does_not_materialize_unused_fast_and_slow_memories() -> Result<()> {
    let m = deferred_model(
        Mixer::Carry {
            groups: 2,
            slots: 8,
        },
        true,
    )?;
    let mut s = m.session();
    for _ in 0..2 {
        assert_eq!(s.cached_scalars(), 0);
        s.prefill(&[], b"xe1yf2zg3")?;
        // Only the running sum of source embeddings is live.
        assert_eq!(s.cached_scalars(), m.config.width);
        s.byte(b'e')?;
        assert_eq!(s.deferred_rows(), 10);
        s.byte(b'a')?;
        assert_eq!(s.deferred_rows(), 0);
        assert!(s.cached_scalars() >= m.config.layers * 2 * m.config.width);
        s.reset();
    }
    Ok(())
}

#[test]
fn deferred_and_eager_are_identical_on_visual_rejection_and_continuation() -> Result<()> {
    for mixer in [
        Mixer::Filtered {
            groups: 2,
            slots: 8,
            window: 5,
        },
        Mixer::RelativeSlots { heads: 2, slots: 8 },
        Mixer::Carry {
            groups: 2,
            slots: 8,
        },
    ] {
        for accept in [false, true] {
            let m = deferred_model(mixer, accept)?;
            let mut lazy = m.session();
            let mut eager = m.session();
            for (images, prefix, q, valid) in [
                (0, b"xe1yf2zg3".as_slice(), b'e', true),
                (0, b"xe1yf2zg3", b'X', false),
                (1, b"xe1yf2zg3", b'X', true),
                (2, b"xe1yf2ze4", b'X', false),
                (0, b"keekkklml", b'k', true),
                (0, b"keekkklml", b'e', false),
            ] {
                for extra in [false, true] {
                    lazy.reset();
                    eager.reset();
                    let x = vec![0.33; images * 4];
                    assert_eq!(lazy.deferred_rows(), 0);
                    lazy.prefill(&x, prefix)?;
                    eager.prefill_eager(&x, prefix)?;
                    let n = prefix.len() + images;
                    assert_eq!(lazy.deferred_rows(), n);
                    assert_eq!(eager.deferred_rows(), 0);
                    if extra {
                        for s in [&mut lazy, &mut eager] {
                            s.prefill(&[], b".?")?;
                        }
                        assert_eq!(lazy.deferred_rows(), 0);
                    }
                    assert_eq!(lazy.byte(q)?, eager.byte(q)?);
                    assert_eq!(lazy.decision(), eager.decision());
                    if !extra {
                        assert_eq!(
                            lazy.deferred_rows(),
                            if accept && valid { n + 1 } else { 0 }
                        );
                        if !valid {
                            assert!(lazy.decision().unwrap().ambiguous);
                        }
                    }
                    assert!(lazy.prefill_patch(&[0.1; 4]).is_err());
                    for &id in b"abcde" {
                        assert_eq!(lazy.byte(id)?, eager.byte(id)?);
                        assert_eq!(lazy.decision(), eager.decision());
                        assert_eq!(lazy.deferred_rows(), 0);
                        assert_eq!(lazy.cached_bytes(), eager.cached_bytes());
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn reset_drops_pending_backbone_and_no_defer_for_forced_or_overflow() -> Result<()> {
    let m = deferred_model(
        Mixer::Carry {
            groups: 2,
            slots: 8,
        },
        true,
    )?;
    let mut s = m.session();
    let input = b"xe1yf2zg3";
    for consume in [false, true] {
        s.prefill(&[], input)?;
        if consume {
            s.byte(b'e')?;
        }
        assert!(s.deferred_rows() > 0);
        s.reset();
        assert_eq!(s.byte(b't')?, m.session().byte(b't')?);
        s.reset();
    }
    for policy in [
        Policy::Always,
        Policy::Off,
        Policy::Checked,
        Policy::Learned { cost: 1. },
    ] {
        let mut state = m.routed_session(policy)?;
        state.prefill(&[], input)?;
        assert_eq!(state.deferred_rows(), 0);
    }
    s.prefill(&[], &input.repeat(5))?;
    assert_eq!(s.deferred_rows(), 0);
    Ok(())
}

#[test]
fn direct_update_equals_gradient_of_only_the_reconstructed_exit() -> Result<()> {
    let b = Batch {
        size: 2,
        patches: None,
        text: b"xe1yf2zg3exf3yg2ze1g".to_vec(),
        positions: vec![9],
    };
    for tied in [false, true] {
        let mut m = fitted()?.with_role_prior(true)?.with_suffix_window(32)?;
        if tied {
            m = m.tie_embeddings();
        }
        let depth = m.spans.as_ref().unwrap().direct_depth(&m, &b).unwrap();
        assert_eq!(depth, 2);
        let single = m.update_graph(&b, Exit::Reconstruction(depth))?;
        let full = m.training_graph(&b, true)?;
        let both = full.tape.node_value(full.logits).data();
        let direct = single.tape.node_value(single.logits).data();
        for (a, row) in direct.chunks_exact(256).zip(both.chunks_exact(512)) {
            check(a, &row[256..]);
        }
        let (loss, grads) = single.gradients(b"12")?;
        let mut seed = loss::loss_seed(both, b"x1x2", &[], 0.)?.1;
        for row in seed.chunks_exact_mut(512) {
            row[..256].fill(0.);
            for x in &mut row[256..] {
                *x *= 2.;
            }
        }
        let reference =
            full.tape
                .backward_retaining(full.logits, seed, full.params.values().copied())?;
        for (name, id) in full.params {
            let values = &grads[&name];
            if let Some(v) = &reference[id.index()] {
                for (a, b) in values.iter().zip(v) {
                    assert!((a - b).abs() < 1e-10, "{name}");
                }
            } else {
                assert!(values.iter().all(|&g| g == 0.));
            }
        }
        assert!(grads["0.expand.weight"].iter().all(|v| *v == 0.));
        assert!(grads["position"].iter().all(|v| *v == 0.));
        assert!(grads["rec.out.weight"].iter().any(|v| *v != 0.));
        let mut t = m
            .clone()
            .trainer(AdamWConfig::new(0.9, 0.98, 1e-8, 0., 1.)?)?;
        let update = |t: &mut Trainer, b: &Batch, y: &[u8]| {
            t.try_train_reconstruction(b, y, 0.001, PairLoss::default())
        };
        assert!(update(&mut t, &b, b"0").is_err());
        assert!(update(&mut t, &batch(b"xe1yf2ze2", b'e'), b"0")?.is_none());
        assert!(update(&mut t, &batch(b"xe1yf2zg3", b'x'), b"0")?.is_none());
        assert!(update(&mut t, &batch(b"xe1yf2", b'e'), b"0")?.is_none());
        assert_eq!(m.to_json()?, t.decoder().to_json()?);
        let result = update(&mut t, &b, b"12")?.unwrap();
        assert_eq!((result.links, result.reads), (6, 4));
        assert_eq!(loss, result.loss);
        assert!(t.last_probe().is_none());
        assert_eq!(m.suffix, t.decoder().suffix);
        assert_eq!(m.spans, t.decoder().spans);
        assert_ne!(m.to_json()?, t.decoder().to_json()?);
    }
    Ok(())
}

#[test]
fn verified_feedback_rebases_positions_only_for_the_generated_winner() -> Result<()> {
    let prefix = b"xe1yf2zg3";
    for accept in [true, false] {
        for enable in [true, false] {
            let mut m = deferred_model(Mixer::RelativeSlots { heads: 2, slots: 8 }, accept)?
                .with_continuation(enable);
            if let Some(history) = &mut m.continuation {
                history.observe(vec![(b'e', true); 64], 7);
            }
            let m = Decoder::from_json(&m.to_json()?)?;
            for (input, use_feedback) in [(b'e', true), (b'e', false), (b'x', true)] {
                let mut s = m.session();
                s.prefill(&[], prefix)?;
                let first = s.byte(b'e')?;
                assert_eq!(concept::winner(&first), b'e');
                assert_eq!(
                    s.decision().unwrap().continuation,
                    (accept && enable).then_some(b'e')
                );
                let rebase = enable && accept && use_feedback && input == b'e';
                let output = if use_feedback {
                    s.feedback(input)?
                } else {
                    s.byte(input)?
                };
                assert_eq!(s.feedback_count(), usize::from(rebase));
                assert_eq!(s.deferred_rows(), if rebase { 10 } else { 0 });
                let mut reference = m.session();
                if !rebase {
                    reference.prefill_eager(&[], prefix)?;
                    reference.byte(b'e')?;
                }
                assert_eq!(reference.byte(input)?, output);
                assert_eq!(reference.feedback(b'x')?, s.feedback(b'x')?);
                // The new position basis must not reset context accounting.
                s.prefill(&[], &vec![0; m.config().context - 12])?;
                assert!(s.feedback(b'e').is_err());
                assert!(s.prefill(&[], b"x").is_err());
                s.reset();
                assert_eq!(s.deferred_rows(), 0);
                assert_eq!(s.feedback_count(), 0);
                assert_eq!(s.feedback(b'e')?, m.session().byte(b'e')?);
            }
            let mut s = m.session();
            s.prefill(&[], prefix)?;
            s.byte(b'e')?;
            s.prefill_byte(b' ')?;
            assert_eq!(s.decision(), None);
            s.feedback(b'e')?;
            assert_eq!(s.feedback_count(), 0);
            let mut off = m.routed_session(Policy::Off)?;
            off.prefill(&[], prefix)?;
            off.byte(b'e')?;
            off.feedback(b'e')?;
            assert_eq!(off.feedback_count(), 0);
        }
    }
    Ok(())
}

#[test]
fn supported_routes_retire_invalid_prefixes_without_firing_or_growing_history() -> Result<()> {
    let mut m = deferred_model(
        Mixer::Filtered {
            groups: 2,
            slots: 8,
            window: 5,
        },
        true,
    )?
    .with_supported_routes(true)?;
    // A strong positive prior in the neural router must not bypass an
    // unsupported prefix. The Always control remains unconditional.
    m.weights
        .tensor_mut("utility.bias")
        .unwrap()
        .data_mut()
        .fill(1.);
    let m = Decoder::from_json(&m.to_json()?)?;
    assert!(m.supported_routes());
    assert!(!m.clone().with_role_prior(false)?.supported_routes());
    assert!(!m.clone().with_role_writes(false)?.supported_routes());
    assert!(fitted()?.with_supported_routes(true).is_err());
    for split in [0, 1, 2, 3, 9, 12, 24, 36] {
        let prefix = vec![b'X'; 36];
        let mut s = m.session();
        let mut off = m.routed_session(Policy::Off)?;
        for part in [&prefix[..split], &prefix[split..]] {
            s.prefill(&[], part)?;
            off.prefill(&[], part)?;
        }
        assert_eq!(s.cached_bytes(), off.cached_bytes());
        for id in 0..16 {
            assert_eq!(s.byte(id)?, off.byte(id)?);
            assert_eq!(s.decision().unwrap(), Decision::default());
            assert_eq!(s.cached_bytes(), off.cached_bytes());
        }
        s.reset();
        s.prefill(&[], b"xe1yf2zg3")?;
        s.byte(b'e')?;
        assert!(s.decision().unwrap().merged);
        assert_eq!(s.deferred_rows(), 10);
    }
    let mut forced = m.routed_session(Policy::Always)?;
    forced.prefill(&[], b"XYZXYP")?;
    forced.byte(b'P')?;
    assert_eq!(forced.decision().unwrap().slot_count, 8);
    Ok(())
}

#[test]
fn prefix_viability_keeps_every_learned_interpretation_until_a_true_mismatch() -> Result<()> {
    let m = deferred_model(Mixer::RelativeSlots { heads: 2, slots: 8 }, true)?
        .with_supported_routes(true)?;
    let p = m.spans.as_ref().unwrap();
    for prefix in [
        b"xe1yf2zg3".as_slice(),
        b"keekkkmgllml",
        b"keekkklml",
        b"xe1",
        b"xe2yg3",
        b"xe1yf2ze3",
    ] {
        assert!(p.transfer(prefix).is_some());
        for k in 0..=prefix.len() {
            let mask = p.advance(u32::MAX, &[], &prefix[..k]);
            assert_ne!(p.advance(mask, &prefix[..k], &prefix[k..]), 0);
            let mut eager = m.session();
            let mut chunk = m.session();
            eager.prefill_eager(&[], prefix)?;
            chunk.prefill(&[], &prefix[..k])?;
            chunk.prefill(&[], &prefix[k..])?;
            for q in [b'e', b'g', b'z', b'3', b'5'] {
                // Different chunk boundaries select GEMM or GEMV for the
                // same causal rows. Check scores and exact discrete behavior.
                let a = chunk.byte(q)?;
                let b = eager.byte(q)?;
                check(&a, &b);
                assert_eq!(concept::winner(&a), concept::winner(&b));
                assert_eq!(chunk.decision(), eager.decision());
            }
        }
    }
    Ok(())
}

fn alphabet_model() -> Result<Decoder> {
    let mut m = model()?
        .with_span_grouping(true)?
        .with_role_writes(true)?
        .with_flexible_spans(true)?
        .with_role_prior(true)?
        .with_supported_routes(true)?
        .with_role_renaming(true)?
        .with_anonymous_chains(true)?
        .with_route_cost(0.2)?;
    let p = m.spans.as_mut().unwrap();
    // The only training pattern consists of three independent links.
    for _ in 0..64 {
        for &q in b"ABC" {
            observe(p, &batch(b"A1B2C3", q), 0.9, 1);
        }
    }
    m.weights.tensor_mut("verify.bias").unwrap().data_mut()[0] = 1.;
    m.weights
        .tensor_mut("verify.weight")
        .unwrap()
        .data_mut()
        .fill(0.);
    m.weights.tensor_mut("head.bias").unwrap().data_mut()[b'1' as usize] = 100.;
    Ok(m)
}

#[test]
fn alphabet_mapping_is_independent_of_pairs_and_permutations_preserve_all_logits() -> Result<()> {
    let m = alphabet_model()?;
    let p = m.spans.as_ref().unwrap();
    assert!(p.transfer(b"QYRX SZ").is_none());
    let a = p.transfer(b"QYRXSZ").unwrap();
    let b = p.transfer(b"SYQXRZ").unwrap();
    let scores: Vec<f64> = (0..256).map(|v| v as f64).collect();
    let decoded = a.permutations[0].decode(&scores);
    assert_eq!(decoded, b.permutations[0].decode(&scores));
    let mut sorted = decoded.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(sorted, scores);
    let mut source = m.session();
    source.prefill(&[], b"A2B1C3")?;
    let expect = a.permutations[0].decode(&source.byte(b'A')?);
    let mut s = m.session();
    s.prefill(&[], b"QYRXSZ")?;
    let got = s.byte(b'Q')?;
    assert_eq!(got, expect);
    assert!(s.decision().unwrap().renamed);
    // The artificially biased neural head wins, even against the actual
    // relation Q->Y. An answer lookup would incorrectly pass this check.
    assert_eq!(concept::winner(&got), b'X');
    assert_eq!(s.deferred_rows(), 7);
    Ok(())
}

#[test]
fn anonymous_levels_use_predicted_addresses_and_abstain_on_broken_interpretations() -> Result<()> {
    let m = alphabet_model()?;
    let reloaded = Decoder::from_json(&m.to_json()?)?;
    assert_eq!(m.spans, reloaded.spans);
    let prefix = b"aXQbcZSbRa";
    assert!(m.spans.as_ref().unwrap().transfer(prefix).is_none());
    let prefix = b"aXQbcZScRabY";
    let disabled = m.clone().with_anonymous_chains(false)?;
    assert!(disabled.spans.as_ref().unwrap().transfer(prefix).is_none());
    assert!(!m.clone().with_role_prior(false)?.anonymous_chains());
    assert!(!m.clone().with_role_renaming(false)?.anonymous_chains());
    let p = m.spans.as_ref().unwrap();
    for broken in [
        b"QbRaScaXbYdZ",
        b"QbQaScaXbYcZ",
        b"QbRaScaQbRcS",
        b"AbRaScaXbYcZ",
    ] {
        assert!(p.transfer(broken).is_none());
    }
    for split in 0..=prefix.len() {
        let mut s = m.session();
        s.prefill(&[], &prefix[..split])?;
        s.prefill(&[], &prefix[split..])?;
        let got = s.byte(b'Q')?;
        let d = s.decision().unwrap();
        assert!(d.transferred && d.renamed && d.merged);
        assert_eq!(
            (d.intermediate, d.segments, d.reads, d.selected_links),
            (1, 2, 4, 6)
        );
        assert_eq!(concept::winner(&got), b'X');
    }
    let mut wrong = m.clone();
    wrong.weights.tensor_mut("head.bias").unwrap().data_mut()[b'!' as usize] = 200.;
    let mut s = wrong.session();
    s.prefill(&[], prefix)?;
    s.byte(b'Q')?;
    let d = s.decision().unwrap();
    assert!(d.ambiguous && !d.merged);
    assert_eq!((d.intermediate, d.reads), (1, 2));
    assert_eq!(s.deferred_rows(), 0);
    Ok(())
}

#[test]
fn dense_background_blocks_accidental_patterns_and_survives_restore() -> Result<()> {
    let mut m = alphabet_model()?;
    let p = m.spans.as_mut().unwrap();
    let row = b"QXRYSZ";
    assert!(p.transfer(row).is_some());
    p.observe_background(&row.repeat(1024));
    assert!(p.transfer(row).is_none());
    assert!(p.transfer(b"abcdxy").is_some());
    assert!(p.transfer(b"A1B2C3").is_some());
    let v = m.to_json()?;
    let restored = Decoder::from_json(&v)?;
    assert_eq!(restored.spans, m.spans);
    let mut bad: serde_json::Value = serde_json::from_str(&v).unwrap();
    bad["spans"]["layouts"]["6"]["alphabet"]["units"] = serde_json::json!(200);
    assert!(Decoder::from_json(&bad.to_string()).is_err());
    assert!(
        m.clone()
            .with_role_renaming(false)?
            .spans
            .as_ref()
            .unwrap()
            .background
            .is_empty()
    );
    Ok(())
}
