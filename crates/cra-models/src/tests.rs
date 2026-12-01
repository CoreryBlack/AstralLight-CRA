use super::*;

pub(super) fn tiny() -> Config {
    Config {
        width: 8,
        heads: 2,
        ffn: 16,
        blocks: 4,
        vocab: 29,
        context: 9,
        selected: [1, 2, 4],
        relation: 3,
        slot_width: 4,
        slots: 3,
        shortlist: 3,
        pair_cap: 4,
        rounds: 2,
    }
}

pub(super) fn word(token: usize, segment: u32) -> Option<Input> {
    Some(Input { token, segment })
}

#[test]
fn three_arms_share_the_lm_boundary_and_loop_reuses_storage() {
    let models = Arm::ALL.map(|arm| Decoder::new(tiny(), arm, 42).unwrap());
    let [dense, looping, cra] = &models;
    assert_eq!(dense.parameter_count(), looping.parameter_count());
    assert!(cra.parameter_count() > dense.parameter_count());
    for (index, model) in models.iter().enumerate() {
        let names = model
            .tensor_inventory()
            .iter()
            .map(|t| t.name.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(names.len(), model.tensor_inventory().len());
        assert_eq!(
            names
                .iter()
                .filter(|name| name.starts_with("embedding."))
                .count(),
            1
        );
        let traces = model
            .forward(&[&[word(2, 0), word(1, 0), word(8, 0)]])
            .unwrap();
        assert_eq!(traces[0].iter().map(Vec::len).collect::<Vec<_>>(), [29; 3]);
        assert!(traces[0][2].iter().any(|x| x.abs() > 0.01));
        assert_eq!(model.embedding.row(2), dense.embedding.row(2));
        assert_eq!(model.blocks[0].gate.row(0), dense.blocks[0].gate.row(0));
        if index > 0 {
            assert_ne!(
                traces,
                dense
                    .forward(&[&[word(2, 0), word(1, 0), word(8, 0)]])
                    .unwrap()
            );
        }
    }
    assert_eq!(dense.stages().len(), 4);
    let executions = looping
        .stages()
        .iter()
        .map(|s| (s.block, s.execution))
        .collect::<Vec<_>>();
    assert_eq!(
        executions,
        [(1, 1), (1, 2), (2, 1), (2, 2), (3, 1), (4, 1), (4, 2)]
    );
    let selected = cra
        .stages()
        .iter()
        .filter(|s| s.attention == "cra_fixed")
        .map(|s| (s.block, s.attention_rounds, s.candidate_slots))
        .collect::<Vec<_>>();
    assert_eq!(selected, [(1, 2, 3), (2, 2, 3), (4, 2, 3)]);
}

#[test]
fn all_arms_preserve_prefixes_and_isolate_packed_segments_and_batches() {
    let original = [
        word(1, 5),
        None,
        word(2, 5),
        word(3, 6),
        word(4, 5),
        word(5, 5),
    ];
    let modified = [
        word(1, 5),
        None,
        word(2, 5),
        word(21, 6),
        word(4, 5),
        word(23, 5),
    ];
    let distractor = [word(9, 5), word(22, 5), word(7, 5)];
    for arm in Arm::ALL {
        let model = Decoder::new(tiny(), arm, 42).unwrap();
        let reference = model.forward(&[&original]).unwrap();
        let compared = model.forward(&[&distractor, &modified]).unwrap();
        for i in [0, 2, 4] {
            assert_eq!(reference[0][i], compared[1][i], "{arm:?} at row {i}");
        }
        assert_ne!(reference[0][3], compared[1][3]);
        assert_ne!(reference[0][5], compared[1][5]);
        assert_eq!(reference[0][1], vec![0.0; 29]);
        assert_eq!(
            reference[0][2],
            model.forward(&[&original[..3]]).unwrap()[0][2]
        );
        assert_eq!(
            model.forward(&[&[None, None]]).unwrap()[0],
            vec![vec![0.0; 29]; 2]
        );
    }
}

#[test]
fn causal_targets_follow_each_packed_segment_without_crossing_padding() {
    let first = [
        word(1, 5),
        None,
        word(2, 5),
        word(3, 6),
        word(4, 5),
        word(5, 5),
    ];
    let second = [word(7, 9), word(8, 9)];
    let refs = [first.as_slice(), second.as_slice()];
    let targets = CausalTargets::new(&refs, 29).unwrap();
    assert_eq!(
        targets.labels(),
        &[
            vec![Some(2), None, Some(4), None, Some(5), None],
            vec![Some(8), None],
        ]
    );
    assert_eq!(targets.labels().iter().flatten().flatten().count(), 4);

    let logits = targets
        .labels()
        .iter()
        .map(|sample| sample.iter().map(|_| vec![0.0; 29]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let loss = targets.loss(&logits).unwrap();
    assert_eq!(loss.supervised_tokens, 4);
    assert!((loss.mean() - (29.0_f64).ln()).abs() < 1e-12);

    let mut logits = logits;
    logits[0][1][4] = 1e250;
    logits[0][3][7] = -1e250;
    logits[1][1][3] = 1e250;
    assert_eq!(targets.loss(&logits).unwrap().nll_sum, loss.nll_sum);
}

#[test]
fn causal_loss_is_stable_and_rejects_unusable_batches() {
    let rows = [word(0, 1), word(1, 1)];
    let targets = CausalTargets::new(&[&rows], 2).unwrap();
    let tied = vec![vec![vec![1e250, 1e250], vec![0.0, 0.0]]];
    assert_eq!(targets.loss(&tied).unwrap().mean(), 2.0_f64.ln());
    let hard = vec![vec![vec![1_000.0, -1_000.0], vec![0.0, 0.0]]];
    assert_eq!(targets.loss(&hard).unwrap().mean(), 2_000.0);
    assert!(targets.loss(&[]).is_err());
    assert!(targets.loss(&[vec![vec![0.0, 0.0]]]).is_err());
    assert!(targets.loss(&[vec![vec![0.0], vec![0.0]]]).is_err());
    assert!(
        targets
            .loss(&[vec![vec![f64::NAN, 0.0], vec![0.0; 2]]])
            .is_err()
    );
    assert!(CausalTargets::new(&[&[word(0, 1), word(1, 2), None]], 2).is_err());
    assert!(CausalTargets::new(&[&[word(0, 1), word(2, 1)]], 2).is_err());
}

#[test]
fn all_arms_produce_a_finite_shared_causal_loss_with_padding_ignored() {
    let first = [word(1, 5), None, word(2, 5), word(3, 6), word(4, 5)];
    let second = [word(5, 7), word(6, 7), None];
    let refs = [first.as_slice(), second.as_slice()];
    let targets = CausalTargets::new(&refs, tiny().vocab).unwrap();
    assert_eq!(targets.labels().iter().flatten().flatten().count(), 3);
    for arm in Arm::ALL {
        let model = Decoder::new(tiny(), arm, 42).unwrap();
        let logits = model.forward(&refs).unwrap();
        let loss = targets.loss(&logits).unwrap();
        assert_eq!(loss.supervised_tokens, 3);
        assert!(loss.mean().is_finite());
        assert_eq!(logits[0][1], vec![0.0; tiny().vocab]);
        assert_eq!(logits[1][2], vec![0.0; tiny().vocab]);
    }
}

#[test]
fn all_arms_replay_the_same_packed_suffix_with_exact_cpu_losses() {
    let cfg = tiny();
    let packing = Packing {
        context: 4,
        rows_per_batch: 2,
        vocab: cfg.vocab,
    };
    let docs = [
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        vec![12, 13, 14],
        vec![15, 16],
        vec![18, 19, 20, 21],
    ];
    let mut original = PackedStream::new(&docs, packing, 42).unwrap();
    original.next_batch().unwrap();
    let wire = serde_json::to_vec(&original.checkpoint()).unwrap();
    let saved = serde_json::from_slice(&wire).unwrap();
    let expected = std::iter::from_fn(|| original.next_batch()).collect::<Vec<_>>();
    assert!(expected.len() > 1);
    for arm in Arm::ALL {
        let model = Decoder::new(cfg, arm, 42).unwrap();
        let mut restored = PackedStream::new(&docs, packing, 42).unwrap();
        restored.restore(&saved).unwrap();
        for batch in &expected {
            let replayed = restored.next_batch().unwrap();
            assert_eq!(batch, &replayed);
            let refs = batch.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let replay_refs = replayed.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let targets = CausalTargets::new(&refs, cfg.vocab).unwrap();
            let replay_targets = CausalTargets::new(&replay_refs, cfg.vocab).unwrap();
            assert_eq!(targets.labels(), replay_targets.labels());
            let run = targets.loss(&model.forward(&refs).unwrap()).unwrap();
            let replay = replay_targets
                .loss(&model.forward(&replay_refs).unwrap())
                .unwrap();
            assert_eq!(run.nll_sum.to_bits(), replay.nll_sum.to_bits());
            assert_eq!(run.supervised_tokens, replay.supervised_tokens);
        }
        assert!(restored.next_batch().is_none());
    }
}

#[test]
fn invalid_specifications_or_tokens_fail_before_model_execution() {
    for arm in Arm::ALL {
        let model = Decoder::new(tiny(), arm, 42).unwrap();
        assert!(model.forward(&[&[word(29, 5)]]).is_err());
        assert!(model.forward(&[&[None; 10]]).is_err());
        assert!(Decoder::new(Config { heads: 8, ..tiny() }, arm, 42).is_err());
        assert!(
            Decoder::new(
                Config {
                    selected: [1, 1, 3],
                    ..tiny()
                },
                arm,
                42
            )
            .is_err()
        );
    }
}
