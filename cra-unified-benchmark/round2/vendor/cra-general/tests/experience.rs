use cra_general::{
    CoreConfig, LmConfig, Mask, Tensor,
    core::{
        Batch, GeneralCra,
        experience::{Associations, Readout},
    },
    init_core, init_lm_with_layers,
    lm::{GeneralCraLm, TokenBatch},
};

fn model(layers: usize, rounds: usize, seed: u64) -> GeneralCraLm {
    let c = LmConfig::new(18, 8, 2, 2, 24).unwrap();
    GeneralCraLm::new_with_layers_and_rounds(
        c,
        init_lm_with_layers(&c, layers, seed).unwrap(),
        layers,
        rounds,
    )
    .unwrap()
}

#[test]
fn only_active_targets_consume_the_slot_message() {
    let c = CoreConfig::new(3, 4, 2, 2, 4).unwrap();
    let m = GeneralCra::new(c, init_core(&c, 71)).unwrap();
    let b = Batch::new(
        Tensor::from_vec(vec![1, 4, 3], (1..=12).map(|i| i as f64 / 11.).collect()).unwrap(),
        Some(Mask::new(vec![1, 4], vec![true, false, true, true]).unwrap()),
    );
    let old = m.forward_low_memory(&b, true).unwrap();
    let mut a = Tensor::zeros(vec![1, 4, 2, 4]).unwrap();
    a.data_mut()[8..16].fill(f64::NAN);
    assert_eq!(
        old.output(),
        m.forward_with_slot_message(&b, true, &a).unwrap().output()
    );
    a.data_mut()[24..].fill(0.7);
    let new = m.forward_with_slot_message(&b, true, &a).unwrap();
    assert_eq!(&old.output().data()[..9], &new.output().data()[..9]);
    assert_ne!(&old.output().data()[9..], &new.output().data()[9..]);
    for name in [
        "slot_state",
        "position_query",
        "pair_query",
        "pair_gate",
        "candidate_state",
    ] {
        assert_ne!(old.value(name), new.value(name), "{name}");
    }
    assert_eq!(old.value("address"), new.value("address"));
    assert!(new.value("experience").is_some());
    a.data_mut()[25] = f64::INFINITY;
    assert!(m.forward_with_slot_message(&b, true, &a).is_err());
    assert!(
        m.forward_with_slot_message(&b, true, &Tensor::zeros(vec![4, 2, 4]).unwrap())
            .is_err()
    );
}

#[test]
fn inferences_carry_no_evidence_and_receipts_can_be_delayed() {
    let m = model(1, 1, 11);
    let mut a = m.session(8).unwrap();
    let mut b = m.session(8).unwrap();
    let start = a.snapshot();
    let p = a.predict(&[1, 2, 3, 4]).unwrap();
    let original = p.output().clone();
    assert!(std::ptr::eq(p.prior(), p.output()));
    assert_eq!(a.predict(&[1, 2, 3, 4]).unwrap().output(), &original);
    assert_eq!(start, a.snapshot());
    assert!(b.observe(a.predict(&[1, 2, 3]).unwrap(), 1).is_err());
    assert_eq!(start, b.snapshot());
    assert!(a.observe(a.predict(&[3, 1]).unwrap(), 18).is_err());
    assert_eq!(start, a.snapshot());
    a.observe(a.predict(&[3, 1, 6, 2]).unwrap(), 4).unwrap();
    a.observe(p, 7).unwrap();
    assert_eq!(a.state().observations(), 2);
    let q = a.predict(&[1, 2, 3, 4]).unwrap();
    assert_eq!(q.prior(), &original);
    assert_ne!(q.output().slots, original.slots);
    assert_ne!(q.output().logits, original.logits);
    assert_eq!(
        original,
        a.predict_with_readout(&[1, 2, 3, 4], Readout::Off)
            .unwrap()
            .output()
            .clone()
    );
    assert_eq!(start, b.snapshot());
    assert_eq!(original, *b.predict(&[1, 2, 3, 4]).unwrap().output());
}

#[test]
fn old_lm_and_reloaded_inference_agree_for_cold_and_warm_reads() {
    for (layers, rounds) in [(1, 1), (1, 3), (2, 1), (2, 3)] {
        let m = model(layers, rounds, 37);
        let mut a = m.session(6).unwrap();
        assert!(a.predict(&[]).is_err());
        assert!(a.predict(&[1; 25]).is_err());
        assert!(a.predict(&[1, -1]).is_err());
        let before = a.snapshot().len();
        for input in [
            vec![1],
            vec![2, 4],
            vec![3, 6, 7, 2, 7],
            vec![8, 9, 8, 3, 2, 17],
        ] {
            let p = a.predict(&input).unwrap();
            let tokens = TokenBatch::from_i64(vec![1, input.len()], input.clone(), None).unwrap();
            let regular = m.forward_low_memory(&tokens).unwrap();
            assert_eq!(
                p.prior().logits,
                &regular.logits().data()[(input.len() - 1) * 18..]
            );
            assert_eq!(
                p.prior(),
                a.predict_with_readout(&input, Readout::Off)
                    .unwrap()
                    .output()
            );
            a.observe(p, input.len()).unwrap();
        }
        let raw = a.snapshot();
        assert_eq!(raw.len(), before);
        assert_eq!(raw.len(), a.state().stored_bytes());
        let b = m.resume_session(6, &raw).unwrap();
        let one = a.predict(&[1, 7, 3, 2, 6]).unwrap();
        let two = b.predict(&[1, 7, 3, 2, 6]).unwrap();
        assert_eq!(one.output(), two.output());
        assert_eq!(raw, b.snapshot());
        assert_ne!(one.prior().slots, one.output().slots);
        assert!(m.resume_session(5, &raw).is_err());
        assert!(model(layers, rounds, 38).resume_session(6, &raw).is_err());
        assert!(
            model(layers, rounds + 1, 37)
                .resume_session(6, &raw)
                .is_err()
        );
    }
}

#[test]
fn jointly_active_channels_form_different_recall_and_inert_channels_vanish() {
    let mut state = Associations::new(2, [1; 32]).unwrap();
    for _ in 0..5000 {
        state.observe([&[1., 0.], &[0., 1.]], &[0., 1.]).unwrap();
        state.observe([&[0., 1.], &[0., 1.]], &[1., 0.]).unwrap();
    }
    let q = [&[1., 0.][..], &[0., 1.][..]];
    assert!(state.cross_norms()[0] > 0.);
    assert_eq!(state.cross_norms()[1], 0.);
    assert_eq!(state.recall(q, 2, Readout::Second).unwrap(), [0.; 2]);
    assert_eq!(
        state.recall(q, 2, Readout::First).unwrap(),
        state.recall(q, 2, Readout::Both).unwrap()
    );
    let v = state.recall(q, 2, Readout::Both).unwrap();
    assert!(v[0] < 0. && v[1] > 0.);
    assert_eq!(state.observations(), 10_000);
    let bytes = state.snapshot();
    assert_eq!(
        Associations::restore(2, [1; 32], &bytes)
            .unwrap()
            .snapshot(),
        bytes
    );
    assert_eq!(
        bytes.len(),
        Associations::new(2, [1; 32]).unwrap().stored_bytes()
    );
}

#[test]
fn malformed_observations_and_snapshots_do_not_change_moments() {
    let mut x = Associations::new(3, [0; 32]).unwrap();
    let initial = x.snapshot();
    assert!(x.observe([&[2., 3.], &[1.]], &[f64::NAN]).is_err());
    assert!(x.observe([&[], &[1.]], &[0.]).is_err());
    assert_eq!(x.snapshot(), initial);
    assert!(Associations::restore(3, [0; 32], &[]).is_err());
    assert!(Associations::restore(3, [2; 32], &initial).is_err());
    for i in [0, 11, 27, 54, initial.len() - 1] {
        let mut bad = initial.clone();
        bad[i] ^= 1;
        assert!(Associations::restore(3, [0; 32], &bad).is_err());
    }
    assert!(Associations::new(usize::MAX, [0; 32]).is_err());
}

#[test]
fn field_addresses_survive_compression_without_reinforcing_a_preview() {
    let m = model(2, 2, 283);
    let mut a = m.session(6).unwrap();
    let mut b = m.session(6).unwrap();
    let initial = a.snapshot();
    let cues = [
        vec![12, 1, 2],
        vec![12, 2, 1],
        vec![12, 1, 2],
        vec![12, 10, 7],
    ];
    let p = a.predict_fields(&cues, &[14, 1, 15]).unwrap();
    let mut reversed = cues.clone();
    reversed.swap(0, 1);
    let q = a.predict_fields(&reversed, &[14, 1, 15]).unwrap();
    assert_ne!(p.output().slots, q.output().slots);
    assert_eq!(p.output().field_agenda().unwrap().weights().len(), 4);
    assert_eq!(*p.output().source_mass.last().unwrap(), 0.);
    assert!((p.output().source_mass.iter().sum::<f64>() - 1.).abs() < 1e-10);
    assert!(p.output().agenda(&[0..2, 1..3]).is_err());
    assert!(p.output().agenda(&[0..1, 4..5]).is_err());
    assert!(a.predict_fields(&[vec![]], &[1]).is_err());
    assert!(a.predict_fields(&[vec![-1]], &[1]).is_err());
    assert!(a.predict_fields(&[vec![1]], &[18]).is_err());
    assert!(a.predict_fields(&cues, &[]).is_err());
    assert!(a.predict_fields(&vec![vec![0]; 24], &[2]).is_err());
    assert!(a.predict_fields(&[vec![1; 500]], &[3]).is_ok());
    assert_eq!(initial, a.snapshot());
    assert!(a.observe_sequence(q, &[-1]).is_err());
    assert_eq!(initial, a.snapshot());
    a.observe_sequence(p, &[1, 2]).unwrap();
    b.observe_sequence(b.predict_fields(&cues, &[14, 1, 15]).unwrap(), &[2, 1])
        .unwrap();
    assert_ne!(a.snapshot(), b.snapshot());
    assert_eq!(a.state().observations(), 1);
}
