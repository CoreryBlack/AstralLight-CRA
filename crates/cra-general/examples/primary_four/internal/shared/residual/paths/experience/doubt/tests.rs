use super::*;
fn fixture() -> (Vec<Prior>, Vec<Observation>) {
    let mut bank = vec![];
    let mut obs = vec![];
    for i in 0..8 {
        // Intentionally ill-conditioned and exactly repeated slot vectors.
        let r = [std::array::from_fn(|j| 0.1 + (j + i) as f64 * 0.01); 4];
        bank.push(Prior {
            key: [1, 0, i as i64],
            read: r,
            change: r,
            base: 1.,
            then: 2.,
            feedback: 1 + i as i64,
        });
        obs.push(Observation {
            id: i,
            delta: [[0.; 32]; 4],
            raw: 2.,
            emitted: Some(2),
            feedback: 1 + i as i64,
        });
    }
    (bank, obs)
}
#[test]
fn all_views_abstain_on_zero_or_tied_change() {
    let (bank, mut obs) = fixture();
    for view in views::library() {
        assert_eq!(view.measure(&bank, &obs).first(), None);
    }
    for o in &mut obs {
        o.delta[1][4] = 0.8;
        o.delta[1][5] = 0.8;
    }
    let v = views::library()[0].measure(&bank, &obs);
    assert_eq!(v.first(), None);
    assert_eq!(v.gap(), 0.);
}
#[test]
fn later_panel_can_contradict_or_supply_no_evidence() {
    let (bank, mut obs) = fixture();
    let no_history = vec![None; 8];
    assert!(matches!(
        study::panel(&bank, &obs, &no_history).0,
        study::Target::Ambiguous
    ));
    let history = vec![Some([[0.; 32]; 4]); 8];
    assert!(matches!(
        study::panel(&bank, &obs, &history).0,
        study::Target::Quiet
    ));
    obs[1].delta[0][17] = 0.1;
    assert!(matches!(
        study::panel(&bank, &obs, &history).0,
        study::Target::Different(17)
    ));
    obs[0].delta[1][12] = 0.1;
    assert!(matches!(
        study::panel(&bank, &obs, &history).0,
        study::Target::Ambiguous
    ));
}
#[test]
fn current_window_does_not_supply_its_own_reference() {
    let (bank, obs) = fixture();
    let past = (0..4)
        .map(|i| {
            let mut real = obs.clone();
            real[2].delta[1][17] = if i % 2 == 0 { 7. } else { 3. };
            learn::Past {
                ids: vec![],
                real,
                later: vec![],
                lottery: 0,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(study::reference(&bank, &past, 0)[2].unwrap()[1][17], 3.);
    assert_eq!(study::reference(&bank, &past, 1)[2].unwrap()[1][17], 7.);
}
#[test]
fn precommitted_contrast_is_signed_and_rejects_another_question() {
    let (mut bank, mut obs) = fixture();
    // Add an input direction outside the span of the prefix. A redundant
    // measurement need not distinguish the two hypotheses.
    bank[6].read[2][14] += 1.;
    let state = State::new(&bank, &obs[..4]);
    let reading = views::library()[0].measure(&bank, &obs[..4]);
    let plan = probe::Plan::new(&bank, &obs[..4], &state, &reading, 0.1, 3);
    let (t, _) = plan.propose(6);
    assert!(plan.volume(6).is_finite());
    assert!(t.observe(&obs[7]).is_err());
    assert_eq!(t.observe(&obs[6]).unwrap(), 0.);
    obs[6].delta[t.slot][t.axes[1]] = 5.;
    assert_eq!(plan.propose(6).0, t);
    assert!(t.observe(&obs[6]).unwrap() > 0.);
    let mut flipped = t;
    flipped.axes.reverse();
    flipped.predictions.reverse();
    assert_eq!(
        flipped.observe(&obs[6]).unwrap(),
        -t.observe(&obs[6]).unwrap()
    );
}
#[test]
fn streak_resets_after_a_reversal() {
    assert_eq!(study::streak(&[7, 7, 7, 3, 3]), 2);
    assert_eq!(study::streak(&[7, 7, 7]), 3);
    assert_eq!(study::streak(&[]), 0);
}
