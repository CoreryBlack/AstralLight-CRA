use super::*;

fn fixture() -> (Vec<Prior>, Vec<Observation>) {
    let mut bank = vec![];
    let mut obs = vec![];
    for id in 0..4 {
        let mut r = [[0.; 32]; 4];
        for j in 0..4 {
            r[j][id * 4 + j] = 1.;
        }
        bank.push(Prior {
            key: [1, 0, id as i64],
            read: r,
            change: r,
            base: 1.,
            then: 2.,
            feedback: 1 + id as i64,
        });
        obs.push(Observation {
            id,
            delta: [[0.; 32]; 4],
            raw: 2.,
            emitted: Some(2),
            feedback: 1 + id as i64,
        });
    }
    (bank, obs)
}
#[test]
fn no_change_does_not_vote_for_channel_zero() {
    let (bank, obs) = fixture();
    let t = state::State::new(&bank, &obs);
    assert!(t.v.iter().all(|v| v.is_finite()));
    assert_eq!(t.winner(), None);
    assert_eq!(t.target(&[None; 2]), [0., 0.]);
}
#[test]
fn delayed_agreement_is_stricter_than_good_rank() {
    let (bank, mut obs) = fixture();
    obs[0].delta[0][13] = 3.;
    let t = state::State::new(&bank, &obs);
    assert_eq!(t.winner(), Some(13));
    assert_eq!(t.target(&[Some(13); 2]), [1., 1.]);
    assert_eq!(t.target(&[Some(13), Some(t.order[1])]), [0.75, 0.]);
}
#[test]
fn observation_is_not_an_injection_label() {
    let (_, obs) = fixture();
    let mut v = serde_json::to_value(&obs[0]).unwrap();
    v["row"] = json!(13);
    assert!(serde_json::from_value::<Observation>(v).is_err());
    let mut m = json!({"lottery":1,"ids":[0,1],"initial":obs[..2]});
    assert!(serde_json::from_value::<Start>(m.clone()).is_ok());
    m["condition"] = json!("growth");
    assert!(serde_json::from_value::<Start>(m).is_err());
}
#[test]
fn history_control_does_not_see_current_outcomes() {
    let (bank, mut obs) = fixture();
    let describe = |obs: &[Observation], prior| {
        state::Context::new(&bank, &obs[..2]).describe(
            3,
            &state::State::new(&bank, &obs[..2]),
            prior,
        )
    };
    let masked = describe(&obs, true);
    let full = describe(&obs, false);
    obs[3].delta[0][13] = 3.;
    assert_eq!(describe(&obs, false), full);
    obs[0].delta[0][13] = 3.;
    obs[1].emitted = None;
    assert_eq!(describe(&obs, true), masked);
    assert_ne!(describe(&obs, false), full);
}
