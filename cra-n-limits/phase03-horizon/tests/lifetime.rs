//! State continuity, temporal firewall, branch equivalence, negative controls.
use cra_structure::Any;
use cra_structure::discover::{evolution::*, network::Graph, policy::Arm, *};
fn cold() -> Plastic {
    Plastic::new(
        Family::Prior,
        67,
        Some(Graph::new(Arm::Locked.anchor().unwrap(), 99)),
    )
}
fn tasks() -> Vec<Episode> {
    (0..160u32)
        .map(|n| {
            let query = Query {
                context: (n % 2) as u8,
                frames: (0..4)
                    .map(|t| [((n + 3 * t) % 5) as u8, ((n * 3 + 2 * t) % 7) as u8])
                    .collect(),
            };
            let observed = query.frames.iter().map(|x| x[0] ^ x[1]).collect();
            Episode { query, observed }
        })
        .collect()
}
fn bytes(x: &impl serde::Serialize) -> Vec<u8> {
    bincode::serialize(x).unwrap()
}
#[test]
fn pause_resume_preserves_all_gradients_and_age() -> Any<()> {
    let data = Evidence::from(&tasks());
    let mut a = cold();
    advance(&mut a, &data, 7, false, 0.003)?;
    let now = State::save(&a);
    let mut b = now.load()?;
    assert_eq!(bytes(&now), bytes(&State::save(&b)));
    assert_eq!(
        advance(&mut a, &data, 5, false, 0.003)?,
        advance(&mut b, &data, 5, false, 0.003)?
    );
    assert_eq!(bytes(&State::save(&a)), bytes(&State::save(&b)));
    Ok(())
}
fn decide(mode: Method, corrupt: bool) -> Any<(State, Record, History)> {
    let x = tasks();
    let q = |a: usize, b: usize| x[a..b].iter().map(|e| e.query.clone()).collect::<Vec<_>>();
    let y = |a: usize, b: usize| {
        x[a..b]
            .iter()
            .map(|e| e.observed.clone())
            .collect::<Vec<_>>()
    };
    let mut h = History::default();
    let p = Preview::start(
        State::save(&cold()),
        &x[..112],
        &q(112, 128),
        346,
        0,
        3,
        false,
        0.003,
    )?;
    let d = p.select(&h, mode, &y(112, 128));
    let called = d.decision.called;
    let f = d.continue_learning(&x[..128], &q(128, 160), 6, 0.003)?;
    let chosen = bytes(&f.states()[called as usize]);
    let mut labels = y(128, 160);
    if corrupt {
        labels = f.future[1].predictions.clone();
    }
    let (state, record) = f.settle(&mut h, &labels);
    assert_eq!(bytes(&state), chosen);
    assert_eq!((state.age, state.clock), (9, 9));
    Ok((state, record, h))
}
#[test]
fn changing_feedback_after_commit_does_not_rewrite_the_decision() -> Any<()> {
    let (a, first, _) = decide(Method::Learned, false)?;
    let (b, second, _) = decide(Method::Learned, true)?;
    assert_eq!(bytes(&a), bytes(&b));
    assert_eq!(bytes(&first.decision), bytes(&second.decision));
    assert_eq!(bytes(&first.future), bytes(&second.future));
    assert_ne!(first.later, second.later);
    Ok(())
}
#[test]
fn rejected_edit_does_not_reset_or_leak() -> Any<()> {
    let (a, _, _) = decide(Method::Stay, false)?;
    let mut b = cold();
    let x = tasks();
    advance(&mut b, &Evidence::from(&x[..112]), 3, false, 0.003)?;
    advance(&mut b, &Evidence::from(&x[..128]), 6, false, 0.003)?;
    assert_eq!(bytes(&a), bytes(&State::save(&b)));
    Ok(())
}
#[test]
fn unopened_predictions_do_not_influence_policy_and_opening_can_reverse_a_choice() -> Any<()> {
    let mut h = History::default();
    let mut x = [0; 18];
    x[0] = 1;
    x[1] = 1;
    let v = h.predict(x, 1, Method::Learned, true);
    let yes = Mark {
        whole: 1,
        symbols: 1,
    };
    let no = Mark::default();
    h.remember(
        Method::Learned,
        x,
        &v,
        [no, yes],
        1,
        [no, yes],
        1,
        false,
        false,
    );
    let before = bytes(&h);
    let mut d = DelayedUse::default();
    d.escrow([
        vec![vec![1], vec![1], vec![1]],
        vec![vec![2], vec![2], vec![2]],
    ]);
    assert!(h.predict(x, 1, Method::Learned, true).called);
    assert_eq!(bytes(&h), before);
    let r = d.release(&mut h, &[vec![1], vec![1], vec![1]], Method::Learned);
    assert_eq!((r[0].before, r[0].after), (1, -1));
    assert!(!h.predict(x, 1, Method::Learned, true).called);
    assert!(d.empty());
    Ok(())
}
#[test]
fn changing_later_question_list_cannot_affect_the_active_trajectory() -> Any<()> {
    let x = tasks();
    let q: Vec<_> = x.iter().map(|e| e.query.clone()).collect();
    let y: Vec<_> = x.iter().map(|e| e.observed.clone()).collect();
    let mut h = History::default();
    let p = Preview::start(
        State::save(&cold()),
        &x[..80],
        &q[80..96],
        123,
        0,
        3,
        false,
        0.003,
    )?;
    let d = p.select(&h, Method::Learned, &y[80..96]);
    let f = d.continue_learning(&x[..96], &q[96..128], 4, 0.003)?;
    let prior = bytes(f.states());
    let a = f.project(&x[..96], &q[128..])?;
    let reversed: Vec<_> = q[128..].iter().cloned().rev().collect();
    let mut b = f.project(&x[..96], &reversed)?;
    b[0].reverse();
    b[1].reverse();
    assert_eq!(a, b);
    assert_eq!(prior, bytes(f.states()));
    let (_, r) = f.settle(&mut h, &y[96..128]);
    assert!(!r.adopt);
    assert_eq!(r.resulting_age, 7);
    Ok(())
}

#[test]
fn absent_relations_do_not_advance_or_corrupt_the_individual() {
    for locked in [false, true] {
        let mut m = cold();
        let saved = bytes(&State::save(&m));
        let mut data = Evidence::from(&tasks());
        assert!(!data.immediate.is_empty());
        data.history.clear();
        let err = advance(&mut m, &data, 1, locked, 0.003).unwrap_err();
        assert!(format!("{err:?}").contains("no identifiable transitions"));
        assert_eq!(saved, bytes(&State::save(&m)));
    }
}
