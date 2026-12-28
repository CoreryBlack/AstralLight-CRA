use super::*;
fn probe(a: &str, b: &str) -> Probe {
    Probe {
        expression: "x".into(),
        predictions: vec![a.into(), b.into()],
    }
}
fn panel() -> Panel {
    let probes = vec![
        probe("1", "2"),
        probe("3", "4"),
        probe("5", "6"),
        probe("7", "7"),
        probe("8", "8"),
    ];
    let readings = (0..2)
        .map(|i| probes.iter().map(|p| p.predictions[i].clone()).collect())
        .collect();
    Panel {
        probes,
        readings,
        future: vec![probe("10", "12")],
        answers: vec![vec!["10".into()], vec!["12".into()]],
    }
}
#[test]
fn derive_from_outcomes_and_refuse_conflicting_evidence() -> Result<()> {
    let p = panel();
    let plans = vec![
        vec![3],
        vec![0],
        vec![0, 1],
        vec![0, 1, 2],
        vec![0, 1, 3],
        vec![0, 2, 3, 4],
    ];
    let clean = evaluate(&p, &plans, false);
    let initial = derive(&clean, false)?;
    assert_eq!(initial.threshold, 2);
    let mut noisy = evaluate(&p, &plans, true);
    assert!(alias(&noisy).is_some());
    assert!(derive(&noisy, false).is_err());
    let rule = derive(&noisy, true)?;
    // Two rows yield one pair: all three outer reductions coincide.
    assert!(matches!(
        rule.feature,
        Feature::Compare {
            axis: Axis::Rows,
            equal: false,
            inner: Reduction::Sum,
            outer: Reduction::Sum
        }
    ));
    assert_eq!(rule.threshold, 3);
    assert!(noisy.iter().all(|c| rule.accepts(&c.profile) == c.success));
    noisy.push(Case {
        profile: noisy[3].profile.clone(),
        success: false,
    });
    assert!(derive(&noisy, true).is_err());
    assert!(derive(&[], true).is_err());
    Ok(())
}
#[test]
fn no_credit_for_a_wrong_future_or_an_indistinguishable_history() {
    let mut p = panel();
    let attempts = refine(&p, vec![0], true, 5);
    assert_eq!(attempts.len(), 3);
    assert!(attempts.last().unwrap().outcome.passes());
    p.answers[0][0] = "100".into();
    assert!(!assess(&p, &vec![0, 1, 2], false).passes());
    p.readings[1] = p.readings[0].clone();
    assert_eq!(experience::indistinguishable(&p), vec![(0, 1)]);
    assert!(experience::invent(&p, &BTreeSet::new()).is_err());
}
#[test]
fn no_invention_without_failure() {
    assert!(experience::invent(&panel(), &BTreeSet::new()).is_err());
    let p = panel();
    let outcomes = evaluate(&p, &[vec![3], vec![0]], false);
    let rule = derive(&outcomes, false).unwrap();
    assert!(select(rule, std::iter::once(outcomes[0].profile.clone())).is_err());
}
#[test]
fn costs_and_limits_are_visible() {
    let p = panel();
    let trace = refine(&p, vec![0], true, 2);
    assert_eq!(trace.last().unwrap().plan.len(), 2);
    assert!(!trace.last().unwrap().outcome.passes());
    assert_eq!(
        nearest(&p.probes, &[0, 1], &["1".into(), "4".into()]),
        vec![0, 1]
    );
}

// Make sure the published rule is actually used by the answer-only reader.
#[test]
fn cold_reader_with_one_replaced_answer_and_unknown_channel() -> Result<()> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../experiments/verification");
    let dir = data.join("cra-math-inquiry-v8");
    let book = data.join("cra-math-revision-v9/book.json");
    struct Channel(usize, bool);
    impl Teacher for Channel {
        fn answer(&mut self, q: &str) -> Result<Number> {
            self.0 += 1;
            if self.1 {
                return Ok(Number::integer(999999));
            }
            let mut lab = examiner(if self.0 == 1 { "A" } else { "D" })?;
            lab.answer(q)
        }
    }
    let mut noisy = Channel(0, false);
    let result = apply(&dir, &book, &mut noisy, "2+3-5*7")?;
    assert_eq!(noisy.0, 5);
    assert_eq!(result["differences"], 1);
    assert_eq!(result["prediction"]["answer"], "0");
    assert!(
        apply(&dir, &book, &mut Channel(0, true), "2+3-5*7")
            .unwrap_err()
            .to_string()
            .contains("ambiguous")
    );
    Ok(())
}
