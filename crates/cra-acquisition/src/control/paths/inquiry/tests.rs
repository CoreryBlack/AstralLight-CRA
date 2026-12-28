use super::*;

#[test]
fn equal_values_do_not_identify_execution() -> Result<()> {
    let s = study(&mut World::A, 128, None)?;
    let p = s.predict("2+3+5")?;
    assert_eq!(p.answer, Some(Number::integer(10)));
    assert_eq!(p.graphs, 2);
    assert_ne!(p.example_graphs[0].root, p.example_graphs[1].root);
    assert!(s.predict("2+(3+5)").is_err());
    assert!(s.predict("2/0").is_err());
    Ok(())
}

#[test]
fn no_clamp_and_no_partial_contrast() -> Result<()> {
    let mut meter = Meter {
        teacher: &mut World::B,
        budget: 5,
        log: vec![],
    };
    assert!(
        meter
            .observe(
                "2+2",
                Some(Clamp {
                    position: 1,
                    value: 0
                })
            )
            .is_err()
    );
    assert!(meter.log.is_empty());
    let err = study(&mut examiner("D")?, 86, None)
        .err()
        .context("accepted short budget")?;
    assert!(err.to_string().contains("incomplete contrast"));
    Ok(())
}

#[test]
fn checker_rejects_a_plausible_but_wrong_response() -> Result<()> {
    let s = study(&mut examiner("D")?, 128, None)?;
    let check = &s.findings[0];
    let q = check.check_question.clone();
    let mut oracle = examiner("D")?;
    let actual = oracle.answer(&q)?.to_string();
    let fake = check
        .possible_checks
        .iter()
        .find(|v| **v != actual)
        .context("constant verifier")?;
    let (num, den) = fake.split_once('/').unwrap_or((fake, "1"));
    struct Tamper<T>(T, String, Number);
    impl<T: Teacher> Teacher for Tamper<T> {
        fn answer(&mut self, q: &str) -> Result<Number> {
            if q == self.1 {
                Ok(self.2)
            } else {
                self.0.answer(q)
            }
        }
    }
    let mut t = Tamper(oracle, q, Number::ratio(num.parse()?, den.parse()?)?);
    let err = study(&mut t, 128, None)
        .err()
        .context("incorrect check was accepted")?;
    assert!(err.to_string().contains("independent check failed"));
    Ok(())
}

#[test]
fn method_transfer_does_not_transfer_labels() -> Result<()> {
    let d = study(&mut examiner("D")?, 128, None)?;
    let e = study(&mut examiner("E")?, 128, Some(&d))?;
    assert!(e.findings.iter().any(|f| f.reused));
    assert!(e.findings.iter().all(|f| f.method.verifier.is_some()));
    assert_ne!(e.predict("2+3-5*7")?.answer, d.predict("2+3-5*7")?.answer);
    assert_eq!(e.predict("2+3-5*7")?.answer, Some(Number::integer(-30)));
    Ok(())
}

#[test]
fn matched_cost_and_retained_reference_graphs() -> Result<()> {
    let report = fixture()?;
    for k in ["A", "B", "C", "D", "E", "F"] {
        let r = &report["worlds"][k];
        let s = &r["study"];
        assert_eq!(s["calls"], r["literal_only"]["calls"]);
        assert_eq!(r["holdout"]["correct"], 128);
        assert_eq!(r["holdout"]["true_graph_retained"], 128);
        assert_eq!(r["addition"]["graphs"], 2);
        assert_eq!(s["initial"], 256);
        if matches!(k, "D" | "E" | "F") {
            assert_eq!(s["remaining"], 8);
            assert_eq!(r["literal_only"]["correct"], 111);
            assert_eq!(r["holdout"]["ambiguous_graphs"], 45);
            assert_eq!(
                s["remaining_local_disputes"],
                serde_json::json!(["++", "**"])
            );
        }
    }
    Ok(())
}
