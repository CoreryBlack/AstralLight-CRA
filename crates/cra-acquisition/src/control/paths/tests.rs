use super::*;

#[test]
fn intervention_identifies_occurrence_not_dispatch_time() -> Result<()> {
    let mut left = Lab::Standard(World::A);
    let mut right = Lab::Standard(World::C);
    let q = "2+3+5";
    assert_eq!(left.observe(q, None)?, right.observe(q, None)?);
    for (position, x, y) in [(1, 7, 2), (2, 2, 4)] {
        let c = Some(Clamp { position, value: 2 });
        assert_eq!(left.observe(q, c)?, Number::integer(x));
        assert_eq!(right.observe(q, c)?, Number::integer(y));
    }
    let e = Expression::parse("(2+3)*(5+7)")?;
    assert_eq!(
        Graph::from_order(&e, &[1, 3, 2])?,
        Graph::from_order(&e, &[3, 1, 2])?
    );
    Ok(())
}
#[test]
fn no_observability_or_budget_no_controller() -> Result<()> {
    let mut lab = Lab::Cycle;
    let dry = discover(&mut lab, SEED, 128, false)?;
    assert_eq!(dry.unresolved, 12);
    assert_eq!(dry.interventions, 0);
    assert!(dry.controller().is_err());
    assert!(discover(&mut lab, SEED, 1, true).is_err());
    Ok(())
}
#[test]
fn dishonest_single_clamp_is_rejected() {
    struct Fault;
    impl Environment for Fault {
        fn observe(&mut self, q: &str, c: Option<Clamp>) -> Result<Number> {
            let world = if q == "2*3*5" && c.is_some_and(|x| x.position == 1) {
                World::C
            } else {
                World::A
            };
            Lab::Standard(world).observe(q, c)
        }
    }
    assert!(
        discover(&mut Fault, SEED, 128, true)
            .unwrap_err()
            .to_string()
            .contains("contradictory intervention")
    );
}
#[test]
fn replay_rejects_altered_predictions() -> Result<()> {
    let lesson = discover(&mut Lab::Contest, SEED, 128, true)?;
    let mut archive = Archive {
        seed: SEED.into(),
        evidence: lesson.evidence,
    };
    archive.evidence[0].predictions.swap(0, 1);
    archive.evidence[0].predictions[1] = "wrong".into();
    assert!(archive.replay().is_err());
    Ok(())
}
#[test]
fn transfer_without_world_labels() -> Result<()> {
    let lesson = discover(&mut Lab::Hybrid, "17/11*7-5+3", 128, true)?;
    let c = lesson.controller()?;
    assert_eq!(c.solve("8+5-3*2")?.answer, Number::integer(7));
    assert_eq!(c.solve("2*3+5-7")?.answer, Number::integer(4));
    assert!(c.solve("2/(1-1)").is_err());
    let subset = discover(&mut Lab::Cycle, "2+3*5", 128, true)?;
    assert!(subset.controller()?.solve("4-2+1").is_err());
    Ok(())
}
#[test]
fn all_worlds_and_structural_holdouts() -> Result<()> {
    let report = fixture()?;
    for k in ["A", "B", "C", "D", "E", "F"] {
        let row = &report["worlds"][k];
        let h = &row["holdout"];
        assert_eq!(h["answers"], 256);
        assert_eq!(h["graphs"], 256);
        assert_eq!(h["verified_clamps"], 896);
        if matches!(k, "D" | "E" | "F") {
            assert_eq!(row["v6"]["including_clamps"], 0);
            assert_eq!(
                row["lesson"]["continue_after_win"]
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
        } else {
            assert_eq!(row["targeted"]["remaining"].as_array().unwrap().len(), 1);
            assert_eq!(row["v6"]["including_clamps"], 1);
        }
    }
    Ok(())
}

#[test]
fn longer_composition_can_veto_locally_consistent_feedback() {
    struct Drift;
    impl Environment for Drift {
        fn observe(&mut self, q: &str, c: Option<Clamp>) -> Result<Number> {
            if Expression::parse(q)?.ops.len() > 3 && c.is_some() {
                return Ok(Number::integer(123456));
            }
            Lab::Cycle.observe(q, c)
        }
    }
    assert!(
        discover(&mut Drift, SEED, 128, true)
            .unwrap_err()
            .to_string()
            .contains("dependency prediction contradicted")
    );
}
