use super::*;
use serde_json::{Value, json};
pub fn examiner(key: &str) -> Result<impl Teacher> {
    struct Answers(Lab);
    impl Teacher for Answers {
        fn answer(&mut self, q: &str) -> Result<Number> {
            self.0.observe(q, None)
        }
    }
    Ok(Answers(Lab::named(key)?))
}
// Matched-call baseline. Repeat only substitutions in unresolved pairs.
// No context synthesis; this branch cannot influence the active arm.
fn literal_only(key: &str, s: &Study) -> Result<Vec<Candidate>> {
    let mut meter = Meter {
        teacher: &mut examiner(key)?,
        budget: s.calls,
        log: vec![],
    };
    let local = discover(&mut meter, SEED, s.calls, false)?;
    ensure!(meter.log == s.transcript[..s.local_calls], "baseline drift");
    let models = search::expand(&local.controller);
    for i in 0..s.calls - s.local_calls {
        let pair = s.initial_local_disputes[i % s.initial_local_disputes.len()].as_bytes();
        let q = format!("{}{}41{}17", 53 + i, pair[0] as char, pair[1] as char);
        let y = meter.ask(&q)?;
        ensure!(
            search::consensus(&models, &q)?.answer == Some(y),
            "literal-only arm separates candidates"
        );
    }
    Ok(models)
}
pub fn fixture() -> Result<Value> {
    let mut out = BTreeMap::new();
    let mut prior = None;
    for key in ["D", "E", "F", "A", "B", "C"] {
        let mut env = examiner(key)?;
        let s = study(&mut env, 256, None)?;
        let baseline = literal_only(key, &s)?;
        let mut before_right = 0;
        let mut before_ambiguous = 0;
        let mut covered = 0;
        let mut right = 0;
        let mut uncertain = 0;
        let mut ambiguous = 0;
        for a in OPS {
            for b in OPS {
                for c in OPS {
                    for q in [format!("37{a}13{b}7{c}3"), format!("43{a}17{b}11{c}5+13*2")] {
                        ensure!(
                            !s.transcript.iter().any(|r| r.expression == q),
                            "reused evaluation"
                        );
                        let p = s.predict(&q)?;
                        let (truth, oracle) = Lab::named(key)?.evaluate(&q, None)?;
                        let old = search::consensus(&baseline, &q)?;
                        before_right += usize::from(old.answer == Some(truth));
                        before_ambiguous += usize::from(old.graphs > 1);
                        let (graphs, _) = search::graphs(&s.models, &Expression::parse(&q)?)?;
                        covered += usize::from(graphs.contains(&oracle));
                        ambiguous += usize::from(p.graphs > 1);
                        uncertain += usize::from(p.answer.is_none());
                        right += usize::from(p.answer == Some(truth));
                    }
                }
            }
        }
        let mut row = json!({"study":s,"literal_only":{"calls":s.calls,"remaining":baseline.len(),"correct":before_right,"ambiguous_graphs":before_ambiguous},"holdout":{"total":128,"true_graph_retained":covered,"correct":right,"abstentions":uncertain,"ambiguous_graphs":ambiguous},
            "addition":s.predict("2+3+5")?,"mixed":s.predict("2*3+5-7")?});
        if matches!(key, "E" | "F") {
            let warm = study(&mut env, 256, prior.as_ref())?;
            row["reuse"] = json!({"inspected":warm.inspected,"verifier_search":warm.verifier_search,"calls":warm.calls,"remaining":warm.remaining,"findings":warm.findings});
        }
        out.insert(key, row);
        if key == "D" {
            prior = Some(s)
        }
    }
    Ok(json!({"worlds":out,"optimizer_steps":0}))
}
