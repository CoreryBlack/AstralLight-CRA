//! Discovery operates only on finite public observations and a Boolean
//! certificate. No optimizer or trainable model is instantiated here.
use anyhow::Result;
use cra_acquisition::discovery::{self, Library, Oracle, Policy, Status};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[test]
fn latent_invention_is_required_and_reusable() -> Result<()> {
    let mut lib = Library::default();
    let report = discovery::run(&mut lib, "isolated", 29, 48, Policy::Active)?;
    assert_eq!(report.decisions[0].latent_outputs, 1);
    assert_eq!(report.decisions[0].challenges, 4);
    assert_eq!(report.proof_calls, 1);
    assert!(report.partition_visits > 0);
    assert!(report.probes.iter().any(|p| p.partial_search));
    assert!(
        report
            .probes
            .iter()
            .rev()
            .take(4)
            .all(|p| p.challenge && !p.partial_search)
    );
    let mut no_concepts = Library::default();
    let raw = discovery::run(&mut no_concepts, "isolated", 29, 48, Policy::Raw)?;
    assert_eq!(raw.decisions[0].status, Status::NoConsistentView);
    assert_eq!(raw.proof_calls, 0);
    assert_eq!(no_concepts.concept_count(), 0);
    let mut roots = Library::decode(&lib.encode()?)?;
    discovery::run(&mut roots, "transfer", 29, 36, Policy::Roots)?;
    let transfer = discovery::run(&mut lib, "transfer", 29, 36, Policy::Active)?;
    assert_eq!(
        transfer
            .decisions
            .iter()
            .map(|d| d.reused_outputs)
            .sum::<usize>(),
        2
    );
    assert_eq!(lib.symbols(1)?.len(), 3);
    assert!(roots.symbols(1)?.len() < 3);
    for x in 0..64 {
        assert_eq!(
            roots.infer(0, x, &[207], None)?,
            lib.infer(0, x, &[207], None)?
        );
    }
    Ok(())
}

#[test]
fn ambiguity_is_localized_without_a_verifier_query() -> Result<()> {
    let mut lib = Library::default();
    let report = discovery::run(&mut lib, "isolated", 17, 48, Policy::Active)?;
    let d = &report.decisions[0];
    assert_eq!(d.status, Status::Indistinguishable);
    assert_eq!(
        d.unresolved_private_inputs[1],
        (0..64)
            .filter(|&x| !discovery::public(x))
            .collect::<Vec<_>>()
    );
    assert!(d.unresolved_private_inputs[0].is_empty());
    assert_eq!(report.proof_calls, 0);
    assert_eq!(lib.concept_count(), 0);
    assert_eq!(lib.infer(0, 1, &[d.op], None)?, None);
    let no_data = discovery::run(&mut lib, "source", 29, 0, Policy::Active)?;
    assert!(no_data.decisions.iter().all(|d| d.status == Status::Budget));
    assert!(no_data.probes.is_empty() && no_data.proof_calls == 0);
    Ok(())
}

#[test]
fn hidden_exception_never_publishes_a_guessed_binding() -> Result<()> {
    let mut a = Library::default();
    discovery::run(&mut a, "source", 17, 144, Policy::Active)?;
    let mut b = a.clone();
    let r = discovery::run(&mut a, "transfer", 17, 144, Policy::Active)?;
    let h = discovery::run(&mut b, "hidden", 17, 144, Policy::Active)?;
    let transcript = |log: &discovery::Report| {
        log.probes
            .iter()
            .map(|p| (p.op, p.input, p.output))
            .collect::<Vec<_>>()
    };
    assert_eq!(transcript(&r), transcript(&h));
    assert_eq!(h.proof_calls, 3);
    let rejected = h
        .decisions
        .iter()
        .find(|d| d.status == Status::Rejected)
        .unwrap();
    assert_eq!(b.symbols(1)?.len(), 2);
    assert_eq!(b.infer(1, 1, &[rejected.op], None)?, None);
    assert!(b.infer(0, 1, &[rejected.op], None)?.is_some());
    assert!(a.infer(1, 1, &[rejected.op], None)?.is_some());
    Ok(())
}

#[test]
fn contradictions_cite_actual_prior_observations() -> Result<()> {
    let mut lib = Library::default();
    discovery::run(&mut lib, "source", 17, 144, Policy::Active)?;
    let log = discovery::run(&mut lib, "shift", 17, 144, Policy::Active)?;
    assert!(log.decisions.iter().any(|d| d.new_concepts > 0));
    assert!(
        log.probes
            .iter()
            .any(|p| p.conflicts.iter().any(|c| c.uses_invention))
    );
    let mut previous = BTreeMap::new();
    for q in log.probes {
        assert!(discovery::public(q.input));
        for c in q.conflicts {
            let project = |x: u8| [x / 16, x / 4 % 4, x % 4][c.axis];
            assert_eq!(project(previous[&(q.op, c.earlier)]), c.predicted);
            assert_ne!(c.predicted, c.observed);
            assert_eq!(project(q.output), c.observed);
        }
        assert!(previous.insert((q.op, q.input), q.output).is_none());
    }
    Ok(())
}

struct Faulty {
    answers: usize,
}
impl Oracle for Faulty {
    fn symbols(&self) -> Vec<u8> {
        vec![77]
    }
    fn ask(&mut self, _: u8, x: u8) -> Result<u8> {
        self.answers += 1;
        Ok(if self.answers == 3 { 64 } else { x })
    }
    fn certify(&mut self, _: u8, _: &[u8; 64]) -> Result<bool> {
        panic!("invalid observations")
    }
}
#[test]
fn errors_and_damaged_libraries_fail_closed() -> Result<()> {
    let mut lib = Library::default();
    discovery::run(&mut lib, "source", 17, 144, Policy::Active)?;
    let original = lib.encode()?;
    assert!(
        lib.discover(&mut Faulty { answers: 0 }, 48, Policy::Active)
            .is_err()
    );
    assert_eq!(lib.encode()?, original);
    let mut file: Value = serde_json::from_slice(&original)?;
    file["digest"] = json!("bad");
    assert!(Library::decode(&serde_json::to_vec(&file)?).is_err());
    let mut stored = file["library"].take();
    stored["chapters"][0]["81"][0]["key"] = json!({"Axis":9});
    assert!(serde_json::from_value::<Library>(stored).is_err());
    assert!(lib.infer(0, 64, &[81], None).is_err());
    assert!(lib.infer(0, 1, &[], None).is_err());
    Ok(())
}

#[test]
fn published_controls_reproduce() -> Result<()> {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../experiments/verification/cra-math-discovery-v2/fixture.json"
    ))?;
    assert_eq!(discovery::fixture()?, expected);
    Ok(())
}
